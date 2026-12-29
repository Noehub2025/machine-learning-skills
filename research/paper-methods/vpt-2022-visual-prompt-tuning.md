# Visual Prompt Tuning

Menglin Jia, Luming Tang, Bor-Chun Chen, Claire Cardie, Serge Belongie, Bharath Hariharan and Ser-Nam Lim, ECCV 2022. This study follows the supplied 35-page arXiv v2, including its appendices. [Paper](https://arxiv.org/pdf/2203.12119v2)

## Conclusion and scope

Visual Prompt Tuning (VPT) learns vectors that join the inputs to frozen vision Transformer blocks. Ordinary image tokens can attend to them, so the entire representation delivered to a task head can change. Task storage consists of the learned prompts and the downstream head plus any optional projection. The strongest result uses a supervised ImageNet-21k Vision Transformer (ViT-B/16), individually tuned on 24 classification tasks. Giving each of its twelve blocks new prompts beat full fine-tuning on 20 tasks. The same recipe lost to full fine-tuning on all three task-group means with a masked-autoencoder checkpoint, and on semantic segmentation. A good first comparison for a new task is a linear head, deep VPT and full or last-block fine-tuning on the **same** checkpoint and validation split. Measure cost at the selected prompt length. [Paper, Tables 1–5 and 12](https://arxiv.org/pdf/2203.12119v2)

## Construction and development

Language soft-prompt tuning supplied the idea of learning continuous, task-specific inputs to an otherwise fixed model. Key/value prefix tuning supplied a closely related way to expose task information inside attention. Jia et al. introduce image-independent parameters either once before the first vision block (shallow) or afresh at every block (deep). They train a new supervised head jointly. No text encoder, prompt string, label name or prompt generator participates. A trained prompt and its head belong to a task. Replacing them leaves the shared checkpoint available for another task. [Lester et al.](https://arxiv.org/abs/2104.08691) · [Li and Liang](https://aclanthology.org/2021.acl-long.353/) · [Jia et al., §§2–3 and Appendix C](https://arxiv.org/pdf/2203.12119v2)

Figure 2 and Equations 4–8 distinguish an important pair of arrows. With one shallow bank, its *output* proceeds from block to block and can depend on the particular image. Deep VPT discards that output before the next block, keeps the updated class and patch rows, and inserts that next block's independent bank. The old prompt can still affect a later prediction through those retained rows. Placement after the host assigns patch positions preserves each patch's pretrained coordinate. A deterministic global ViT with no prompt position embeddings is equivariant to permuting prompt rows when that permutation follows them through the block. A class-token readout is invariant to their order. A spatial border, a position-dependent bias or an index-sensitive prompt readout has a different symmetry.

## Implement the supervised ViT

Inputs are normalized images of shape $B\times3\times H\times W$, a compatible frozen pretrained checkpoint with $N$ blocks of width $D$, and a task bundle with a linear head of $K$ outputs. A patch of size $h\times w$ gives $m=(H/h)(W/w)$ patch rows for a divisible grid. Token arrays are batch-major. Row zero of the original sequence is the class token. In the full layout prompts occupy rows $1$ through $p$ and image patches follow. A model records its mode (head-only, shallow, deep or proposed gain), readout, and implementation. The optional projection maps prompt width $d$ to $D$. Default $d=D$ uses the identity. The configuration specifies the class order, training and evaluation transforms and view geometry, dropout, readout, task type, implementation and host digest. The host embedding and blocks receive their own frozen parameters through every call. When fitting, automatic differentiation stays active for block inputs.

```text
build_vit(base, config, seed, prior_task_head=None):
    M.host = copy_checkpoint(base); freeze_all_parameters(M.host); M.host.eval()
    M.cfg = config; M.readout = config.readout; M.family = "vit"
    M.eval_transform = config.eval_transform; M.class_map = copy(config.class_map)
    M.host_digest = verified_base_digest(base); M.task_type = config.task_type
    M.head = linear(D, K, weights=kaiming_normal_fan_out(seed), bias=-log(99))
    if prior_task_head: copy_weights_and_bias(M.head, prior_task_head)
    M.proj = identity() if d == D and not config.project else linear(d,D,weight_init=kaiming_normal_fan_out)
    count = {head_only:0, shallow:1, deep:N, gain:N}[config.mode]
    a = sqrt(6 / (3*h*w + d))
    M.bank = independent_uniform_arrays(count, [p,d], low=-a, high=a, seed=seed)
    if config.mode == gain: M.gain = trainable_vector(N, value=0)
    return M

prompt(M, l, B, training):
    return dropout(expand_batch(M.proj(M.bank[l]), B), M.cfg.prompt_dropout, training)

vit_tokens(M, x, training, implementation, record=None):
    C = M.host.embed_cls_and_patches_with_original_positions(x)  # [B,1+m,D]
    if M.cfg.mode == head_only:
        for l,block in enumerate(M.host.blocks):
            C = block(C)
            if record: record(l,C)
        return C, empty_rows(B,D)
    if implementation in {gain_attention, compiled_deep}:
        assert M.cfg.mode in {deep, gain} and M.readout in {cls, image_mean, patch_grid}
        for l, block in enumerate(M.host.blocks):
            if implementation == compiled_deep:
                assert not training; kv = M.cache[l]
            else: kv = prompt_kv(block, prompt(M,l,B,training))
            g = M.gain[l] if M.cfg.mode == gain else 1
            C = content_block(block,C,kv,g)
            if record: record(l,C)
        return C, empty_rows(B,D)
    assert M.cfg.mode in {shallow, deep}
    for l, block in enumerate(M.host.blocks):
        if l == 0 or M.cfg.mode == deep: P = prompt(M,l,batch_size(x),training)
        Z = block(concat_rows(C[:,:1], P, C[:,1:]))
        C, P = concat_rows(Z[:,:1], Z[:,1+p:]), Z[:,1:1+p]
        if record: record(l,C)
    return C, P

vit_feature(M, x, training):
    C, P = vit_tokens(M,x,training,M.cfg.implementation)
    if M.readout == cls: return M.host.final_norm(C[:,0])
    if M.readout == image_mean:
        if M.cfg.checkpoint_pool_norm == after_pool: return M.host.fc_norm(mean_rows(C[:,1:]))
        return mean_rows(M.host.final_norm(C[:,1:]))
    if M.readout == mae_original: return M.host.fc_norm(mean_rows(concat_rows(P,C[:,1:])))
    if M.readout == patch_grid:
        return unflatten_raster(M.host.final_norm(C[:,1:]), H/h, W/w)
```

The reported encoder follows the original ViT class-token convention. For an image-only average, retain the checkpoint's norm order: average final normalized rows in a ViT that normalizes tokens first, or apply MAE's final pooling norm to the average when using its image-only variant. The public masked autoencoder (MAE) wrapper's “original” pools *all* non-class rows and then applies its norm. Its final prompt outputs consequently matter. The MoCo v3 wrapper uses the class token in its original configuration. Metadata must identify the readout even if both checkpoints share patch size and width. For two patches, one prompt and two blocks, the first block sees $[c,P_0,e_1,e_2]$. The second sees $[c',P_1,e'_1,e'_2]$ in deep VPT or $[c',P'_0,e'_1,e'_2]$ in shallow VPT. The supervised head gets the final normalized $c''$. [ViT insertion and training modes](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/models/vit_prompt/vit.py) · [MAE](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/models/vit_prompt/vit_mae.py) · [MoCo v3](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/models/vit_prompt/vit_moco.py)

The pinned supervised release initializes the final linear weights with Kaiming normal, fan-out mode. Its identical biases of $-\log(99)$ correspond to the head's special prior initialization and cancel from a multiclass softmax. A user choosing an actual projection should preserve the affine layer's bias, which uses the framework default. The paper uses prompt dropout 0.1 for deep VPT; the generic configuration's zero dropout is a separate default. The supervised wrapper applies projection, expands along batch, then drops elements. A training call keeps the head, prompts and optional projection in training mode while the frozen encoder stays in evaluation mode. Evaluation also disables prompt dropout. Freezing the entire forward pass with no gradients would sever the loss's derivative to the prompts. [Head](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/models/mlp.py) · [Model](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/models/vit_models.py) · [Configuration](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/configs/config.py)

### Remove unused deep-prompt queries at inference, or add a trainable contribution

In a pre-normalized, global-attention ViT the retained ordinary rows use prompt keys and values, with one softmax over both prompt and ordinary keys. Their queries never read the *outputs* of the same layer's prompt queries. Deep replacement then throws those outputs away. With per-row normalization and feedforward operations, this permits an exact inference conversion for class- or image-only readout. Precompute keys and values from each layer's prompts, including projection, normalization, head reshaping and biases. Figure 19 compares the prefix implementation at inference. A shallow bank becomes image-dependent after its first layer. A readout that averages final prompts needs that final block's prompt queries and their subsequent transformations. The conversion below rejects both cases. Visual Query Tuning makes a different choice: its added queries read intermediate features into a separate downstream path, leaving ordinary states frozen for each image. [Appendix B, Figures 18–19](https://arxiv.org/pdf/2203.12119v2) · [Tu et al., CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Tu_Visual_Query_Tuning_Towards_Effective_Usage_of_Intermediate_Representations_for_CVPR_2023_paper.pdf)

The optional gain is a **new experiment** for a task where a frozen-backbone head already works. Interpolate per attention head between the ordinary attention output and the original deep-prompt output, sharing the host output projection. A scalar $g_l=0$ recovers the baseline at block $l$, even though random prompts exist; $g_l=1$ recovers deep VPT. Inserting an all-zero prompt in standard VPT is insufficient: two equally scored ordinary values 2 and 6 average to 4, but an added equally scored zero changes the result to $8/3$.

Inputs are the ordinary rows $C$ in their original order, a layer's prompt rows, and the frozen block's affine query/key/value maps, scale, output map and feedforward sublayer. The host here has deterministic residual paths, tokenwise layer normalization and unrestricted global attention without relative bias. Q/K/V carry batch, attention head, token and head-width axes. Joining keys and values in the same order preserves the weighted sum under a shared softmax. The cached prefix can broadcast across a serving batch. A train-time prefix stays in the graph. No persistent cache is read while parameters change.

```text
prompt_kv(block,P):
    v = block.norm1(P)
    return block.K_heads(v), block.V_heads(v)

content_block(block,C,(Kp,Vp),g):
    v = block.norm1(C); Q,Kc,Vc = block.Q_heads(v), block.K_heads(v), block.V_heads(v)
    Sc = Q @ transpose_tokens(Kc) * block.scale
    Sp = Q @ transpose_tokens(Kp) * block.scale
    Uaug = softmax(concat_keys(Sc,Sp),axis=key) @ concat_rows_per_head(Vc,Vp)
    if g is constant_one: U = Uaug
    else:
        Ubase = softmax(Sc,axis=key) @ Vc
        U = Ubase + g*(Uaug-Ubase)
    C = C + block.output_projection(join_heads(U))
    return C + block.feedforward(block.norm2(C))

convert_for_serving(fitted, raw_fixtures):
    assert fitted.cfg.mode in {deep,gain} and fitted.readout in {cls,image_mean,patch_grid}
    source = reload_full_task(fitted); source.eval()
    require(finite(source.numeric_state()))
    assert source.cfg.implementation in {full_rows,gain_attention}
    assert source.host.is_pre_norm_global_vit_without_cross_token_ops_beyond_attention
    require(count_distinct_raw_ids(raw_fixtures)>=2)
    target = copy(source); target.cfg.implementation = compiled_deep
    target.cache = [prompt_kv(b,prompt(target,l,1,False)) for l,b in enumerate(target.host.blocks)]
    save_task_and_cache(target, key=(host_digest,task_digest,layout,norm_spec,device,dtype))
    target = reload_with_verified_key_and_preprocessor(); target.eval()
    if source.task_type == dense: assert same_decoder_buffers_view_policy_and_label_codec(source,target)
    assert same_preprocessor_and_class_map(source,target)
    for raw in raw_fixtures:
        if source.task_type == dense:
            before = predict_dense_raw(source,raw,source.cfg.eval_views)
            after = predict_dense_raw(target,raw,target.cfg.eval_views)
        else: before,after = predict_raw(source,raw),predict_raw(target,raw)
        assert finite(before) and finite(after)
        assert same_shape_and_allclose(before,after,atol=cfg_atol,rtol=cfg_rtol)
    return target

convert_head_to_gain(fitted_linear_head, config, calibration_batch, seed):
    base = reload_full_task(fitted_linear_head); base.eval()
    assert base.family == "vit" and count_distinct_raw_ids(calibration_batch)>=2
    assert base.cfg.method == linear and base.cfg.mode == head_only and len(base.bank) == 0
    assert base.readout == cls and base.task_type == classification
    assert config.host_digest == base.host_digest and config.readout == base.readout
    assert config.eval_transform == base.eval_transform and config.class_map == base.class_map
    new = build_vit(base.host,config.with_mode(gain,gain_attention),seed,base.head)
    new.eval(); assert same_logits_on_raw_images(base,new,calibration_batch)
    full = copy(new); full.cfg.mode = deep; full.cfg.implementation = full_rows
    set_all_gains(new,1); assert same_logits_on_raw_images(full,new,calibration_batch)
    set_all_gains(new,0)
    labels = map_classes(calibration_batch.labels,base.class_map)
    L = cross_entropy(predict_raw(new,calibration_batch.images),labels)
    differentiate(L, through=[new.head,new.gain,new.bank])
    assert banks_have_zero_task_gradients() and host_has_no_parameter_gradients()
    # Fixture must expose a nonzero derivative; two equal zero slopes cannot certify wiring.
    j = choose_layer_with_known_nonzero_central_difference(new,calibration_batch)
    assert close(new.gain.grad[j],central_difference_of_same_loss(new,gain_index=j))
    assert abs(new.gain.grad[j]) > numerical_floor; clear_all_gradients(new)
    return new  # fit and validate through the same classification caller as the baseline
```

The model enters the first gain-training step with the copied head and random banks. Its task gradient to the banks is initially zero because it contains a factor $g_l$. A gain can receive a gradient if the two attention outputs differ in a direction that matters to the loss. For the scalar example above the pre-projection derivative with respect to the gain is $-4/3$. Later steps can update the banks; explicit decay can also move a zero-task-gradient parameter. An unconstrained gain can extrapolate outside $[0,1]$. Validation should compare gain training to the paired starting head and ordinary deep VPT, with the same images, optimization budget and independently selected rates. Save the gains with the head and bank. For a deliberately swapped pair of class indices, the transfer must fail at its metadata check before copying weights, regardless of equal head width. A stale cache can silently serve another adaptation. The proposed mixed attention computes both ordinary and augmented weighted sums; at $g_l=0$ or $1$ a deployment with fixed coefficients can omit the unused sum. Count those operations and the extra hyperparameter search in a latency-limited comparison.

## Swin windows and convolutional inputs

A Swin block attends locally. Each image supplies one set of prompt vectors to every window in that block. Recombine its window prompt outputs by averaging over windows of that image. Only patches have spatial coordinates for cyclic shifts and patch merging. The public code gives prompt–patch and prompt–prompt pairs zero relative-position bias and zero shift-mask penalty, preserving the original terms on patch–patch pairs. Unlike ViT, the pinned Swin uses final mean pooling across **both** prompts and patches. Deep banks have the width of the current stage. For Swin-B the depths are $2,2,18,2$ and widths are $128,256,512,1024$. The prepend path uses no prompt projection. The first bank expands before dropout; the later deep banks receive dropout before expansion and therefore share each sampled mask across the batch. [Paper, §4.2 and Table 2](https://arxiv.org/pdf/2203.12119v2) · [Window attention and stage code](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/models/vit_prompt/swin_transformer.py)

The following Swin implementation makes image IDs explicit. **One detail differs materially from the pinned release.** Its base partition flattens windows in image-major order, while its prompted block flattens expanded prompts in window-major order and regroups their outputs with a window-major view. With two images and two windows, true prompt outputs $[1,3,10,14]$ yield per-image means $[2,12]$; that view gives $[5.5,8.5]$. This problem disappears with one image or one window. Identical initial parameters can hide the input mismatch, while window outputs already depend on their images. A deployment should test that an image produces the same deterministic prediction alone and beside a different image. The published Swin scores do not evaluate the image-major correction below. [Base partition](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/models/vit_backbones/swin_transformer.py) · [Prompt replication and reduction](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/models/vit_prompt/swin_transformer.py)

Inputs are images and a pretrained four-stage Swin with supported spatial grids. Stage $s$ has block width $D_s$ and window area $A$. The initial bank and each optional deep replacement have shape $p\times D_s$, all initialized uniformly using the pinned rule with the *initial* patch area and embedding width. The normalized image and patch positions come from the host. Variables $P,X$ carry the current prompt rows and image patch grid. Host modules stay frozen and in evaluation mode, with gradients to inputs. Each block's attention applies the padded shift mask and relative-position bias **inside** its softmax. Shift/unshift and partition/inverse use the same saved coordinates.

```text
swin_feature(M,x,training):
    X = M.host.embed_patches_and_optional_absolute_positions(x)   # [B,Hs,Ws,Ds]
    P = dropout(expand_batch(M.initial_bank,B), M.cfg.prompt_dropout, training)
    for s,stage in enumerate(M.host.stages):
        for j,block in enumerate(stage.blocks):
            if M.cfg.mode == deep and (s,j) != (0,0):
                P = expand_batch(dropout(M.bank[s,j],M.cfg.prompt_dropout,training),B)
            R = concat_rows(P, flatten_grid(X))
            Pn, Xn = split_prompt_and_grid(block.norm1(R),p,shape(X))
            windows = partition_by_image(roll_grid(Xn,-block.shift),block.window)
            for image,window_id,patch_rows in windows:   # [A,Ds]
                ids = (image,window_id)
                bias = zeros_for_first_p_rows_cols(block.relative_bias, p)
                mask = zeros_for_first_p_rows_cols(block.shift_mask_or_zero(window_id),p)
                out = block.window_attention(concat_rows(Pn[image],patch_rows),bias,mask)
                Pwin[ids], Xwin[ids] = out[:p], out[p:]
            Pv = stack([mean_over_window_id(Pwin[b,:]) for b in range(B)])
            Xv = roll_grid(undo_partition_by_image(Xwin,shape(X)),block.shift)
            T = R + concat_rows(Pv,flatten_grid(Xv))
            P,X = split_prompt_and_grid(T + block.mlp(block.norm2(T)),p,shape(X))
        if stage.has_merge:
            X4 = concat_channels(X[:,0::2,0::2],X[:,1::2,0::2],X[:,0::2,1::2],X[:,1::2,1::2])
            P4 = concat_channels(P,P,P,P)
            Z = stage.reduction(stage.merge_norm(concat_rows(P4,flatten_grid(X4))))
            P,X = split_prompt_and_grid(Z,p,half_grid_double_width(X))
    return mean_rows(M.host.final_norm(concat_rows(P,flatten_grid(X))))
```

At a stage boundary a shallow prompt skips the spatial $2\times2$ grouping. Its four concatenated channel copies still pass through the checkpoint's merge layer normalization and linear reduction just like a patch group. At the start of a later deep stage, replacement discards the transformed prompt rows and retains merged patches. Forward and backward must agree on the same sample's window assignments.

For a convolutional network the tested task parameters form a learnable RGB border of width $p$. The released ResNet and ConvNeXt padding path surrounds the already normalized image with separately normalized trainable pixels. A border changes the input size and the receptive fields at the image boundary. Figure 5 also tries additions and pixel/channel placements on a ViT; distinguish those from the ConvNet experiment. [ResNet implementation](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/models/resnet.py) · [ConvNeXt implementation](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/models/convnext.py) · [Table 5 and Figure 5](https://arxiv.org/pdf/2203.12119v2)

Inputs are a fixed crop of $H\times W$, channel mean and standard deviation from preprocessing, trainable left/right and top/bottom arrays, and a frozen convolutional feature extractor with its existing final pool. Border storage is $3[2pH+2p(W+2p)]$ scalars. Top and bottom own the corners. A $4\times5$ input with $p=1$ becomes $6\times7$ with 22 border pixels. Use the same crop contract at training and serving.

```text
init_border(M,H,W,p):
    M.lr_pixels = uniform([1,3,H,2*p],0,1)
    M.tb_pixels = uniform([1,3,2*p,W+2*p],0,1)
    return M

conv_feature(M,x,training):
    L,R = split_width(expand_batch(normalize_rgb(M.lr_pixels),B),p)
    T,U = split_height(expand_batch(normalize_rgb(M.tb_pixels),B),p)
    frame = concat_height(T,concat_width(L,x,R),U)
    return reshape(M.host.forward_through_final_pool(frame),[B,-1])
```

## Fit, select and reload a task

The five fine-grained visual classification tasks (FGVC) use their official splits or a 90/10 split of published training data if validation is missing. The Visual Task Adaptation Benchmark (VTAB-1k) has 19 tasks with 800 training and 200 validation examples per task for tuning. Refit selected VTAB settings on all 1,000 before testing. VTAB groups contain 7 natural, 4 specialized and 8 structured tasks. Report a mean across tasks within each group. Preserve per-task results so a large test set cannot dominate its group. [Paper, §§4.1–4.2, Appendix A and Tables 7–8](https://arxiv.org/pdf/2203.12119v2)

For supervised ViT-B use 224-pixel images, ImageNet RGB normalization and the original 16-pixel patch grid. The paper describes random resized cropping and horizontal flipping for FGVC; the released generic loader resizes to 256, takes a random 224 crop and horizontal flip for training, or center crop for evaluation. The VTAB reader resizes to $224\times224$. Record the actual loader. Table 6 uses stochastic gradient descent with momentum 0.9 for VPT and linear probes, cosine decay after ten warm-up epochs, 100 total epochs for ViT-B/Swin-B and 50 for ViT-L/H. Base rates are $\{50,25,10,5,2.5,1,0.5,0.25,0.1,0.05\}$, multiplied by batch size divided by 256. Six tasks use an additional shallow search over $\{100,250,500,1000\}$. Decay candidates are $\{0,10^{-4},10^{-3},10^{-2}\}$. Exclude the last classifier bias from decay according to the supervised release's parameter grouping. Prompt counts are $\{1,5,10,50,100,200\}$ for ViT and $\{1,5,10,50\}$ for Swin. Candidate border widths are $\{1,3,5,7,9,11\}$. ViT-B batch sizes in Table 8 are 2048 for linear, 1280 for last-block tuning, 128 for full/bias/adapter and 128 or 64 for VPT according as $p<100$ or $p\ge100$. The distinct baseline search uses AdamW at base rates $\{0.0001,0.0005,0.001,0.005\}$. In the pinned optimizer, the positive-decay AdamW branch hard-codes 0.01 for decayed weights and exempts named bias/LayerNorm parameters. A zero-decay request named AdamW falls through to SGD in this revision. Record effective groups alongside requested values in any comparison. [Appendix A](https://arxiv.org/pdf/2203.12119v2) · [FGVC transforms](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/data/transforms.py) · [VTAB reader](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/data/datasets/tf_dataset.py) · [Optimizer](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/solver/optimizer.py)

Inputs are raw split IDs, class-to-index map, transforms, checkpoint digest, and a finite candidate list for each method. A bundle contains the actual feature extractor, head, layout, prompt dropout and target mapping. A candidate builder creates a new head and appropriate ViT bank, Swin stage banks or border arrays. Head-only, full and last-block comparators omit these additions and use the host's native feature path. The declared last block and final norm are explicit module paths for each checkpoint. For a supervised ViT-B they are encoder block 11 and encoder_norm; a convolutional comparator must specify its final feature stage and pooled feature width. Gain trials start from the same independently fitted baseline head in each fit split. For full and last-block comparators, the unprompted host uses its usual training behavior for selected modules. The code below uses classification top-1 and the final validation epoch as in the released VTAB search. A remaining tie after lower rate is resolved by a declared fixed candidate order. FGVC final-fit IDs should be declared for that protocol. For a reusable task bundle, save every trained tensor plus recipe and backbone identity. Saving only the raw prompts can omit the classifier or projection. In this portable loop, a failed finite-value, completion, metadata or parity check raises a trial failure. The candidate is discarded and its failure reason is retained. Checks on real numeric arrays require every element finite. Each attempted run owns its model and optimizer so a failed update cannot contaminate another run.

```text
predict_normalized(M,x,training):
    if M.cfg.method in {linear, full, last_block}:
        f = reshape(M.host.original_feature_forward(x),[batch_size(x),-1])  # pooled native feature
    else: f = {vit:vit_feature, swin:swin_feature, conv:conv_feature}[M.family](M,x,training)
    return M.head(f)                                     # [B,K]

predict_raw(M,raw):
    return predict_normalized(M,M.eval_transform(raw),training=False)

checked_fit(base,cfg,ids,seed,validation_ids=None):
    try: return success(fit_class(base,cfg,ids,seed,validation_ids))
    catch TrialFailure as reason: return failure(reason)   # holds no usable model

fit_class(base,cfg,ids,seed,validation_ids=None):
    if cfg.method == gain:
        # Use the prespecified head-only recipe fit on these same IDs; no test/validation labels.
        paired = checked_fit(base,cfg.paired_head_only_config,ids,seed)
        if paired.failed: raise TrialFailure("paired head",paired.reason)
        baseline = paired.value.model
        M = convert_head_to_gain(save_and_reload(baseline),cfg,fixed_subset_of(ids),seed)
    else: M = fresh_model_for_family(base,cfg,seed)  # include learned border/stage arrays as applicable
    M.eval_transform = cfg.eval_transform; M.class_map = cfg.class_map
    selected = parameter_ids(M.head)
    if cfg.method == full: selected |= parameter_ids(M.host)
    elif cfg.method == last_block: selected |= parameter_ids(M.host.declared_last_block_and_final_norm)
    elif cfg.method != linear: selected |= parameter_ids(M.active_banks_border_projection_and_gains)
    for _,param in M.named_parameters(): param.requires_grad = id(param) in selected
    fit_params = [param for param in M.parameters() if param.requires_grad]
    rate = cfg.base_rate * cfg.batch_size / 256          # apply once per fresh fit
    opt = fresh_optimizer(cfg.method,fit_params,rate,cfg.momentum,cfg.decay_groups)
    for epoch in range(cfg.epochs):
        M.eval(); M.head.train()
        if cfg.method == full: M.host.train()
        elif cfg.method == last_block: M.host.declared_last_block_and_final_norm.train()
        else: M.enable_only_active_prompt_dropout_and_projection_training_if_present()
        set_warmup_cosine_rate(opt,rate,epoch,cfg.epochs,10)
        plan = shuffled_train_batches(ids,cfg.batch_size,seed,epoch)
        require_trial(len(plan)>0); completed = 0
        for raw,y in plan:
            opt.zero_grad(); logits = predict_normalized(M,cfg.train_transform(raw),True)
            require_trial(finite(logits))
            loss = mean(cross_entropy_per_example(logits,map_classes(y,M.class_map)))
            require_trial(finite(loss)); loss.backward()
            require_trial(finite(all_present_gradients(fit_params))); opt.step()
            require_trial(finite(M.numeric_state()) and finite(opt.numeric_state()))
            completed += 1
        require_trial(completed == len(plan))
    M.eval()
    # This check also runs on paired-head and final fits that have no validation score.
    for raw in cfg.fixed_probe_images_from(ids):
        require_trial(finite(predict_raw(M,raw)))
    score = accuracy(M,validation_ids) if validation_ids is not None else None
    return record(model=M,score=score)

accuracy(M,ids):
    hits = 0; count = 0
    for raw,y in deterministic_batches(ids):
        logits = predict_raw(M,raw)
        require_trial(finite(logits) and shape(logits)==[len(y),size(M.class_map)])
        hits += sum(argmax(logits,axis=class) == map_classes(y,M.class_map)); count += len(y)
    require_trial(count>0 and count==len(ids)); return hits/count

evaluate_task(base,task,methods):
    for method in methods:
        scored = []
        for order,cfg in enumerate(task.candidates[method]):
            attempt = checked_fit(base,cfg,task.search_train,task.search_seed,task.validation)
            if attempt.failed: record_failed_candidate(method,cfg,attempt.reason); continue
            scored.append((attempt.value.score,-(cfg.base_rate*cfg.batch_size/256),-order,cfg))
        if empty(scored) or empty(task.final_seeds):
            task_result[method] = incomplete("no eligible trial or no planned seeds"); continue
        winner = lexicographic_max_first_three(scored).cfg
        per_seed = {}
        for s in task.final_seeds:
            attempt = checked_fit(base,winner,task.final_fit_ids,s)
            if attempt.failed: per_seed[s] = failure(attempt.reason); continue
            try:
                M = attempt.value.model
                restored = round_trip_through_private_bundle(M); restored.eval()
                for raw in task.fixed_non_test_images:
                    a,b = predict_raw(M,raw),predict_raw(restored,raw)
                    require_trial(finite(a) and finite(b) and same_shape_and_allclose(a,b))
                require_trial(same_preprocessor_and_class_map(M,restored))
                result = accuracy(restored,task.test)  # checks every batch before argmax
                save_verified_local_bundle(restored); per_seed[s] = success(result)
            catch TrialFailure as reason: per_seed[s] = failure(reason)
        if any_failed(per_seed): task_result[method] = incomplete(per_seed)
        else: task_result[method] = complete(mean([per_seed[s].value for s in task.final_seeds]))
    return task_result  # report a group mean only with every declared task complete
```

The public trainer checks validation each epoch and can stop after a configured patience; the default of 300 exceeds these 100- or 50-epoch schedules. Warm-up at zero-based epoch $e<10$ uses $e/10$ of the peak rate. The remaining factor is $[1+\cos(\pi(e-10)/(E-10))]/2$ for $E$ total epochs. The pinned trainer checks nonfinite losses. Our portable policy also requires finite logits, gradients and updated numeric state before promoting a run. An all-NaN vector has no class prediction; an argmax implementation could nevertheless return index zero and give a spurious hit on a class-zero label. This check precedes argmax in selection and final evaluation. A failed paired head invalidates its gain candidate. A failed final seed leaves the declared seed aggregate incomplete, with its per-seed records retained and no replacement selected on test. If resuming a run, restore optimizer moments or momentum, scheduler epoch, sampler and random state as well as the full model. An empty validation or test split cannot produce an accuracy. The fixed fit/probe and reload fixtures are nonempty, all candidate runs use the declared endpoint, and all planned final seeds must complete to report the aggregate.

For example, a deep selected $p=100$ ViT-B trial at base rate 1 and batch 64 trains at peak rate 0.25. A stored effective rate of 0.25 goes directly into refitting. The published VTAB driver sweeps rate and decay for a configured prompt count, reads the last validation score and breaks ties in favor of the lower rate; selection across counts must also use validation. The paper describes three runs for the main VTAB table. Its uncertainty appendix uses five, as does the released driver's final seed list (42, 44, 82, 100, 800). Preserve which result is being reproduced. The deterministic reload check should compare at least two distinct raw images and verify class order and any crop or normalization. Verify the host state digest, zero frozen-weight gradients and nonzero prompt gradients on a nondegenerate training batch. The gain procedure has a different expected first-step derivative. [Released search and refit](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/tune_vtab.py) · [Training and export](https://github.com/KMnP/vpt/blob/4410440ec1b489f24f66b9fad3d9b10ff3443567/src/engine/trainer.py)

### Transfer from a classifier to dense segmentation

The reported semantic segmentation experiment uses supervised ImageNet-21k ViT-L/16, ADE20K (20,210 training and 2,000 validation images, 150 classes) and a progressive-upsampling (PUP) decoder. Retain prompts in encoder attention, return only image patches to every decoder tap, and train the decoder and prompts together. Replace the classification head entirely. Appendix A.2 sweeps rates $\{0.05,0.005,0.0005,0.001\}$ and selects 0.005 for the sparse protocols. VPT changes the decoder learning-rate multiplier from 10 to 1. The checked OpenMMLab ADE20K configuration supplies a concrete compatible decoder and sliding-window policy. Its revision and auxiliary settings are **reference implementation choices** here; the paper does not identify its exact configuration commit. [Appendix A.2 and Table 3](https://arxiv.org/pdf/2203.12119v2) · [ADE20K config](https://github.com/open-mmlab/mmsegmentation/blob/991b0512b9f4835275957e4c4896b5f4c4696eac/configs/setr/setr_pup_512x512_160k_b16_ade20k.py) · [Base decoder config](https://github.com/open-mmlab/mmsegmentation/blob/991b0512b9f4835275957e4c4896b5f4c4696eac/configs/_base_/models/setr_pup.py)

Inputs are aligned image and semantic-label maps, an ignore label, and a frozen ViT-L whose absolute patch positions have been interpolated on the image grid before inserting prompts. The concrete configuration uses 512-pixel square views, a 32 by 32 token grid, 24 blocks, and tap indices 9,14,19,23 (zero-based). Each tap's host output transform follows that checkpoint's norm settings. A decoder first normalizes each pixel's 1024-channel vector, then repeats a $3\times3$ convolution to 256 channels, synchronized batch normalization, ReLU and bilinear upsampling without aligned corners; a final $1\times1$ classifier emits 150 logits per pixel. The main head uses four such steps at factor 2. The cited ADE auxiliary heads use two steps at their configured scale (default 4). Further resize to the target shape when required. The head's running statistics and learned norm parameters are task state. The v0.20.2 unweighted decoder loss zeroes void-site terms and divides by *all* target positions. For one valid site of loss 2 and three void sites the reference loss is 0.5. Averaging only valid sites gives 2 and changes the update. On an all-void batch the reference task loss and task gradients are zero. Training still runs the decoder forward and optimizer/scheduler step: batch normalization buffers, momentum or decay may change. The reference code below preserves that behavior. Metric counts omit all ignored sites. Distributed replicas should reduce the summed terms and denominator over the global batch, accounting for the gradient reduction convention. The following evaluation policy fixes view scales, flip settings, overlap and invalid-label reduction before comparison. The task binds the native ADE label codec once: raw 0 and 255 are void; raw 1 through 150 map to classifier channels 0 through 149. Use an identity decoder only for a separately declared already-remapped dataset. [ADE dataset](https://github.com/open-mmlab/mmsegmentation/blob/991b0512b9f4835275957e4c4896b5f4c4696eac/mmseg/datasets/ade.py) · [Mask loader](https://github.com/open-mmlab/mmsegmentation/blob/991b0512b9f4835275957e4c4896b5f4c4696eac/mmseg/datasets/pipelines/loading.py) · [Pixel loss](https://github.com/open-mmlab/mmsegmentation/blob/991b0512b9f4835275957e4c4896b5f4c4696eac/mmseg/models/losses/cross_entropy_loss.py) · [Reduction](https://github.com/open-mmlab/mmsegmentation/blob/991b0512b9f4835275957e4c4896b5f4c4696eac/mmseg/models/losses/utils.py)

```text
decode_ade_mask(raw_mask):
    y = full_like(raw_mask,255,dtype=integer)
    require(all((raw_mask==0) | (raw_mask==255) | ((raw_mask>=1) & (raw_mask<=150))))
    annotated = (raw_mask>=1) & (raw_mask<=150)
    y[annotated] = as_integer(raw_mask[annotated])-1
    return y  # raw 0/255 -> ignore, raw 1..150 -> channel 0..149, exactly once

dense_logits(M,normalized_crop,training):
    features = {}
    def collect(l,C):
        if l in M.tap_ids:
            rows = M.host.output_transform_at(l,C)[:,1:]     # C already excludes all prompts
            features[l] = unflatten_raster(rows,grid_of(normalized_crop,M.patch_size))
    vit_tokens(M,normalized_crop,training,M.cfg.implementation,record=collect)
    heads = [M.main_decoder] + (M.aux_decoders if training else [])
    return [head(features[head.tap]) for head in heads]

fit_dense(base,train_ids,cfg):
    M = build_vit(base,cfg.with_mode(deep,full_rows).with_task(dense,patch_grid),cfg.seed)
    remove(M.head); M.readout = patch_grid; M.ignore_label = 255
    M.mask_decoder = decode_ade_mask; M.class_map = cfg.ADE_order_150
    attach_fresh_PUP_and_aux_heads(M,taps=[9,14,19,23],classes=150)
    opt = fresh_segmentation_optimizer(M.banks_and_decoder_parameters(),cfg,head_lr_multiplier=1)
    for step in range(cfg.planned_steps):
        raw,raw_mask = next_pair(train_ids)
        x,y = joint_crop_resize_flip(raw,M.mask_decoder(raw_mask),mask_interp=nearest,mask_pad=255)
        opt.zero_grad(); set_decoder_train_host_eval(M); maps = dense_logits(M,normalize(x),True)
        loss = 0
        for z,w in zip(maps,[1,.4,.4,.4]):
            terms = pixel_cross_entropy(resize_to_label(z,y),y,ignore=255,reduction=none)
            loss += w * sum(terms) / numel(y)             # ignored sites have zero terms
        require_trial(all(finite(z) for z in maps) and finite(loss)); loss.backward()
        require_trial(finite(all_present_gradients(opt.parameters))); opt.step()
        require_trial(finite(M.numeric_state()) and finite(opt.numeric_state())); advance_schedule(opt)
    return save_full_dense_task(M,cfg)    # include aux weights and decoder running stats for resume

predict_dense_raw(M,raw,views):
    M.eval(); probabilities = []
    for view in views:
        x,geometry = transform_image(raw,view)
        sum_logits,count = zeros_at_view_size(x,150), zeros_at_view_size(x,1)
        for crop,coords in covering_windows(x,size=512,stride=341,cover_edges=True):
            z = dense_logits(M,normalize(crop),False)[0]
            accumulate(sum_logits,count,resize_to_crop(z,crop),coords)
        assert all(count>0)
        logits = invert_view_geometry(sum_logits/count,geometry,original_size(raw))
        probabilities.append(softmax(logits,axis=class))
    require_trial(nonempty(probabilities) and all(finite(v) for v in probabilities))
    return mean_over_views(probabilities)   # unthresholded map for conversion and scoring

score_dense(M,annotated_ids,views):
    confusion = zeros([150,150])
    for raw,raw_mask in annotated_ids:
        y = M.mask_decoder(raw_mask)
        pred = argmax(predict_dense_raw(M,raw,views),axis=class)
        accumulate_class_pairs(confusion,valid_pairs(y,pred,ignore=M.ignore_label))
    intersection = diag(confusion); union = row_sum(confusion)+col_sum(confusion)-intersection
    valid_classes = union>0; require(any(valid_classes))
    return mean(intersection[valid_classes]/union[valid_classes])
```

For one $512\times512$ crop and $p=10$, the full block has 1035 rows. The collector receives 1025 ordinary rows and keeps 1024 patches after discarding the class row. The main decoder upsamples $32\to64\to128\to256\to512$. Its main and auxiliary losses send gradients through retained patch states to preceding prompt parameters. No class logit participates. Evaluate the same checkpoint with a single view or a predeclared set of scales/flips; preserve exact transforms in the bundle. Reserve a separate selection split if reporting a fresh independent score. Table 3 reports **validation** mean intersection-over-union, with single/multiscale pairs of 35.12/37.46 for head only, 42.11/44.06 for VPT, 43.40/45.33 for bias tuning, 44.04/45.63 for prompts plus biases, and 48.31/50.07 for full fine-tuning. The first, second and last train 13.18M, 13.43M and 318.31M parameters. No exact multiscale list or prompt-training revision is authenticated here. [PUP implementation](https://github.com/open-mmlab/mmsegmentation/blob/991b0512b9f4835275957e4c4896b5f4c4696eac/mmseg/models/decode_heads/setr_up_head.py) · [Jia et al., Table 3](https://arxiv.org/pdf/2203.12119v2)

## Evidence, controls and cost

For the supervised ViT-B/16, each column is a within-group average of task-level test accuracies in percent. The wins for deep VPT against full fine-tuning are 4/5, 6/7, 2/4 and 8/8 in table order. The specialized mean favors full despite two individual VPT wins. Table 14 selects $p=10,50,5,100,200$ for deep VPT on CUB, NABirds, Flowers, Dogs and Cars respectively. Using their average as a default would change the evaluated method. [Tables 1, 13 and 14](https://arxiv.org/pdf/2203.12119v2)

| Supervised ViT-B | FGVC | Natural | Specialized | Structured |
| --- | ---: | ---: | ---: | ---: |
| Head only | 79.32 | 68.93 | 77.16 | 26.84 |
| Full fine-tuning | 88.54 | 75.88 | 83.36 | 47.64 |
| Shallow VPT | 84.62 | 76.81 | 79.66 | 46.98 |
| Deep VPT | 89.11 | 78.48 | 82.43 | 54.98 |

**Where the pattern changes.** Swin-B full tuning scores 79.10/86.21/59.65 on the VTAB groups; shallow VPT gives 79.85/82.45/37.75 and deep gives 76.78/84.53/53.35. MAE ViT-B deep scores 36.02/60.61/26.57, trailing shallow (39.96/69.65/27.50), last-block tuning (58.44/78.28/47.64) and full tuning (59.29/79.68/53.82). MoCo v3 deep gives 70.27/83.04/42.38 against full at 71.95/84.72/51.98. The supervised/other comparison also changes pretraining corpus (21k versus 1k), and MAE changes readout. On ConvNeXt-B, border tuning beats full on 8/19 tasks, yet its structured mean is 44.64 versus 60.41 for full. ResNet-50 border tuning scores 66.25/77.32/37.52 versus 59.72/76.66/54.08 for full. Size, architecture and pretraining data change together across those ConvNets. [Tables 2, 4 and 5](https://arxiv.org/pdf/2203.12119v2)

**What the ablations support.** Fixed extra tokens perform close to linear probing in Figure 11; learning those tokens changes the result even at the same sequence length. A trainable class token can compete with one learned prompt. Figure 5 compares latent prepend to latent addition and to pixel-space changes. Figure 6 shows that prompt length needs task-specific selection. Figures 7 and 14 vary depth, with a tendency to favor earlier blocks in the supervised model; optimal length also changes with insertion depth. Figure 8 finds that pooling supervised image patches can approach class-token readout, while including prompt outputs can reduce accuracy. Figures 12–13 test parameter sharing and initializing with training-class centroids: sharing a bank across blocks can be competitive with separate banks after retuning length, and random initialization generally works well. Table 9 finds that bias tuning added to deep prompts reduces all three group means. These comparisons support learned attention interactions and leave at least two plausible contributors to the observed test gains: restricting optimization with few labels, and adding new keys/values that full tuning of an unchanged architecture cannot explicitly supply. [§4.3 and Appendix B](https://arxiv.org/pdf/2203.12119v2)

**Which hypothesis changes a decision.** Figures 3, 4 and 20 vary labeled-data fraction or model scale, and Figures 9 and 21 visualize class-token features. Correlated performance trends and two-dimensional projections cannot identify a unique cause. Han et al. re-evaluated a supervised ViT-B/16 using an 800/200 VTAB split, their own search and five final runs. The per-task entries yield 6/7 natural, 2/4 specialized and 8/8 structured VPT wins against full (their printed specialized win count is 1, while the reported EuroSAT and Resisc45 entries exceed full). Their text likewise reports two specialized wins. Their mixed update of prompts plus backbone and their 200-epoch full-then-prompt comparison change both capacity and optimization. Include a matched joint-update and a budget-matched sequential control before concluding that freezing alone caused a gain. Yoo et al. found later layers could be more useful on self-supervised ViTs and learned gates for prompt-state propagation. For MAE or MoCo v3, compare early versus late insertion, readout policy and last-block tuning after independent rate/length selection; interpolating attention contributions as proposed above is a separate intervention. [Han et al., Tables 1–2 and §5](https://proceedings.iclr.cc/paper_files/paper/2024/file/4c86bc7a1a4e80a0d4825c8df780e2aa-Paper-Conference.pdf) · [Yoo et al., ICML 2023](https://proceedings.mlr.press/v202/yoo23a/yoo23a.pdf)

**How strong are the wins?** Appendix B reports a one-sided Wilcoxon signed-rank comparison on 19 paired task means and, separately, one-sided Welch tests on five runs per method within each task. At the stated 0.05 threshold it reports 11/19 significant wins versus full and 127/152 versus all eight baselines; it does not describe a multiplicity correction for those 152 tests. Figure 15 compares an ensemble of five separately trained matched prompt–head pairs to the average and best single-run accuracies. A concrete serving policy is to average class probabilities after aligning the five class maps; the paper does not specify that precise score-fusion rule. They can share one resident checkpoint and be batched, while five prompt-conditioned feature paths still need evaluation. An ensemble gain is a different cost/accuracy point from one task bundle. [Appendix B, Table 10 and Figures 15–17](https://arxiv.org/pdf/2203.12119v2)

**Storage, backward memory and serving.** Without projection, incremental prompt counts are $pD$ shallow and $NpD$ deep, plus $DK+K$ per linear head. At $p=50,D=768,N=12$ this gives 38,400 or 460,800 prompt parameters. The 24-task storage totals in Table 1, relative to one backbone, are 24.02 for full, 1.18 for deep and 1.04 for shallow. Some individual tasks exceed one percent tunable, e.g. Cars deep at 2.27% including the head. In a normal full-row implementation, attention scores per head scale as $(1+m+p)^2$ and the feedforward sublayer visits all rows. The deep class-readout conversion uses $(1+m)(1+m+p)$ scores and only $1+m$ feedforward rows per layer; caching adds keys and values to inference storage. Freezing the base eliminates its optimizer state and parameter gradients; the forward still saves intermediate activations needed for prompt derivatives. Linear probing on cached fixed features has no such path. [Tables 1, 12–14 and Figure 19](https://arxiv.org/pdf/2203.12119v2)

At batch 64 on an A100-40GB, Table 12 labels the following timings “ms/img”. Full tuning uses 358.7/69.7 at train/test and 11.7/0.87 GB peak. Deep at $p=1$ uses 213.6/69.4 and 10.3/0.88 GB. Deep at $p=200$ reaches 360.1/140.8 and 25.8/1.85 GB. Long prompts can thus cost more training memory and inference time than full fine-tuning on this setup. Figure 19 reports lower inference cost for the prefix form particularly at larger $p$. Table 11 compares a $384^2$ input to a $224^2$ input with 380 extra prompts. The aligned sequence lengths carry different amounts of image information. Profile on the intended hardware at equal batch, precision and latency policy, including single-image and batched accuracy checks for Swin. [Appendix B, Tables 11–12 and Figures 18–19](https://arxiv.org/pdf/2203.12119v2)

## Remaining gaps and review

A portable reproduction needs the exact pretrained weight digest, dataset split files, label mapping, historical augmentation branch, task-specific selected rate/decay/length/seed, readout and optimizer implementation. The archive documents many choices; it does not authenticate the precise training revision or state of every published run. The Swin comparison is sensitive to which image owns each window, and the absolute ViT timing units are copied from Table 12. The original evidence supports storage savings and benchmark-dependent accuracy. The image-major Swin correction and gain-based conversion remain engineering proposals. No training or timing was performed for this study. Use held-out selection, raw-input logit parity at the two conversion endpoints, gradient checks, frozen-state checks and peak-memory/latency profiles before deployment. Source record
