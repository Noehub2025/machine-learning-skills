# Scale and shift deep features for efficient model tuning

Dongze Lian, Daquan Zhou, Jiashi Feng and Xinchao Wang, *Scaling & Shifting Your Features: A New Baseline for Efficient Model Tuning*, NeurIPS 2022. The supplied 15-page conference paper and its separate five-page supplement are the primary sources. [Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Paper-Conference.pdf) · [Supplement](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Supplemental-Conference.pdf)

## Conclusion and scope

Scaling and shifting deep features (SSF) gives each selected output channel two task-specific numbers. It trains these numbers and a task head while keeping the pretrained feature weights fixed. Each pair applies to every example and token or spatial location. A pair immediately following an affine producer can usually be absorbed into that producer at inference. This is attractive when several tasks share an expensive checkpoint and a deployment must retain the original operator types. Check the actual computation graph and serialized tensor schema before promising a zero-overhead model.

On a supervised ImageNet-21K Vision Transformer (ViT-B/16), SSF scored 90.72% versus 88.54% for full tuning on five fine-grained classification tasks, and 73.10% versus 65.57% across 19 Visual Task Adaptation Benchmark (VTAB-1k) tasks. These are gains of **2.18 and 7.53 percentage points**. The paper's 2.46% and 11.48% are relative gains. Full tuning won on clean ImageNet-1K and had a substantial advantage in the supplement's dense prediction experiments. Task-specific precision, validation policy and capacity matter. [Main Tables 3–7](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Paper-Conference.pdf) · [Supplement Table 2](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Supplemental-Conference.pdf)

## What changes in the network

For feature channel $i$ at position $u$, SSF computes $y_{ui}=s_i x_{ui}+t_i$. Position here includes the batch and every non-channel axis. Equation 4 uses a product symbol that the text calls a dot product: its output retains every channel, so the implementation uses elementwise multiplication. Neither $s$ nor $t$ is estimated as a sample mean or variance. Both are discriminatively optimized, and a scale can be negative. Given upstream task-loss derivative $g$, the input derivative is $g_{ui}s_i$, and $\partial L/\partial s_i=\sum_u g_{ui}x_{ui}$, $\partial L/\partial t_i=\sum_u g_{ui}$. The loss owns any batch averaging. Keeping the original backbone weights fixed still requires backpropagation through its arithmetic to earlier SSF pairs. [§3.2, Equations 4–5 and Figure 2](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Paper-Conference.pdf)

Figure 2 shows adapters after successive operations during training and the original-length path after folding. The released ViT implements this at finer granularity than a single change to the end of each block. There are separate pairs after both layer normalizations, the combined query/key/value projection, the attention output projection, and both feedforward projections. The patch convolution and final token norm also have pairs. The query/key/value vector has width $3D$; the expanding feedforward vector has width $4D$ in ViT-B. The task's linear classifier remains trainable. Intervening softmax, activation, residual, class token and positional embedding retain their original roles. [ViT source at the reviewed revision](https://github.com/dongzelian/SSF/blob/e94e0e704a4ece1986a537c97a95158b46838f71/models/vision_transformer.py)

Inputs are $B$ normalized RGB images of size $224\times224$, $196$ raster-ordered patch vectors from the stride-16 convolution, one learned pretrained class token, hidden width $D=768$, twelve blocks and $K$ downstream classes. Each activation has a declared channel axis: 1 for $[B,C,H,W]$, last for $[B,T,C]$, $[B,H,W,C]$ and combined $[B,T,3D]$. An insertion site records one specific call, its output width, layout, producer, selected pair, and all consumers of that output. The ordinary operation is always called once. A task bundle binds base identity, class map, input scaling/crop, readout and layout. Configured site descriptors contain only immutable identifiers, shapes and axis specifications. Every model, EMA copy, resumed trial and export allocates independent registered parameters and binds its callbacks to that model as receiver; copying a callback that still references the parent would train or score the wrong object. Training modes follow the actual host. Default head initialization in this ViT uses truncated normal (standard deviation 0.02) and zero bias for a fresh linear layer; retain the pretrained feature system while replacing an incompatible source head.

```text
build_task(base,cfg,seed):
    M = copy_verified_checkpoint(base,cfg.base_digest)
    M.form = "explicit"; M.task = cfg; M.head = new_target_head(cfg,seed,base.feature_width)
    M.sites = copy_and_bind_layout_specs_to_this_model(cfg.call_sites,M) if cfg.method in {ssf,pair_mix} else {}
    M.after = bind_to_receiver(after,M)
    rng = independent_generator(seed)
    for i in M.sites:
        c = i.output_channels
        i.s = trainable_normal(c,mean=1,std=.02,rng=rng); i.t = trainable_normal(c,mean=0,std=.02,rng=rng)
        if cfg.init == exact_identity: fill(i.s,1); fill(i.t,0)
        i.kind = diagonal; register_named_site_parameters(M,i.id,i.s,i.t)
    active = parameter_id_set(M.head.parameters()) | parameter_id_set(all_site_parameters(M))
    if cfg.method == full: active |= parameter_id_set(M.backbone.parameters())
    for p in M.parameters(): p.requires_grad = id(p) in active
    return M

after(M,call_id,Y):
    if call_id not in M.sites: return Y
    i = M.sites[call_id]; a = resolve_logical_axis(i.layout,Y.rank)
    require(shape(Y)[a]==len(i.s)==len(i.t))
    z = move_axis_to_last(Y,a)
    v = z*i.s + i.t                       # broadcast over all preceding axes
    if i.kind == pair_mix:
        for j,k in i.disjoint_pairs:
            v[...,j] += i.off[j,k]*z[...,k]
            v[...,k] += i.off[k,j]*z[...,j]   # both read original z
    return move_last_axis_back(v,a)

vit_forward(M,x):
    b = M.backbone
    P = b.patch_conv(x); P = transpose(flatten_spatial(P),to="B,T,C")
    P = after(M,patch_conv,P)                # folding traces through the transpose
    if b.has_patch_norm: P = after(M,patch_norm,b.patch_norm(P))
    X = b.pos_dropout(concat_rows(expand_batch(b.cls,B),P) + b.positions)
    for l,block in enumerate(b.blocks):
        F = after(M,(l,norm1),block.norm1(X))
        A = after(M,(l,qkv),block.qkv(F))    # preserve packed Q | K | V order
        Q,K,V = split_three_then_reshape_heads(A)
        attn = block.attn_drop(softmax((Q@transpose_keys(K))*block.scale,axis=key))
        U = after(M,(l,out_proj),block.out_proj(join_heads(attn@V)))
        X = X + block.drop_path1(block.layer_scale1(block.proj_drop(U)))
        F = after(M,(l,norm2),block.norm2(X))
        H = block.ff_drop1(block.gelu(after(M,(l,fc1),block.fc1(F))))
        U = block.ff_drop2(after(M,(l,fc2),block.fc2(H)))
        X = X + block.drop_path2(block.layer_scale2(U))
    X = after(M,final_norm,b.final_norm(X))
    return M.head(b.readout_norm(X[:,0]))    # registered class-token ViT; identity readout norm
```

To check ownership, set one fitted site to $s=2,t=-1$ and evaluate input 4 to get 7. Build a second identity-initialized candidate from the same descriptors. The first candidate must still give 7 and the immutable base must retain its digest.

The logical axis cannot be inferred from extents alone. In the public helper the last dimension is tested first and axis 1 second. With a channels-first tensor $[1,2,1,2]$, scales $(2,3)$, zero shifts and rows $(1,2)$ and $(3,4)$, channel scaling gives $(2,4)$ and $(9,12)$. Last-axis scaling gives $(2,6)$ and $(6,12)$. A head that reads the first channel's second position distinguishes 4 from 6. The implementation above declares the axis even when dimensions coincide. Use a site attached to the right side of every reshape; channels-last *memory format* can still have channels-first logical indices. [SSF helper and call sites](https://github.com/dongzelian/SSF/blob/e94e0e704a4ece1986a537c97a95158b46838f71/models/vision_transformer.py)

Random normal initialization near $(1,0)$ is only approximately preserving, per sample, even though its expectations match the identity. For $x=2$, $s=1.02$, $t=-0.01$, the first output is 2.03. Exact $(1,0)$ preserves the original feature function with the **same head** and deterministic modes; a fresh head cannot preserve the pretrained 21K classifier's outputs. Both parameters can learn on the first optimizer update at exact identity. Starting all scales near zero suppresses pretrained features and upstream prompt-free paths within residual branches. Table 6c gives 90.11 with zero-centered random initialization, 93.91 with constant initialization, 93.87 with uniform, 93.93 with truncated normal, and 93.99 with the reported normal setup. These differences come from one CIFAR-100 ablation. [Table 6c](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Paper-Conference.pdf)

### The same transform on other backbones

| Released backbone | Where the frozen operations and their trainable pairs meet |
| --- | --- |
| Swin Transformer | The patch convolution, enabled patch normalization, each block's norms, local-window QKV/output and two feedforward projections use the same rule at their local widths. Preserve shifted-window masks and relative-position bias. At patch merging, concatenate the four parity subgrids in $(0,0),(1,0),(0,1),(1,1)$ order, normalize the $4C$ vector, apply its pair, then reduce to $2C$. The pair is before the reduction. The final normalized sequence receives a pair before mean pooling and the task head. |
| ConvNeXt | Stem and interstage downsampling wrap convolution and norm at their actual output sites. In the usual channels-last feedforward block, the depthwise convolution yields channels-first features, then a permutation precedes norm and channelwise dense layers. Apply their pairs on the appropriate axes before the activation/dropout. Preserve layer scale, stochastic depth and the residual. The alternative convolutional-MLP branch does not use the norm pair in the same code path. The default ConvNeXt-B classifier order gives the final pair an important export limitation below. |
| Axial Shift MLP (AS-MLP) | The trainable sites include the patch stem, outer block norms, inner projections, both feedforward transforms, the merge norm and final norm before spatial average. The axial module projects with a pointwise convolution, modulates, normalizes, activates, zero-pads and shifts subsets of channels horizontally or vertically. It applies separate pointwise projection/pair/activation operations to the two paths, adds them, normalizes, then projects and modulates. The spatial shift itself is inherited. |

Each row uses a fresh task-specific head and the original host feature layout. Precise source scopes are the activated branches in the pinned architecture files. A statement such as “after every operation” would wrongly move parameters across nonlinearities or create unused pairs at identities. [Swin](https://github.com/dongzelian/SSF/blob/e94e0e704a4ece1986a537c97a95158b46838f71/models/swin_transformer.py) · [ConvNeXt](https://github.com/dongzelian/SSF/blob/e94e0e704a4ece1986a537c97a95158b46838f71/models/convnext.py) · [AS-MLP](https://github.com/dongzelian/SSF/blob/e94e0e704a4ece1986a537c97a95158b46838f71/models/as_mlp.py)

## Fold a trained task into a deployment model

For a linear producer stored as $W\in\mathbb R^{C_o\times C_i}$, $z=Wx+b$. A static output modulation gives $W'_{oj}=s_o W_{oj}$ and $b'_o=s_ob_o+t_o$. With row-vector storage $xW$, scale the **output columns**. A convolution in $[C_o,C_i/G,k_h,k_w]$ storage scales each entire output filter and its bias; this works unchanged for depthwise/grouped convolution and with zero padding, stride and dilation, because modulation happens after accumulation. If the original affine producer has no bias then $b'=t$. A nonzero $t$ needs an existing or newly supported additive parameter, or a proven alternative. For a normalization of $x$ with learned affine coefficients $a,b$, leave its statistics, axes and epsilon untouched and set $a'=s\odot a, b'=s\odot b+t$. This works for layer, group or batch normalization where the parameter layout represents those channels; it does not replace input-dependent normalization by a fixed linear transformation. A norm over multiple axes needs explicit broadcasting into the full affine tensor. For batch normalization follow the selected running buffers in evaluation. [Equation 5](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Paper-Conference.pdf)

A biasless target that forbids new bias tensors can sometimes absorb the pair forward into an immediately following biased dense layer: $V'=V\operatorname{diag}(s)$ and $c'=c+Vt$. Compute the shift with **old** $V$. Do not push a shift across GELU or softmax. Before a zero-padded convolution, a uniform input shift can produce different offsets at the border. A three-tap all-ones kernel on length-three zeros, preceded by a unit shift and padded with one zero, produces $(2,3,2)$. An output bias of three gives $(3,3,3)$. The post-convolution rule remains valid at those borders. A residual addition aggregates two producers; changing just the last weight on one branch fails to scale its skip connection. Tied parameters or branches that consume an unmodulated producer must not be mutated globally.

Inputs are a fully restored explicit **classification** task, including the selected raw or exponential-moving-average weights, buffers, preprocessing and class order; an immutable shared-base digest; an inference target's bias/norm schema; and raw parity fixtures. The graph identifies output channels through layout-only changes. `exclusive` means the producer or consumer can be rewritten at this call without changing another call or bypass consumer, including tied tensor owners. Permit a new bias or norm affine tensor only when the target schema can encode it and the export policy allows a changed schema. Use a private model copy; retain an explicit pair for any unproven site and mark that export partial. The following calculations use a wider staging dtype and cast back to the target. Multiple adjacent pairs at a common exclusive producer compose in graph order.

```text
fold_task(explicit,target_spec,fixtures):
    require(explicit.form == "explicit" and explicit.task.kind == classification)
    require(finite(explicit.numeric_state()))
    S = reload_complete(explicit).eval(); G = independent_copy_and_rebind_for_inference(S)
    # Each rewrite is attempted privately; a rejected producer leaves the next rule available.
    for i in topological_order(G.sites):
        # Strip only permutations/reshapes with a proven output-channel mapping.
        producer = trace_unique_output_producer(i); consumer = trace_unique_input_consumer(i)
        A = channel_matrix(i)                   # diagonal(s), plus optional disjoint off-diagonals
        if producer.is_linear_or_standard_conv and exclusive(producer,i):
            W,b = wide_copy(producer.weight),wide_bias_or_zero(producer)
            bnew = A @ b + i.t
            if preserves_each_output_group(A,producer.groups_or_one) and can_encode_bias(producer,bnew,target_spec):
                Wnew = mix_output_rows_within_each_group(A,W,producer.groups_or_one)
                store_weight_bias(producer,Wnew,bnew,target_spec); remove_only_this_pair(G,i); continue
        if producer.is_normalizer and exclusive(producer,i) and is_diagonal(A) and affine_layout_can_represent(producer,i,target_spec):
            a,b = wide_affine_or_ones_zeros(producer)
            store_norm_affine(producer,i.s*a,i.s*b+i.t,target_spec)  # preserve epsilon and buffers
            remove_only_this_pair(G,i); continue
        if consumer.is_dense and exclusive(consumer,i) and no_intervening_nonlinearity(i,consumer):
            V,c = wide_copy(consumer.weight),wide_bias_or_zero(consumer)
            newbias = c+V@i.t
            if not can_encode_bias(consumer,newbias,target_spec): continue
            store_weight_bias(consumer,V@A,newbias,target_spec); remove_only_this_pair(G,i)
        # Unhandled sites stay explicit and remain in the manifest.
    G.form = fully_folded if no_explicit_pairs(G) else partially_folded
    if target_spec.original_schema_only: require(G.form==fully_folded and same_native_schema(G,target_spec))
    rebuilt = private_save_and_reload(G,target_spec)
    require(nonempty(fixtures) and same_transforms_class_order_base_and_readout(S,rebuilt))
    for batch in fixtures:                      # distinct raw images, borders and nonconstant channels
        before,after = predict_raw(S,batch),predict_raw(rebuilt,batch)
        require(same_shape(before,after) and finite(before) and finite(after))
        require(all(abs(before-after)<=target_spec.atol+target_spec.rtol*abs(before)))
    commit_local_artifact_atomically(rebuilt); return rebuilt

channel_matrix(i):
    A = diag(i.s)
    if i.kind == pair_mix:
        for j,k in i.disjoint_pairs: A[j,k]=i.off[j,k]; A[k,j]=i.off[k,j]
    return A

mix_output_rows_within_each_group(A,W,G):
    for g in range(G):
        R = output_indices_of_group(g,W,G)
        Wnew[R] = reshape_like(A[R,R] @ flatten_each_output_filter(W[R]),W[R])
    return Wnew
```

Here $A[R,R]$ denotes the square submatrix with rows **and** columns from $R$. For ordinary SSF use rowwise multiplication directly, which avoids materializing a dense diagonal matrix. For $W=((1,2),(3,4)), b=(1,-1), s=(2,-1), t=(3,4)$ and $x=(1,2)$ the unfused output is $(15,-6)$. The merged weights have rows $(2,4),(-3,-4)$ and biases $(5,5)$, producing the same scores. If the original norm output is $2\hat x+3$, a following scale $-1$ and shift $4$ give $-2\hat x+1$ with the same normalized $\hat x$. One may then fold a compatible adjacent inference-mode batch norm into a convolution using its frozen moments; that optional graph rewrite is distinct from folding SSF into the norm's affine parameters.

**A real limit in the release.** ConvNeXt-B's default `norm_pre` is an identity. The last SSF operates on the completed residual-stage output, followed by average pooling, the head's input-dependent layer norm, and then its linear classifier. An affine channel transform commutes with full average pooling, but generally cannot commute through the head norm. Changing the last residual branch's projection misses the skip. With `head_norm_first=True`, the explicit SSF branch calls the same nonidentity `norm_pre` twice before the pair, whereas the native forward calls it once. Folding into that shared module changes its first use as well. These require a proven whole-graph transformation or a retained operation. In an alternative architecture, place the last pair *after* the head norm, then retrain and compare; relocating an already learned input-side pair changes the function. In the reviewed source, the standard ViT with class-token readout, bias-bearing projections and final affine norm has directly foldable sites. The public evaluator loads a model with explicit SSF, and we found no full-model merge routine in that revision. Figure 3 is published measurement, not a verification that every such configuration exports unchanged. [ConvNeXt.forward_features and head construction](https://github.com/dongzelian/SSF/blob/e94e0e704a4ece1986a537c97a95158b46838f71/models/convnext.py) · [Author evaluator](https://github.com/dongzelian/SSF/blob/e94e0e704a4ece1986a537c97a95158b46838f71/validate_ood.py)

Equivalence is algebraic in real arithmetic. Mixed precision, quantization, changed summation order and fused kernels affect actual logits. Verify on target dtype/device using tolerances fixed before looking at the comparison, including near decision boundaries; compare decisions as well when that is the serving contract. Export each task from its own unfused snapshot. Folding a second time compounds coefficients. Keep trainable pairs and optimizer state for a resumable checkpoint; a single merged deployment copy generally cannot identify their original decomposition. For many tasks, store one shared base plus small bundles and materialize selected model copies on demand. Storing every merged backbone consumes one full set of weights per task.

## Fit, choose and evaluate one task

The published recipes use 224-pixel crops. Fine-grained recognition uses random resized crop and horizontal flip, while VTAB uses direct resize. The released ViT-B definition uses its pretrained input statistics (Inception-style mean and standard deviation of 0.5 per channel by default). Record the loader's actual overrides, interpolation, crop and label order. In the release, ordinary optimizer grouping exempts one-dimensional parameters and biases from weight decay. This includes SSF vectors; the advertised 0.05 decay still applies to eligible matrices such as a classifier weight. The parameter-name filter keeps `head.` weights, so a ConvNeXt head may also update the head norm. The trainer calls model training mode: frozen weights do not automatically turn off stochastic depth or dropout. [Optimizer](https://github.com/dongzelian/SSF/blob/e94e0e704a4ece1986a537c97a95158b46838f71/optim_factory.py) · [Training](https://github.com/dongzelian/SSF/blob/e94e0e704a4ece1986a537c97a95158b46838f71/train.py)

| ViT-B training setting | Configuration in the released launcher |
| --- | --- |
| CIFAR-100 (full 50,000 training examples) | Four processes, batch 32 each, AdamW peak rate 0.001, 100 nominal epochs, ten warm-up epochs from $10^{-7}$, cosine to $10^{-8}$, weight decay 0.05, drop path zero, mixed precision and exponential moving average (EMA) 0.99992. Full tuning uses 0.00005. Default mixup/cutmix strengths are 0.8/1.0 and label smoothing 0.1. |
| ImageNet-1K | Eight processes, batch 32 each, 30 nominal epochs and five warm-up epochs, SSF rate 0.001, drop path 0.1, EMA 0.99992. Full tuning uses 0.0001 and drop path 0.2. The clean comparison therefore changes optimization and regularization as well as the trainable parameter set. |
| VTAB-1k | Example: CLEVR/count uses two processes at 32 each, 100 nominal epochs, ten warm-up epochs, rate 0.002, requested decay 0.05, drop path 0.1, direct resize, no mixup, cutmix or smoothing, no EMA flag. Selected task scripts span rates 0.001–0.05; CLEVR/distance uses 0.05, VTAB's CIFAR subset uses 0.005. |
| Fine-grained tasks | Per-task launchers differ. Stanford Cars uses rate 0.02, drop path zero and EMA 0.9998. NABirds uses 0.0002 with drop path 0.1. A fixed site map does not remove task-specific choices of rate, dropout or classifier width. |

The paper gives nominal epoch counts for CIFAR/ImageNet. The release uses timm's scheduler and a default ten cooldown epochs; the published repository's CIFAR log contains epochs 0–109, with 93.99 at epoch 92 and 93.96 at epoch 109. The trainer checks the evaluation loader every epoch and compares top-1, using EMA metrics when enabled. Its VTAB reader currently binds training to `train800val200.txt` and evaluation to `test.txt`; 800/200 search manifests appear as commented alternatives. Rerunning that default with best-checkpoint selection would use the test split for selection. These files do not prove how the historical authors selected every table entry. For independent assessment, tune on 800/200, freeze rate, schedule, endpoint and weight flavor, refit on all 1,000 and evaluate on test once. For FGVC use a supplied validation split, or a fixed train-only split when missing. Standard CIFAR-100 has 50,000 train/10,000 test; choose an inner validation split for any fresh selection. Keep ImageNet-A/R/C out of clean-model selection. [Supplement Table 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Supplemental-Conference.pdf) · [VTAB reader](https://github.com/dongzelian/SSF/blob/e94e0e704a4ece1986a537c97a95158b46838f71/data/vtab.py) · [Launchers](https://github.com/dongzelian/SSF/tree/e94e0e704a4ece1986a537c97a95158b46838f71/train_scripts/vit) · [CIFAR log](https://github.com/dongzelian/SSF/blob/e94e0e704a4ece1986a537c97a95158b46838f71/log/cifar100.csv)

Inputs are raw image IDs, a label map, immutable base, declared site list, train/validation/test manifests, candidate recipes, training seeds, and allowed training/selection budgets. A recipe fixes train/eval transforms, scheduler including cooldown, batch size, label smoothing, mixing probability and coefficient distributions, weight decay groups, raw versus EMA evaluation and head. The algorithm is a portable split-safe protocol. `forward` uses the ViT routine above or the corresponding native family graph with `after` at its declared sites. With a head-only or full recipe, those same calls are identities. Predictions are real class scores in saved class order and retain the batch dimension. Failed checks invalidate the current isolated run, including conversion and export; selection and seed averages do not silently include incomplete runs.

```text
predict_raw(M,raw):
    M.eval(); X = M.task.eval_transform(raw); z = forward(M,X)
    require(finite(z) and shape(z)==[len(raw),len(M.task.classes)])
    return z

accuracy(M,ids,eligible):
    hits=n=0
    for raw,source_labels in batches(ids):
        z = predict_raw(M,raw); ordered = eligible.class_ids_in_dataset_order
        require(unique(ordered) and nonempty(ordered))
        idx = [M.task.class_to_col[c] for c in ordered]
        y = [eligible.local_id_from_source(s) for s in source_labels]
        require(all(0<=label<len(idx) for label in y))
        hits += sum(argmax(z[:,idx],axis=1)==y); n += len(y)
    require(n==len(ids) and n>0); return hits/n

fit(base,cfg,ids,seed,through_epoch,val=None):
    require(nonempty(ids) and 1<=through_epoch<=cfg.total_epochs)
    M = initialize_candidate(base,cfg,seed,ids); bind_class_map_and_transforms(M,cfg)
    opt = AdamW(trainable_groups(M,decay_1d_and_bias=0,other_decay=cfg.wd),lr=cfg.peak)
    require(optimizer_parameter_ids(opt)==parameter_id_set(M.trainable_parameters()))
    EMA = independent_copy_and_rebind(M) if cfg.use_ema else None
    for epoch in range(1,through_epoch+1):
        M.train(); schedule.set_for_epoch(opt,epoch,cfg.original_schedule)  # same horizon in refit
        for raw,y in seeded_training_batches(ids,epoch,seed,cfg):
            x=cfg.train_transform(raw); T=smoothed_one_hot(map(y,cfg.classes),cfg.smoothing)
            if cfg.draw_mixing():
                perm,lambda_mix,patch = draw_permutation_lambda_patch(cfg,x)
                if patch: x=replace_patch(x,x[perm],patch); lambda_mix=1-actual_patch_area_fraction(patch,x)
                else: x=lambda_mix*x+(1-lambda_mix)*x[perm]
                T=lambda_mix*T+(1-lambda_mix)*T[perm]
            opt.zero_grad(); z=forward(M,x); require(finite(z))
            loss=-mean_over_examples(sum_over_classes(T*log_softmax(z,axis=class)))
            require(finite(loss)); backward_and_unscale_if_needed(loss)
            require(finite(present_gradients(opt))); opt.step()
            require(finite(M.numeric_state()) and finite(opt.numeric_state()))
            if EMA: update_ema_from_accepted_step(EMA,M,cfg.ema_decay)
        selected_state = EMA if cfg.use_ema else M
        require(finite(selected_state.numeric_state()))
        if val is not None: track_validation(epoch,accuracy(selected_state,val,cfg.all_classes))
    return training_record(selected_state,tracked_epoch_scores_if_any)

choose_refit_test(base,task,method):
    entries=[]
    for order,cfg in enumerate(task.grid[method]):
        run=try_fit(base,cfg,task.search_train,task.search_seed,cfg.total_epochs,task.val)
        if run.failed: log_failure(run); continue
        for epoch,score in run.epoch_scores: entries.append((score,-epoch,-order,cfg))
    require(nonempty(entries)); score,neg_epoch,_,cfg=max_by_first_three(entries)
    for seed in task.final_seeds:
        R=try_fit(base,cfg,task.final_train,seed,-neg_epoch,val=None)
        if R.failed: mark_incomplete(seed,R.reason); continue
        staged = make_task_artifact(R.selected_state,base,cfg)
        M = restore_exact_staged_artifact(staged,base).eval()
        require(equal_named_state_and_buffers(M,R.selected_state))
        check_finite_raw_parity_and_class_order(M,R.selected_state,task.fixed_non_test_fixtures)
        frozen_score[seed]=accuracy(M,task.test,cfg.all_classes)
        commit_verified_local_artifact_atomically(staged,seed) # identical staged bytes, no second serializer
    require(all_declared_seeds_complete_and_nonempty()); return mean(frozen_score.values())

make_task_artifact(selected,base,cfg):
    manifest = capture_base_digest_native_architecture_site_specs_transforms_classes_and_weight_flavor(selected)
    current = named_parameters_and_persistent_buffers(selected)
    if cfg.method == full: tensors = copy_all(current)          # trained backbone and head
    else:
        reference = immutable_name_to_tensor_map(base)
        tensors = {n:copy(v) for n,v in current if n not in reference or not bit_identical(v,reference[n])}
        tensors.update(copy_all(target_head_and_site_state(selected)))
    return privately_serialize(manifest,tensors,full_state=(cfg.method==full),form="explicit")

initialize_candidate(base,cfg,seed,ids):
    if cfg.method == pair_mix:
        # transfer from an existing SSF fit on these IDs with a predeclared recipe, never outer test
        prior=fit(base,cfg.fixed_ssf_parent_recipe,ids,seed,cfg.parent_epochs,val=None)
        return extend_pairs(prior.selected_state,cfg,cfg.fixed_training_fixtures(ids))
    return build_task(base,cfg,seed)
```

For restoration, reconstruct the native graph and fresh task head from the manifest, bind each saved site by call ID, load the indicated base weights (or the complete state for full tuning) and overlay all saved tensors by exact name and shape. Verify the class map, missing/extra tensor keys and base digest. The restored state, including buffers, must match the selected state before the held-out or shifted score is computed.

The EMA update uses the current unfused model with $\bar\theta\gets q\bar\theta+(1-q)\theta$ and an explicit buffer policy compatible with the checkpoint. In timm 0.6.5, ModelEmaV2 traverses the full state dictionary, including frozen tensors and buffers. A release-compatible compact export must compare restored raw or EMA tensors to the shared base and save every differing tensor or fall back to the full selected state. The portable alternative fixes immutable base values during averaging and documents that change. Preserve the raw model, EMA copy when used, optimizer moments, scheduler progress, random state, sampler and mixed-precision scaler to resume a run. Export **the same** weight flavor selected for evaluation; a filename for the best checkpoint does not establish which internal state is being loaded. The released out-of-distribution evaluator uses timm 0.6.5's `resume_checkpoint`, which reads the raw `state_dict` of an ordinary multi-state checkpoint, while the trainer can select that epoch by EMA score. A reproduction should identify whether the checkpoint field loaded actually matches the one scored. A head-only baseline may cache immutable features when the transform and host are deterministic. SSF features change after optimization. [timm checkpoint reader](https://github.com/huggingface/pytorch-image-models/blob/v0.6.5/timm/models/helpers.py) · [timm weight averaging](https://github.com/huggingface/pytorch-image-models/blob/v0.6.5/timm/utils/model_ema.py) · [timm scheduler](https://github.com/huggingface/pytorch-image-models/blob/v0.6.5/timm/scheduler/scheduler_factory.py)

### Test under shifted image distributions

Inputs are one preselected ImageNet-1K task, its canonical integer-to-synset mapping, the known ordered 200-class maps for ImageNet-A and ImageNet-R, clean labels and the corrupted ImageNet-C directories. A/R labels in a 200-class folder order must be aligned with the selected **1000-way output columns**, with the same mapping on each batch. For C, all 1,000 classes are eligible: compare the error at five severity levels to the reference AlexNet error for the same corruption, then average over the 15 standard corruptions. Report fractions as percentages. The public evaluator reads four additional corruption directories but only names in the reference dictionary contribute to mean corruption error (mCE).

```text
score_shifted(fixed_model,A,R,C,alex_error):
    for split in [A,R]:
        eligible = ordered_synsets_and_source_label_mapping(split, fixed_model.task.class_to_col)
        require(len(eligible.class_ids_in_dataset_order)==200)
        top1[split.name]=100*accuracy(fixed_model,split.ids,eligible)
    ratios=[]
    require(len(alex_error)==15)
    for corrupt,ref in alex_error.items():
        require(ref>0); rates=[]
        for severity in [1,2,3,4,5]:
            rows=C[corrupt,severity]; require(complete_expected_id_set(rows))
            rates.append(1-accuracy(fixed_model,rows,fixed_model.task.all_classes))
        ratios.append(mean(rates)/ref)
    return top1,100*mean(ratios)
```

For a true subset class whose logit is 3, an excluded class logit of 9 must not overturn a correct A/R prediction if the largest other eligible score is 2. For one corruption with 30% average error and 60% AlexNet reference error, the percentage mCE contribution is 50. Train on clean ImageNet; evaluating five severities does not create five training sets. Table 7 reports clean/A/R top-1 and C mCE of 83.10/45.88/56.77/41.47 for SSF and 83.58/34.49/51.29/46.47 for full tuning. Linear probing gives 82.04/33.91/52.87/46.91. A/R have 7,500/30,000 images, respectively. The comparison establishes results on these specific shifts with one benchmark procedure. It does not identify preservation of pretrained knowledge as the cause. [Table 7](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Paper-Conference.pdf) · [Released evaluator](https://github.com/dongzelian/SSF/blob/e94e0e704a4ece1986a537c97a95158b46838f71/validate_ood.py) · [AlexNet denominators](https://github.com/dongzelian/SSF/blob/e94e0e704a4ece1986a537c97a95158b46838f71/utils/mce_utils.py)

## Evidence, alternatives and cost

| Comparison | SSF | Full tuning | What changes the interpretation |
| --- | ---: | ---: | --- |
| Five FGVC tasks, mean top-1 | 90.72 | 88.54 | Deep visual prompt tuning (VPT) gives 89.11. Stanford Dogs favors deep VPT (90.2 versus 89.6); SSF's strongest change against full is Cars (89.2 versus 84.5). |
| VTAB-1k, equal-weight 19-task mean | 73.10 | 65.57 | Deep VPT gives 69.43. Compute one top-1 per task, then average the 19 means. Group averaging with equal weight for three unequal-sized groups changes the result. Some baselines are imported from VPT. |
| ViT-B CIFAR-100 / ImageNet-1K, top-1 | 93.99 / 83.10 | 93.82 / 83.58 | A 0.17-point CIFAR margin and 0.48-point ImageNet deficit make a data-size account plausible, but task, augmentation, rate and checkpoint selection change. |
| Swin-B CIFAR-100 / ImageNet-1K | 93.06 / 84.40 | 93.85 / 85.20 | Both favor full. ConvNeXt-B gives 93.45/84.85 versus 94.14/85.80. AS-MLP-B, pretrained on ImageNet-1K instead of 21K, gives 88.28 versus 89.96 on CIFAR-100. |

Tables 3–5 report average trainable counts for the corresponding tasks including the head. For FGVC they are 0.39M SSF and 0.85M deep VPT; on VTAB, 0.24M and 0.60M. For the released standard ViT-B, the six per-block output widths sum to $11D$. Including patch projection and final norm, the scales and shifts total $2(12\cdot11+2)\cdot768=205{,}824$. A 100-class affine head adds 76,900, totaling 282,724 ($0.28$M); a 1000-class head makes the total 974,824. A fixed insertion map has a class-count-dependent head and a task-specific fit. [Tables 1–5 and 6](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Paper-Conference.pdf)

The training forward adds one multiplication and addition per selected feature element, preserves sequence length, and pays for backward gradients and saved activations throughout the relevant backbone. Savings in parameter gradients, optimizer state and task storage need not imply proportional savings in peak memory or training time. For a compatible fully folded model the inference operation count is the native model's count. Retrieving a base, materializing a task and sharing an already folded model are distinct costs. The compact-task storage estimate excludes any full per-task fallback required by a selected EMA state. Figure 3 measures batch 16 on one GeForce RTX 2080 Ti with mixed precision and compares VPT-Shallow/Deep at 200/50 prompts. Read approximately from the plotted axes, SSF is around 140 ms and 4.7 GB for training, and 37 ms and 1.85 GB for inference. The training-time/memory bars are closer to deep VPT than to linear probing; the inference bars are close to the native reference. Remeasure batch, warm-up, precision, graph and peak-memory policy on the target. [Figure 3, §§3.3–4.2](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Paper-Conference.pdf)

Table 6 increases the number of *early* SSF blocks on CIFAR-100. Zero, two, four, eight and twelve give 88.70, 92.69, 93.30, 93.60 and 93.99. Depth varies alongside the number of trained pairs. Removing feedforward sites gives 93.46 versus 93.69 after removing attention sites, with different parameter counts; removing embedding or normalization sites gives 93.91 or 93.80. Shift-only gives 93.49, scale-only 93.74, norm-only 93.26 and scalar scale 93.59. The shift-only run changes initialization/optimization and site coverage versus updating original biases (93.39). Figures 4–5 show different weight histograms and higher final-layer similarity to full tuning in the displayed comparison. Supplement Figures 1–2 show clusters and selected attention maps, including a failed SSF prediction. Similar representations or centered feature distributions do not identify a causal mechanism. The checklist says part of the experiments were repeated; it gives no per-row uncertainty for these small margins. [Main Table 6 and Figures 4–5](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Paper-Conference.pdf) · [Supplement §C](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Supplemental-Conference.pdf)

The paper draws on feature-wise linear modulation (FiLM), normalization affine parameters, and structural reparameterization. FiLM generates coefficients from conditioning information, so a single static set of fused weights generally cannot serve all inputs. The activation-scaling method $(\mathrm{IA})^3$ learns fixed vectors at selected key, value and feedforward sites on language models. It provides a targeted scale-only control. FiLM Transfer (FiT) learns task-level pairs in a frozen vision backbone, but its support-derived classifier and episodic optimization change the comparison. Low-rank adaptation (LoRA) adds new directions to a weight matrix and can also merge into a dense layer. SSF's output update is $\Delta W=(\operatorname{diag}(s)-I)W$: its rank can be high, yet every changed row remains proportional to the same original row. A low-rank update can rotate rows. Compare these under identical splits, heads, initial features, update counts and separately budgeted tuning. To test a distribution-alignment explanation, also compare fixed source/target channel-moment matching (computed from training data) to learned pairs, and repeat with more labels while holding the task fixed. [FiLM](https://arxiv.org/abs/1709.07871) · [Activation scaling](https://arxiv.org/abs/2205.05638) · [FiT](https://openreview.net/pdf?id=F3N4XrLCCm) · [LoRA](https://arxiv.org/abs/2106.09685)

## Transfer and a modification to test

**Published dense transfer.** The supplement uses ImageNet-1K-pretrained Swin-T with Mask R-CNN on COCO (118K train, 5K val, twelve epochs) and UPerNet on ADE20K (20,210 train, 2,000 val). The “linear” dense baseline freezes the backbone and fits the neck and heads, which are substantial learned networks. COCO box/mask average precision (AP) is 34.9/33.5 for SSF, versus 31.7/31.2 head/neck only, 33.8/32.5 for VPT-Deep and 43.7/39.8 for full tuning. ADE20K single/multiscale mean intersection-over-union is 38.9/39.8 for SSF against 44.5/45.8 for full. These tasks require preserving spatial features at several resolutions. The small-parameter classification results cannot predict the accuracy of box localization or per-pixel labeling. [Supplement §§A.3–B and Table 2](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Supplemental-Conference.pdf)

Inputs are a native Swin-T dense-task graph with its pretrained stage widths 96,192,384,768, original image geometry and pixel masks, task annotations, and a configured Mask R-CNN or UPerNet stack. The latter are inherited task mechanisms; the SSF change is to the *backbone producer* of their four stage features. Use stage outputs before patch merging, keep spatial order and the task runner's stage output norms. Match shared pretrained blocks by architecture and shape; the original classification head and final global pool have no destination. Map labels and boxes using the native dataset codec, preserve crowd/ignore masks, and apply the same geometric augmentations to images and annotations. Scale and shift pairs are learned on the target task. The illustrative transfer below defines the contract where the supplement omits exact training files.

```text
dense_task(base,cfg,seed):
    M = instantiate_native_dense_detector_or_segmenter(cfg)
    M.backbone.load_matching_pretrained_stem_and_stages(base)
    M.sites = attach_diagonal_pairs_to_executed_host_sites(M.backbone,cfg.sites,seed)
    M.after = bind_to_receiver(after,M); M.task=cfg
    initialize_new_task_neck_heads_and_output_norms_as_declared(M,cfg)
    select_parameter_ids(M, train=M.sites.parameters + M.task_neck_and_heads.parameters
                             + cfg.explicit_new_output_norm_parameters,
                          freeze=all_remaining_parameters)
    return M

spatial_features(M,x):
    X,H,W=M.backbone.patch_embed_then_position(x,after=M.after)  # padding geometry retained
    features=[]
    for stage in M.backbone.stages:
        for block in stage.blocks: X=block(X,H,W,after=M.after)  # wrap actual affine sites
        features.append(to_BCHW(stage.output_norm(X),H,W))
        if stage.has_merge: X,H,W=stage.merge(X,H,W,after=M.after)
    return features

fit_or_predict_dense(M,raw,annotation,training):
    x,meta,y=M.task_pipeline(raw,annotation,training)
    maps=spatial_features(M,x)
    if M.task.kind==instance:
        pyramid=M.neck(maps)
        if training:
            proposals,rpn_losses=M.region_proposal_training(pyramid,meta,y.boxes,y.crowd)
            roi_losses=M.roi_training(pyramid,proposals,meta,y.classes,y.boxes,y.masks,ignored_or_crowd=y.crowd)
            return sum_native_weighted_losses(rpn_losses,roi_losses)
        proposals=M.region_proposal_inference(pyramid,meta)
        return M.roi_decode_and_restore(pyramid,proposals,meta)  # boxes, class scores, instance masks
    if training: return M.upernet_main_and_aux_losses(maps,y.pixel_ids,ignore=y.void)
    return M.upernet_logits_restored_to_original_image(maps,meta)

evaluate_dense(M,loader):
    M.eval()
    confusion=zeros([150,150]) if M.task.kind==semantic else None
    for raw,id,truth in loader:
        pred=fit_or_predict_dense(M,raw,None,False)             # no target supplied at inference
        if M.task.kind==instance: add_to_COCO_evaluator(id,pred,truth)
        else: add_valid_pixel_pairs(confusion,truth,argmax(pred,axis=class),M.task.codec)
    if M.task.kind==instance: return standard_COCO_box_and_mask_AP_separately()
    I=diag(confusion); U=row_sums(confusion)+column_sums(confusion)-I
    require(any(U>0)); return mean(I[U>0]/U[U>0])
```

For a padded $224\times224$ input, the four spatial grids are $56^2,28^2,14^2,7^2$ at strides 4, 8, 16 and 32. A box proposal uses these maps at its own image's coordinates. Pooling them to the classification vector before calling the neck would discard that information. Fit by differentiating the summed native task loss through the neck/head and un-detached maps into SSF; preserve optimizer, normalization-buffer and label-codec state. For multiscale semantic evaluation, align each view's class scores to the original geometry using its transform, combine under the declared native inference policy, then take one argmax and update the confusion matrix. A COCO runner computes detection/instance AP by class and intersection-over-union thresholds with crowd handling. Both region-proposal and region-of-interest assigners receive ignored boxes and follow their configured overlap thresholds. The classification export routine explicitly excludes dense tasks; dense serving here uses the unfused native detector or segmenter. The particular historical SSF placements, dense head/checkpoint configurations, multi-view scales and evaluator revision were not released with the inspected classification code. Implement the named runner or pin the matching native configuration before claiming a dense-table reproduction. [Supplement](https://proceedings.neurips.cc/paper_files/paper/2022/file/00bb4e415ef117f2dee2fc3b778d806d-Supplemental-Conference.pdf) · [Swin-T UPerNet reference configuration](https://github.com/SwinTransformer/Swin-Transformer-Semantic-Segmentation/blob/main/configs/swin/upernet_swin_tiny_patch4_window7_512x512_160k_ade20k.py)

**Proposed extension when per-channel scaling underfits.** At chosen dense output projections, let disjoint channel pairs exchange a learned amount of their original output. For channels $j,k$, replace $s_jz_j+t_j$ by $s_jz_j+t_j+r_{jk}z_k$, and symmetrically add $r_{kj}z_j$ to output $k$. This adds two parameters per pair, allows local mixtures of pretrained output rows and uses the same dense operator after folding. Start both new coefficients at zero on an existing validated SSF task; the initial function and all existing parameters are preserved. The two new input features already differ, so independent zero coefficients can acquire different gradients on update one. Use a training-only fixed channel pairing or a seeded permutation, stored with the task. Avoid output-normalization sites and depthwise filters for this experiment: a dense mixture may not fit a diagonal norm coefficient or the original convolution groups. A low-rank update, or bias/scale only, remains a distinct comparator. This is an engineering proposal with no reported measurement.

Inputs are a trained explicit SSF model from the current fit IDs, the same base digest, class order and preprocessing, a nonoverlapping pairing per designated dense output, and fixed non-test calibration examples. Keep learned pairs, head, floating buffers and any normalization affine state. This conversion initializes fresh optimizer/EMA state for the new phase. The caller's normal forward invokes `after` at this same site, and the one-model export uses `channel_matrix`. No task labels are needed for serving. A chosen parent and the continuation arm must receive the same total training/image budget as their controls.

```text
extend_pairs(parent,cfg,raw_checks):
    require(parent.task.method==ssf and parent.form=="explicit")
    require(same_base_classes_views_and_readout(parent,cfg) and count_distinct_images(raw_checks)>=2)
    M=independent_copy_and_rebind(parent); M.task=cfg; M.eval(); parent.eval()
    for spec in cfg.pair_sites:
        i=M.sites[spec.call]; require(i.kind==diagonal and i.producer.is_dense)
        i.disjoint_pairs=validate_unique_distinct_indices(spec.pairs,i.output_channels)
        i.kind=pair_mix; i.off=trainable_zeros_for_both_directions(i.disjoint_pairs)
        register_named_site_parameters(M,i.id,i.off)
    active=parameter_id_set(M.head.parameters()) | parameter_id_set(all_site_parameters(M))
    for param in M.parameters(): param.requires_grad = id(param) in active
    require(frozen_host_parameters_and_buffers_match(parent,M))
    check_finite_raw_parity_and_class_order(parent,M,raw_checks)
    # Track a real task logit through the fitted head on float64/float32 calibration copies.
    # Pick a deterministic raw fixture, class column and coefficient with demonstrable sensitivity.
    found=False
    for raw,class_col,i,j,k in fixed_fixture_logit_and_coefficient_combinations(M,raw_checks):
        r=i.off[j,k]; L=predict_raw(M,raw)[0,class_col]  # eval mode, autograd still enabled
        grad_vector=autodiff(L,i.off,allow_disconnected=True)
        grad=element_or_disconnected(grad_vector,j,k)
        h=cfg.finite_difference_step; orig=read(r)
        assign(r,orig+h); plus=predict_raw(M,raw)[0,class_col]
        assign(r,orig-h); minus=predict_raw(M,raw)[0,class_col]; assign(r,orig)
        numerical=(plus-minus)/(2*h)
        if abs(numerical)>cfg.sensitivity_floor:
            require(grad is connected and close(grad,numerical,cfg.derivative_tolerance)); found=True; break
    require(found); clear_gradients(M); check_finite_raw_parity_and_class_order(parent,M,raw_checks)
    require(parameter_id_set(M.trainable_parameters())==active)
    return M   # initialize_candidate -> fit -> validation/refit -> fold_task

compare_continuations(task,base):
    for parent_seed in task.seeds:
        # All branches share the frozen fit-only parent and calibration images for that split.
        compare_on_same_validation(parent_seed,[continue_diagonal, extend_pairs, low_rank_control],
                                   equal_total_steps_and_search_budget=True)
    return keep_only_if_gain_repeats_within_parameter_and_serving_budget()
```

With $z=(2,3)$ and an initially zero $r_{01}$, the first consumer's derivative with respect to $r_{01}$ is 3. Unlike increasing one scalar scale, this can change output 0 even when its own feature is zero and its partner is active. Tune the continuation peak rate on an equal-size grid around the chosen diagonal parent's rate. Zero-initialized off-diagonals receive no initial decay update, but the effective policy for their later values must be declared: store them as a one-dimensional vector to use the original vector no-decay group, or assign that group explicitly. If training loss still saturates with both models and a budget-matched low-rank or last-stage update helps, the pair constraint may be too restrictive. If gains disappear with a shuffled pairing or extra epochs of diagonal SSF, record that before attributing improvement to specific channel interactions.

## Remaining limits and review

Fit/validation splits, actual selected epochs, seed-level uncertainty, raw versus EMA state, and exact deployment conversion are not recoverable for every historical row. The paper establishes an input-independent modulation, a local algebraic folding rule, and results on specific classification and dense benchmarks. Static single-model folding requires compatible producer/consumer geometry, channel ownership and target parameter schema. Conditional modulation, edits across nonlinearities, ambiguous layout or quantized export need an explicit reference comparison. This study did not run optimization, inference or timing. Sources
