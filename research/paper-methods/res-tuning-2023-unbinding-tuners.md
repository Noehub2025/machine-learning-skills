# Res-Tuning and its detached bypass

Zeyinzi Jiang, Chaojie Mao, Ziyuan Huang, Ao Ma, Yiliang Lv, Yujun Shen, Deli Zhao and Jingren Zhou, *Res-Tuning: A Flexible and Efficient Tuning Paradigm via Unbinding Tuner from Backbone*, NeurIPS 2023. References to figures and pages use the supplied 28-page edition. [Paper](https://arxiv.org/abs/2310.19859v1)

## What the method changes

Use an **injected tuner** when the task needs to change what later frozen layers see. Use a **bypass** when the same expensive backbone must serve several task heads or training memory is tight. The injected model sends a learned correction into the next backbone operation. A bypass instead reads intermediate features from an unchanged backbone, combines them in a separate branch and sends the result to the output head. These models have different functions and different backward passes.

Three claims support different decisions. First, the output of concatenated-key attention can be reconstructed exactly from two smaller attention problems if their outputs receive the correct share of the original softmax denominator. Second, the resulting forms suggest *new* choices of tuner and attachment site, such as a learned prompt branch alongside a feed-forward network. Third, stopping all return paths into the backbone creates a new memory-efficient architecture. Only the first claim and the corresponding rerouting of a post-operation adapter establish equal outputs under matching conditions. Similar benchmark accuracies cannot prove that two trained models compute the same function. [Paper, §§2–3 and Appendix A](https://arxiv.org/pdf/2310.19859v1)

### Construction and predecessors

He et al. had already derived a gated split for prefix attention and described where hidden-state updates enter a network. Jiang and colleagues' earlier U-Tuning study placed parallel adapters, prompts and prefixes at different operations and investigated channel-wise scaling. Ladder Side-Tuning trained a narrow side network from intermediate backbone features while avoiding backbone backpropagation. The 2023 Res-Tuning study connects those choices, tests single, dual and triple attachment sites, and evaluates detached horizontal and vertical tuners on classification and latent diffusion. Its Figure 8 is closer to a ladder network than to an adapter inserted between two blocks. The public implementation supplies an especially informative alternative to the paper's gated bypass. [Unified view, §3](https://arxiv.org/pdf/2110.04366) · [U-Tuning, §§3–5](https://arxiv.org/pdf/2303.00690) · [Ladder Side-Tuning, §3](https://papers.nips.cc/paper_files/paper/2022/file/54801e196796134a2b0ae5e8adef502f-Paper-Conference.pdf)

## Unbind attention without changing it

For one batch item, one attention head and one destination query $q$, split the visible keys into ordinary tokens $X$ and tuning tokens $P$. A logit is $\ell_j=q^\top k_j/\sqrt{d_h}+a_j$, including the host's position bias and visibility mask. Define $Z_G=\sum_{j\in G}\exp(\ell_j)$ for group $G$ and $A_G=\sum_{j\in G}\exp(\ell_j)v_j/Z_G$ for a nonempty group. The output is $(1-\lambda)A_X+\lambda A_P$ with $\lambda=Z_P/(Z_X+Z_P)$. The coefficient varies with the query, head, input, mask and keys. Writing a residual around the original attention requires $\lambda(A_P-A_X)$, including the subtracted ordinary output. Simply adding a prefix-only attention result or learning a constant gate defines another function. [Paper, Eqs. 1–5, 9–13](https://arxiv.org/pdf/2310.19859v1)

Inputs are projected per-head token rows with original IDs. For prompts, project both ordinary and prompt input vectors with the same frozen query, key and value matrices and the same biases and positional rules as the original model. A prefix supplies key/value rows directly and introduces no query rows. Each head preserves the original key/value alignment. The procedure assumes attention dropout is off; for equal stochastic training use the same per-query/key dropout mask on normalized probabilities. Softmax normalization uses the pre-dropout denominator. Valid query rows have at least one visible key across the two sets. If the host defines a zero output for a padded query, handle that row before attention in both paths.

~~~text
group(q, keys, values, allowed, bias, d):
    J = [j for j in original_key_order(keys) if allowed(q.id, keys[j].id)]
    if empty(J): return (-infinity, zeros(value_width))
    score = [dot(q.vector,keys[j].vector)/sqrt(d) + bias(q.id,keys[j].id) for j in J]
    require every element of score finite
    lz = logsumexp(score)
    a = sum(exp(score[i]-lz)*values[J[i]] for i in range(len(J)))
    return lz, a

split_attention(X, P, kind, keep_prompt_rows, host):
    # X and P carry their original sequence positions, independent of group storage order.
    for batch_item in batch:
        for h in host.heads:
            Qx,Kx,Vx = host.project_rows(X[batch_item],h)
            if kind == prefix:
                Kp,Vp = P.projected_key_values(h); queries = Qx
            else:
                Qp,Kp,Vp = host.project_rows(P.input_rows(batch_item),h)
                queries = Qx plus Qp if keep_prompt_rows else Qx
            for q in queries:
                bx, ax = group(q,Kx,Vx,host.allowed,host.bias,host.key_width)
                bp, ap = group(q,Kp,Vp,host.allowed,host.bias,host.key_width)
                require at least one of bx,bp finite
                total = logaddexp(bx,bp)
                out[batch_item,q.id,h] = exp(bx-total)*ax + exp(bp-total)*ap
        for id in original_destination_order(queries):
            output[batch_item,id] = host.output_projection(concat_heads(out[batch_item,id,:]))
    return output                                             # keyed by original destination ID

attention_sublayer(state, tuner, host):
    X = host.pre_attention_norm(state.content_rows)
    P = tuner.projected_prefix if tuner.kind==prefix else host.prepare_prompt_rows(state,tuner)
    O = split_attention(X,P,tuner.kind,host.propagates_prompt_outputs,host)
    for i in batch:
        for row in host.retained_destination_rows(state[i],tuner):
            next[i,row.id] = row.pre_attention_residual + O[i,row.id]
    return next                                              # caller applies normal FFN to every retained row
~~~

The last caller shows a pre-normalization transformer. For a different host, leave the residual, layer normalizations, projection and dropout in their original positions. Prepare prompt rows with the same embedding, position assignment and per-row normalization the concatenated algorithm would use. If prompts persist into the next layer, propagate their updated hidden states, including the feed-forward sublayer. Dropping the prompt queries is exact only when no subsequent consumer needs their output, for example when the next layer replaces all prompt rows. Keeping an original token's numeric position after splitting is essential for causal masks, relative biases or rotary position encoding. Shared projection parameters and gradients through the gates must remain shared. The decomposition reorganizes the same edges. It need not reduce total attention work.

With two content keys of score 0 and values 0 and 6, and one prefix key of score $\log 2$ and value 10, the groups have masses 2 and 2. The answer is 6.5. With prefix score 0 its mass is 1 and the answer becomes $16/3$, although its local attention output is still 10. Masking both content keys gives 10. For a carried prompt query, the content and prompt groups must be evaluated again using that prompt query. Its content mass generally differs from the content-query mass. A separate constant or detached gate will fail even when it happens to match one forward value. For example the derivative of the output with respect to the single prefix logit in the first case is $\lambda(1-\lambda)(10-3)=1.75$.

## Place residual updates inside a frozen transformer

An adapter first computes a low-dimensional hidden vector for **each token**, then projects it back to model width. Equation 6 routes $u=\mathrm{FFN}(x)$ to both the identity path and the adapter, giving $u+\phi(uD)U$. For an exact conversion, reuse both matrices, biases, nonlinearity, scaling and the same $u$. Feeding the adapter $x$ instead makes it genuinely parallel with the feed-forward operation and changes the result in general. A frozen layer can still supply a derivative with respect to its input. Disabling that derivative breaks the update of earlier injected tuners.

Inputs are rows $x$ of width $d$, frozen pre-normalization host blocks, and per-layer optional task branches. Each bottleneck has a down matrix of shape $d$ by $r$ and an up matrix of shape $r$ by $d$, with matching biases. For the proposed feed-forward prompt branch, initialize a bank of $m$ distinct width-$d$ trainable rows and a zero trainable channel gain. Reuse this layer's frozen attention projection matrices. Softmax runs along the bank dimension, separately for each input position, head and batch row. In the alternative injected design below, the attention and feed-forward tuners tap the normalized input to their respective operations, and the block tuner taps the original block input. Every optional branch returns only its correction. If the release returns input plus correction, subtract that input before adding the result here.

~~~text
delta(x,T):
    return gelu(x @ T.down + T.down_bias) @ T.up + T.up_bias

post_ffn_adapter(x, F, T):
    u = F(x)
    return u + delta(u,T)                                   # same output as serial residual adapter

ffn_prompt(v, branch, frozen_attention):
    P = branch.prompt_bank                                  # [m,d], common to all images
    for h in frozen_attention.heads:
        Q = v @ frozen_attention.Wq[h]                      # [B,N,d_h]
        K = P @ frozen_attention.Wk[h]; V = P @ frozen_attention.Wv[h]
        weights = softmax_along_prompts(Q @ transpose(K) / sqrt(width(K)))
        ctx[h] = weights @ V                                # [B,N,d_h]; no prompt output rows
    correction = concat_heads(ctx) @ frozen_attention.Wo    # weight-only projections in this design
    return branch.channel_gain * correction                 # broadcast [d] over batch and tokens

injected_classifier(images, host, task):
    x = host.embed_with_class_token_and_positions(images)
    for l in range(host.depth):
        original = x
        u = host.norm_attention[l](x)
        a = host.self_attention[l](u)
        if task.attn[l] present: a = a + delta(u,task.attn[l])
        z = x + a
        v = host.norm_ffn[l](z)
        f = host.ffn[l](v)
        if task.ffn[l].kind == adapter: f = f + delta(v,task.ffn[l])
        if task.ffn[l].kind == prompt: f = f + ffn_prompt(v,task.ffn[l],host.attention_projections[l])
        # A missing feed-forward tuner has kind none and adds nothing.
        x = z + f
        if task.block[l] present: x = x + delta(original,task.block[l])
    return task.classifier(host.final_norm(x)[:,host.class_row,:])
~~~

This is one fully specified adapter instantiation of the flexible placement study, not a byte-for-byte reconstruction of its experiments. A post-FFN mode uses post_ffn_adapter in the FFN slot without an additional residual adapter. A data-dependent prefix or prompt can exactly replace the host attention through split_attention. The best single-site result in Table 2a was a Res-Prompt alongside the FFN. The proposed ffn_prompt makes this choice executable. It attends from normalized FFN inputs to a learned bank, uses weight-only projections without positional bias, and adds a channel-scaled correction alongside the ordinary FFN. With two prompt keys producing equal logits and values 2 and 6, an identity output projection and unit gain add 4 to the FFN at that position. Zero gain preserves the original FFN output and has derivative 4 with respect to that gain for unit upstream sensitivity. The feature reaches the regular residual addition and the next frozen block. The exact historical per-site query and output projections, scale initialization and relationship to the main attention weights are unresolved. Compare shared projections against trainable width-matched projections at the same location. Such a learned design has no general equivalence to appending tokens inside self-attention. The first author's public guide marks Res-Adapter and Bypass as supported and Res-Prefix and Res-Prompt as pending. Appendix B Table 7 maps earlier techniques, including low-rank weight updates and bias tuning, into the broader vocabulary. Those mappings do not make them required steps. [Fig. 3 and Tables 2, 7](https://arxiv.org/pdf/2310.19859v1) · [Author's component list](https://github.com/jiangzeyinzi/swift/blob/a1abff5177706fb507a1d255109fa10a9588f88c/docs/source/GetStarted/ResTuning.md)

For $F(x)=2x$ and a linear scalar increment $T(u)=3u$, feeding the serial position at $x=1$ returns 8, and routing $x$ instead returns 5. This calculation applies to an identity activation on the fixture. For a new injected branch, retaining the original weights and initializing the up matrix and its bias to zero preserves host outputs. A nonzero random down projection gives the up matrix a first-step gradient when its hidden activation and upstream gradient are nonzero. Down weights receive a task gradient only after up weights move. Both trainable projections zero can suppress the useful weight gradients. This is an optional initialization for a new branch. In the released ResAdapter, the default is Xavier-uniform linear weights with tiny random biases; zero_init_last affects the last depth's up layer when requested, not every layer.

## Build the detached branch and train a classifier

Let $x_0$ be the tokenizer output and $x_l$ a frozen layer output. Equation 8 starts $s_0=x_0$ and uses $s_l=\lambda_l H_l(x_l)+(1-\lambda_l)V_l(s_{l-1})$. $H_l$ and $V_l$ receive different inputs and have separate parameters. Identical architecture within a family does not imply tied weights. Figure 8 illustrates another tap convention, starting at the first block and merging at later blocks. Record whether the root is a block's input or output and exactly which layers supply horizontal taps. A learned sigmoid gate initialized to an *effective* 0.5 uses a pre-sigmoid logit of zero. The paper's wording does not resolve whether its historical initializer stored a 0.5 probability or a 0.5 logit.

The original SWIFT release detaches root and stem tensors, computes the lateral and vertical outputs, **adds** them and optionally upsamples the result. Its default adapter adds its own shortcut to its increment. The example release therefore computes $H(x_l)+V(s_{l-1})$ with both shortcuts included. The source's optional within-adapter scaling is distinct from complementary gating between branches. For scalars $x_0=2,x_1=4,x_2=8$ and identity tuners, the paper's half gates give $s_1=3,s_2=5.5$. The release's sum gives 6 then 14. Neither initialization equals the ordinary final hidden state of 8. Deactivating the release adapter returns the incoming target field and restores the unmodified target forward. [Eq. 8 and Fig. 8](https://arxiv.org/pdf/2310.19859v1)

Inputs are a batch of images with stable row IDs, a deterministic frozen visual encoder in evaluation mode, one root immediately before the chosen first block and an ordered list of output taps, all of width $d$ with identical token order. For the example classifier, read the class token after the original final normalization. Branch-specific weights include all horizontal and vertical adapters, optional gate logits and a task classifier. Dictionaries of features are local to the current forward call. The optimizer primitive is standard AdamW with its own moments and update count. An optimizer update is committed only when its proposed values and derived state are finite.

~~~text
taps(images, host, selected_layers):
    require nonempty, unique selected_layers in host execution order
    taps_by_id = {}
    with gradients_disabled:
        x = host.embed_with_class_token_and_positions(images)
        for l in range(host.depth):
            if l == first(selected_layers): root = detach(x)
            x = host.frozen_block[l](x)                      # NEVER send a side activation here
            if l in selected_layers: taps_by_id[l] = detach(x)
    return root, taps_by_id, detach(x)

side(root, taps_by_id, task):
    s = root
    for l in task.selected_layers:
        h = taps_by_id[l] + delta(taps_by_id[l], task.horizontal[l])
        v = s + delta(s, task.vertical[l])
        if task.merge == paper_gate:
            g = sigmoid(task.logit[l]); s = g*h + (1-g)*v
        else: require task.merge == release_sum; s = h+v
    return s

classify_from_taps(packet, host, task):
    root, bank, last = packet
    s = side(root,bank,task)
    if task.anchor_enabled: s = last + (s-last) * task.bridge # proposed conversion below
    return task.classifier(host.final_norm(s)[:,host.class_row,:])

fit_classifier(host, task, route, train, valid, settings):
    require nonempty labeled splits, ordered classes and a positive finite schedule of updates
    freeze(host.parameters); host.eval(); require task already initialized and its trainable set explicit
    opt = AdamW_state(task.trainable_parameters,settings); best = none
    for epoch in range(settings.epochs):
        for images,y in seeded_training_batches(train):
            x = training_view(images)
            if route == injected: scores = injected_classifier(x,host,task)
            else: scores = classify_from_taps(taps(x,host,task.selected_layers),host,task)
            loss = mean_i(logsumexp(scores[i,:]) - scores[i,index(task.classes,y[i])])
            grad = differentiate(loss, task.trainable_parameters)
            candidate, moments = AdamW_propose(task, opt, grad, settings.lr(opt.step))
            if any_nonfinite(loss,grad,candidate,moments): abort_trial_and_keep_validated_snapshot()
            commit(task,opt,candidate,moments)
        hits = 0
        for images,y in valid:
            x = fixed_eval_view(images)
            scores = injected_classifier(x,host,task) if route==injected else
                     classify_from_taps(taps(x,host,task.selected_layers),host,task)
            hits += count(task.classes[first_argmax_each_row(scores)] == y)
        if best is none or hits > best.hits: best = deep_copy(task,hits)
    return best.task

classify_many(images_with_ids, host, trained_bypass_tasks):
    ids,images = unzip_in_order(images_with_ids); x = fixed_eval_view(images)
    # Tasks share host, preprocessing and root, and differ only in subsets of later taps.
    require nonempty tasks with unique IDs, unique input IDs and same_first_selected_layer(trained_bypass_tasks)
    layers = sorted_union(t.selected_layers for t in trained_bypass_tasks)
    packet = taps(x,host,layers)
    for t in trained_bypass_tasks:
        logits = classify_from_taps(packet,host,t)
        for i,id in enumerate(ids): output[t.id,id] = t.classes[first_argmax(logits[i,:])]
    return output
~~~

Training the bypass requires derivatives through the output normalization and classifier with respect to their input. Frozen normalization weights need no optimizer slots. Training an injected tuner requires derivatives through subsequent frozen operations all the way back to the tuner. With $k$ task heads consuming identical taps, the backbone forward cost is incurred once, plus $k$ side forwards. The implementation above materializes selected features with volume proportional to batch times tokens times width times number of taps. It still retains side activations for training. A single-task implementation can update the side state when each tap arrives. Saved inputs for trainable branch gradients still occupy memory. A frozen backbone's own temporary workspaces, tensor precision, resolution, optimizer slots and memory allocator affect peak device memory. Count complete training updates, validation and dispatch overhead at a fixed batch size when comparing methods.

## Carry the bypass into a conditional diffusion model

In Figure 9 the encoder and its skip connections still supply the frozen U-Net decoder. A side branch reads the middle feature and successively higher-resolution decoder features. In the first author's Stable Diffusion v1.5 fixture the root is the input to the middle block. Five lateral taps capture outputs of the middle block and the four up blocks. Their channel widths are 1280, 1280, 1280, 640 and 320. Match the actual next tap's spatial size and channel count. Some decoder blocks already upsample their output. The side result replaces the *input* to the U-Net's final normalization. Retain that normalization, its activation and the original output convolution. Blindly adding the side state to the decoder's final activation double counts the shortcut in the release. [Fig. 9 and Table 11](https://arxiv.org/pdf/2310.19859v1) · [Author's diffusion fixture](https://github.com/jiangzeyinzi/swift/blob/a1abff5177706fb507a1d255109fa10a9588f88c/tests/tuners/test_swift_restuning.py)

Inputs are normalized images and paired captions, a frozen v1.5 variational autoencoder, text encoder, conditional U-Net, original noise schedule and latent scaling, and one initialized side task. The fixture flattens each spatial position to a row. With $g$ groups the index of component $c$ in group $j$ is $cg+j$. The released defaults are four groups and a hidden width twice each group's input width. This grouped multilayer perceptron expands each group before projecting it back. Both projections and biases are shared across groups within one adapter. Different depths and horizontal/vertical adapters have separate parameters. Each transition has its own trainable convolution. Standard pseudo-linear multistep (PLMS) sampling below owns timestep ordering, history, provisional evaluations and their updates. Its callback returns a noise prediction with the same shape and row order as its latent input.

~~~text
group_adapter(x, T):
    B,C,H,W = shape(x); g = T.groups; require C divisible by g
    rows = reshape_and_permute(x, [B,C/g,g,H,W] -> [B*g,H*W,C/g])
    adjusted = rows + delta(rows,T)                         # shared projections act on C/g
    return inverse_permute_and_reshape(adjusted, original_shape=shape(x))

diffusion_taps(z,t,text,host):
    # A local trace observes this invocation only. Its callbacks return fields unchanged.
    with gradients_disabled, scoped_observers(host) as trace:
        root = trace.capture_input(host.mid_block, field=hidden_states)
        bank = [trace.capture_output(m, field=hidden_tensor) for m in [host.mid_block,*host.up_blocks]]
        last = trace.capture_input(host.final_norm, field=hidden_tensor)
        host.original_forward(z,t,text)                     # original skips and conditioning run normally
        require each requested field observed exactly once
        return detached_values(root,bank,last)              # observers removed when the scope exits

predict_noise(z,t,text,host,task):
    root, bank, last = diffusion_taps(z,t,text,host)
    s = detach(root)
    for j in range(len(bank)):
        h = detach(bank[j]); require shape(s)==shape(h)
        s = group_adapter(h,task.horizontal[j]) + group_adapter(s,task.vertical[j])
        if j+1 < len(bank):
            s = nearest_resize(s, spatial_size(bank[j+1]))
            s = conv2d(s,task.transition[j],kernel=3,padding=1,out_channels=channels(bank[j+1]))
    require shape(s)==shape(last)
    return host.output_conv(host.output_activation(host.final_norm(s)))   # input derivative retained

fit_diffusion(train, valid, host, task, settings):
    freeze_all(host); host.eval(); opt = AdamW_state(task.all_parameters,settings)
    fixtures = []
    require valid nonempty and disjoint from train by image identity
    with gradients_disabled:
        for id,image,caption in fixed_order(valid):
            z0 = host.latent_scale * sample(host.vae.encode(fixed_eval_view(image)),seed=(id,'latent'))
            ctx = host.encode_text(caption); t = seeded_uniform_time(id,host.num_train_times)
            eps = seeded_standard_normals_like(z0,seed=(id,'noise'))
            a = host.alpha_bar[t]                           # one scalar for this single image
            fixtures.append((id,sqrt(a)*z0 + sqrt(1-a)*eps,t,ctx,eps))
    best = none
    for epoch in range(settings.epochs):
        for image,caption in paired_batches(train):
            with gradients_disabled:
                z0 = host.latent_scale * sample(host.vae.encode(train_view(image)))
                text = host.encode_text(drop_caption_if_configured(caption,settings))
                t = uniform_integer_per_row(0, host.num_train_times-1)
                eps = independent_standard_normals_like(z0)
                a = reshape(host.alpha_bar[t],[batch_size(z0),1,1,1])
                zt = sqrt(a)*z0 + sqrt(1-a)*eps
            predicted = predict_noise(zt,t,text,host,task); require shape(predicted)==shape(eps)
            loss = mean_all_elements((predicted-eps)^2)
            grad = differentiate(loss,task.all_parameters)
            candidate,moments = AdamW_propose(task,opt,grad,settings.lr(opt.step))
            require all finite before committing task,opt,candidate,moments
            commit(task,opt,candidate,moments)
        err = 0; count = 0
        with gradients_disabled:
            for ids,zt,t,ctx,eps in batch_fixed_records_together(fixtures):
                predicted = predict_noise(zt,t,ctx,host,task); require shape(predicted)==shape(eps)
                err += sum_all_elements((predicted-eps)^2); count += num_elements(eps)
        require count > 0; err = err/count
        if best is none or err < best.err: best = deep_copy(task,err)
    return best.task

generate(captions,seeds,host,task):
    freeze_all(host); host.eval(); require one seed per ordered caption
    text0 = host.encode_text(empty_captions_like(captions)); text1 = host.encode_text(captions)
    z = seeded_normal_per_row(seeds, host.latent_shape_for_512px) * host.sampler.initial_noise_scale
    guided(z,t):
        e0 = predict_noise(z,t,text0,host,task)
        e1 = predict_noise(z,t,text1,host,task)
        return e0 + 3.0*(e1-e0)
    with gradients_disabled:
        final = host.plms_sample(z, steps=50, noise_callback=guided)
        return host.image_postprocess(host.vae.decode(final/host.latent_scale))
~~~

The fixture and the 3.76M-parameter COCO bypass in Table 6 cannot describe the same trainable configuration under this implementation. The four dense transition kernels alone require $9(1280^2+1280^2+1280\times640+640\times320)=38{,}707{,}200$ weights and 3,520 biases. The ten default grouped adapters add 2,720,800 trainable weights and biases, yielding 41,431,520 side parameters in this fixture. The historical transition design or trainability mask and exact adapter dimensions are unavailable. Count named trainable tensors in any candidate before treating it as a reproduction. The denoising objective and classifier-free guidance follow the v1.5 model. The new parts are the extraction sites, side recurrence, alignment and replacement. The paper reports its sampling settings. Its caption-drop probability, validation selection rule and exact random draws are unspecified. The fixed-denoising-error checkpoint rule above is a proposed development protocol. Select it on a separate validation split, then assess image quality with fixed prompts/seeds and real-image reference statistics. A lower validation noise error need not improve a perceptual score. The diffusion fixture initializes transition convolutions to zero and requests a zero final up projection. With the specified zero transition into the last block, the last vertical input is zero. Zero final up projections make the two final grouped adapters identities, so the side sum equals the last frozen tap. This predicts the ordinary noise output before training when the target field and downstream weights match. Check end-to-end equality on the same latent, time and text. A zero transition blocks upstream task gradients on the first step while its own weights can learn, so check earlier gradients again after it moves. A complete checkpoint needs the side weights, tap order, channel layout, transition sizes, active task and frozen model revision. [v1.5 model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) · [Original sampler](https://github.com/CompVis/stable-diffusion)

## Convert a frozen classifier while preserving its first predictions

Suppose a deployed classifier has a strong readout and a fixed memory budget. Directly turning on an ungated release bypass changes the hidden state even when every trainable increment is zero. A small modification gives an explicit reference point. At the original pre-normalization target, learn one coefficient $a_c$ per channel and return $x_N+a\odot(s-x_N)$. This adds $d$ scalars. Set $a=0$ to start from exactly the deployed classifier, then allow $a$ to admit the side state. It changes the release architecture and needs its own validation.

Inputs are a frozen deployed model with an existing task head and ordered labels, same-task training and validation sets, selected equal-width transformer layers and a rank. The branch uses the release sum above. Optimizer state starts fresh. Save the full task state and deployment metadata. This sketch uses the same preprocessing, final normalization and class row as the deployed model. For a new label space, establish a new baseline head first and copy that head.

~~~text
convert_and_fit(base, train, valid, layers, rank, settings):
    task = new_bypass_task(selected_layers=layers, merge=release_sum,
                           horizontal_and_vertical_rank=rank, classes=copy(base.classes))
    initialize_each_adapter_with_nonzero_down_and_zero_up(task)
    task.bridge = trainable_zeros(base.hidden_width); task.anchor_enabled = True
    task.classifier = deep_copy(base.classifier)
    task.trainable_parameters = all sides, bridge, classifier weights and biases
    require held_out_fixture_batches(valid) covers a fixed nonempty raw-image set
    for images in held_out_fixture_batches(valid):
        x = fixed_eval_view(images)
        require close(classify_from_taps(taps(x,base,layers),base,task),base.original_eval_logits(x))
    trained = fit_classifier(base,task,bypass,train,valid,settings)
    save(base.revision,base.preprocessing,layers,rank,trained.merge,trained.anchor_enabled,
         trained.bridge,trained.sides,trained.classifier,trained.classes)
    restored = reload_task_with_same_base_and_layout()
    require restored.classes == trained.classes == base.classes
    for images in held_out_fixture_batches(valid):
        x1 = fixed_eval_view(images); x2 = restored.saved_eval_view(images)
        require close(x1,x2)
        require close(classify_from_taps(taps(x2,base,layers),base,restored),
                      classify_from_taps(taps(x1,base,layers),base,trained))
    return restored                                         # classify_many or one classify_from_taps call
~~~

For $x_N=8,s=14$, the anchored state starts at 8. If the upstream derivative is 1, the first derivative for the bridge is 6 and the derivative for the side state is 0. At $a=0.25$ they become 6 and 0.25 and the forward returns 9.5. The first task gradient reaches the classifier and bridge where their inputs and sensitivities are nonzero. Side parameters can receive task gradients as the bridge opens. Decoupled weight decay can move parameters with zero-valued gradient tensors. Monitor task gradients separately from actual parameter deltas. Keep a fixed-head control if readout relearning could explain the benefit. If the bridge remains close to zero and the held-out score matches a head-only run, remove the side branch. If the raw bypass improves and the anchored one stalls, inspect the magnitude of $s-x_N$ and the output-normalization derivative before changing its initialization.

## What the comparisons establish

| Question and measurement | Published evidence | Engineering consequence |
| --- | --- | --- |
| Does rewiring reproduce the original tuners? | Table 1 compares original and unbound prefix, prompt and adapter training on CIFAR-100 with ImageNet-21K ViT-B/16 and CLIP ViT-L/14. Reported accuracies differ by at most 0.03 points. | Compare token-level outputs and Jacobian-vector products with shared weights and masks. Independent training and nearly equal accuracy do not test mathematical equality. |
| How much do more sites buy? | CIFAR-100, Tables 2–3. Best single 92.68% with 0.17M trainable parameters, dual 93.25% with 0.48M and triple 93.28% with 0.67M. The best single uses a prompt tuner at the feed-forward operation. The dual uses adapters at multi-head attention and feed-forward sites. Full tuning reaches 89.12% with 85.9M and 9.02 GB. | Start with one site and measure the next under the same search budget. The triple's 0.03-point increment has no reported uncertainty sufficient to choose it by default. |
| Are both bypass inputs useful? | Table 3. Feature combination without horizontal or vertical tuners gives 86.34% (3.48 GB), horizontal alone 88.08% (3.66 GB), vertical alone 87.26% (3.64 GB), both 89.33% (0.46M, 4.72 GB). Linear readout gives 85.95%, LST 88.72% (0.93M, 5.26 GB), dual injected 93.25% (6.85 GB). | Both branches helped in this configuration. Varying both capacity and placement prevents attributing the whole gain to distinct feature semantics. |
| How does the result transfer? | VTAB-1K, 19 tasks, Table 4. Equal weighting of three group means gives full/injected/bypass 68.96/76.32/72.32%. Equal weighting of individual tasks gives 65.57/74.10/69.51%. Reported memory is 9.40/8.95/4.73 GB. Five fine-grained recognition tasks in Table 12 average 88.54/90.95/87.83%. | Report both VTAB averages and each task. For fine-grained recognition the printed bypass and LST means, 87.83 and 84.85, differ by 2.98 points; prose says 2.89. |
| Do fewer features suffice? | CIFAR-100, Tables 13–15. Width/token count 10 is the default among 5/10/20/50/100. Bypass rises only from 89.33 at 10 to 89.52 at 100 while memory rises from 4.72 to 5.68 GB. Dropping taps 3, 6 and 9 gives 89.30%, 0.36M and 4.36 GB. | Sparse taps deserve a matched run before adding width. A “3.58M” memory cell in Table 14 conflicts with the remaining G-scale entries. Use measured bytes for a new device. |
| Do memory gains predict accuracy? | Table 16. Full/bypass on ConvNeXt are 90.15/90.51% and on ResNet-101 are 77.40/72.27%; injected tuning on the latter reaches 86.80%. Table 17 injected/bypass obtain 94.56/92.94 on SST-2 and 87.45/82.01 on MNLI, using 19.3/4.3 GB. | A frozen representation can omit information adaptable early layers would recover. Repeat the comparisons on the proposed backbone. |
| Does the diffusion side branch improve generation? | COCO2017, Table 6. Fréchet Inception Distance (FID, lower is better) is 15.48 for frozen v1.5, 14.85 for full, 13.96 for injected and 14.89 for bypass. Trainable parameters, memory and hours/epoch are 862M/72.77 GB/1.98 for full, 2.54M/54.49 GB/1.38 for injected, 3.76M/21.35 GB/0.82 for bypass. | A large reduction in reported peak memory accompanies a 0.04 worse FID than full. Without replication uncertainty that gap does not establish equivalence. Figures 6–7 and 10–14 present selected qualitative examples. |

The few-shot study evaluates one, two, four, eight and sixteen examples per class on five fine-grained tasks, averaged over three seeds. In the domain-generalization test, training uses sixteen examples per ImageNet-1K class; the mean of four held-out variants (ImageNet-V2, Sketch, A and R) is 34.50% for injected and 32.43% for bypass. Those variant scores are separate from source-domain model selection. Figure 4 reports multi-task inference-time reductions of 80.9% and 83.6% against full tuning for the two workloads. The classification timing runs all 19 tasks on every image in the combined validation set. For the generative timing, the authors describe one image, ten fixed-length prompts and total generation time for those prompts. Backbone activations can be reused only when all inputs to the tapped operations agree, including latent, timestep and text conditioning in a conditional U-Net. Batching different prompts is possible, but their condition-dependent hidden states differ. The figure does not document enough scheduling and pairing detail to infer those speedups for unrelated requests. [Figures 4–5 and Tables 3–6, 12–17](https://arxiv.org/pdf/2310.19859v1)

## Reproduction choices and decision tests

For image recognition, Appendix C gives AdamW, batch size 32, weight decay 0.05, a learning-rate search over 0.05, 0.01, 0.005 and 0.001, cosine decay with ten warmup epochs, and 50 or 100 training epochs. Random resized crops and horizontal flips are used with one A100. Rank/token count 10 is the CIFAR default; the public component's default adapter width is 32. For latent diffusion, Table 11 gives batch size eight, constant learning rate $10^{-4}$, ten epochs, center cropping, random horizontal flips, $512\times512$ images and eight A100s. The table does not identify whether its batch size is per device. Table 8 lists 118,287 training images and 591,753 captions, and 5,000 validation images with 25,014 captions. Table 6 generates 10,000 images from sampled validation captions with 50 PLMS steps and classifier-free guidance 3.0, then compares against the full COCO2017 validation image distribution. Reported GPU memory measurements lack a common specification of allocator statistic, precision, accumulation and checkpointing. The public tests establish interfaces and save/load behavior. They supply neither every historical sweep nor the identity of the winning run for each reported row. [Appendix C and Table 6](https://arxiv.org/pdf/2310.19859v1)

Before a costly training comparison, run the ordinary and the exact split attention with identical weights on one small batch with a masked group, one carried prompt and varied prefix masses. Compare all retained rows, task-parameter gradients and original row order. Verify that disabling the bypass exactly restores the deployed head. With an active bypass, instrument frozen intermediate features and buffers during one adaptation update. Every tap should match the unadapted host on the same deterministic input, and all trainable sites should have the expected derivative at initialization or after their zero-initialized predecessor opens. Injected branches should instead alter reachable downstream features. Save a full task bundle and replay raw inputs after reload. The SWIFT state-dictionary callback selects adapter-named entries. Save a separately trained classifier and ordered class labels alongside it.

Test the *cause* of a gain with common frozen weights, split IDs, preprocessing, batch size, optimization steps, validation rule, search effort and seeds. Compare head only, untrained feature combination, horizontal only, vertical only, both, an anchored bypass, and a matched-width injected adapter. If the memory ceiling is binding, add an injected model with activation checkpointing and include its recomputation time. Compare capacity-matched and memory-matched settings separately. Measure held-out accuracy or FID alongside peak allocated bytes, wall time, backbone calls and the number of task outputs on the *same* examples. A later branch, Res-Attn, introduces low-rank query, key and value projections for input-dependent token-to-token interactions. It is a targeted alternative when per-token side adapters cannot combine evidence across positions and frozen taps lack that interaction. Measure its quadratic token-pair cost and compare an equal-budget adapter before adopting it. A task that still needs early feature changes favors an injected path; independent heads on a shared input favor a bypass when its held-out performance meets the task requirement. [Res-Attn, §2](https://arxiv.org/html/2312.16916v1)

Per-paper authoring record
