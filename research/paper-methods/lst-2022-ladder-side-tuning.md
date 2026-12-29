# Ladder Side-Tuning for language and vision-language transfer

Yi-Lin Sung, Jaemin Cho and Mohit Bansal, NeurIPS 2022. The supplied paper is byte-identical to the conference main paper. The conference published two additional pages with architecture ablations and hyperparameters. [Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/54801e196796134a2b0ae5e8adef502f-Paper-Conference.pdf) · [Supplement](https://proceedings.neurips.cc/paper_files/paper/2022/file/54801e196796134a2b0ae5e8adef502f-Supplemental-Conference.pdf)

## What changes and when to use it

Ladder Side-Tuning (LST) is useful when a pretrained backbone fits for a forward pass and the backward pass through its layers makes adaptation too expensive. Run the whole backbone on its ordinary inputs. Train a narrower transformer alongside it. At selected depths a linear projection maps the current frozen feature down to side width. A learned scalar mixes that projected feature with the preceding side state. The next **side** block consumes the mixture. The side decoder, projected back up to backbone width, supplies the shared language-model head. The side network continues to depend on the backbone at deployment.

This changes a specific trade-off. On the base Text-to-Text Transfer Transformer (T5-base), LST's average General Language Understanding Evaluation (GLUE) score was 84.1 with 5.5 GB peak training memory. Full tuning obtained 85.2 at 17.6 GB and adapters obtained 85.3 at 13.0 GB. At 12.2 GB, using LST with the larger T5-large raised the score to 87.1. The first comparison isolates the resource choice more closely. The latter also changes the pretrained model. [Table 1 and §5](https://proceedings.neurips.cc/paper_files/paper/2022/file/54801e196796134a2b0ae5e8adef502f-Paper-Conference.pdf)

Zhang et al.'s earlier Side-Tuning trains a separate model and blends its final representation with that of a frozen network. LST adds successive intermediate inputs, narrows a transformer rather than requiring another full-sized model, initializes it from selected pretrained weights, and can omit side blocks. Neither method requires backward propagation through an unchanged feature extractor. Li et al.'s structured pruning supplies the idea of removing a producer's output channels together with the next consumer's input channels. Here the selected tensors initialize another network while the original teacher remains intact. Gradient checkpointing instead recomputes selected forward operations during backward. It is a relevant control when changing the reference model's representation is important. [Side-Tuning](https://arxiv.org/pdf/1912.13503) · [Structured pruning](https://arxiv.org/abs/1608.08710) · [Checkpointing](https://arxiv.org/abs/1604.06174)

## Follow the ladder through both transformers

Write $D$ for the backbone width, $r$ for a reduction factor and $d=D/r$ for side width. T5-base with $D=768$ and $r=8$ gives $d=96$. In the release, the model width, feed-forward inner width and key/value width per head shrink by integer division; the number of heads is retained. Check divisibility before constructing a new model. Each stack has a learned initial embedding projection, a separate projection per retained block and a narrow final normalization. The decoder also has an up projection. Word embeddings and the original full-width vocabulary head remain frozen. For tied T5 embeddings the release scales the up-projected decoder representation by $D^{-1/2}$ before the vocabulary projection. Applying the narrow-width scale changes the logits.

For layer $i$, let $z_i$ be its **output** in the backbone, $P_i$ its new projection, and $s$ the previous side state. The paper mixes $m=\mu_i P_i(z_i)+(1-\mu_i)s$, where $\mu_i=\operatorname{sigmoid}(\alpha_i/T)$, $\alpha_i=0$ and $T=0.1$. The released code instead puts $g=\operatorname{sigmoid}(a_i/T)$ on $s$ and $1-g$ on the projected backbone. Both start at one half. To translate a trained paper-convention gate use $a_i=-\alpha_i$. Likewise negate its first optimizer moment when converting an Adam checkpoint and retain its second moment. A gate of the same numeric sign after transfer generally produces different outputs. The default release applies the gate before the side block and disables the optional final backbone merge. [§3.2 and Fig. 3](https://proceedings.neurips.cc/paper_files/paper/2022/file/54801e196796134a2b0ae5e8adef502f-Paper-Conference.pdf) · [Released side stack](https://github.com/ylsung/Ladder-Side-Tuning/blob/1798e82e52f2f071084e6a10126c3da359176238/seq2seq/third_party/models/t5/modeling_side_t5.py)

Inputs are batched token IDs and masks, original encoder/decoder blocks with their relative-position rules, and sorted distinct zero-based source depths within each stack. A side block preserves token count, causal masks and ordinary transformer residuals at the reduced width. A backbone decoder cross-attends to the full encoder memory, and a side decoder cross-attends to the side encoder memory. The code uses released gate orientation. A standard block takes separate self-attention and cross-attention masks and maintains its own stack's positional biases. The example recomputes whole prefixes during generation. Dropout is disabled at evaluation. During training, backbone and side input dropout may use separate draws, as in the release.

~~~text
stack(kind, wide_input, narrow_input_source, wide_valid, side_valid,
      wide_memory, wide_mem_valid, side_memory, side_mem_valid, F, S, mode):
    # narrow_input_source is still D-wide before the learned input projection.
    with gradients_disabled:
        h = input_dropout(wide_input,mode)
    s = S.input_projection(input_dropout(narrow_input_source,mode))
    wide_bias,side_bias = new_stack_local_bias_state(),new_stack_local_bias_state()
    sm = mask(side_valid,causal=(kind==decoder))
    if kind==encoder and token_count(s)>token_count(h):
        L,N = token_count(h),token_count(s)                 # L includes padded text rows
        R = zeros([1,S.num_heads,N,N],dtype=s.dtype)
        R[:,:,:L,:L] = S.first_kept_relative_bias(text_queries=L,text_keys=L)
        side_bias = reuse_across_side_blocks(R + additive_key_padding_mask(side_valid))
        sm = none                                          # visibility already encoded in this bias
    for i in range(F.depth):
        with gradients_disabled:
            h = F.block[i](h, self_mask=mask(wide_valid,causal=(kind==decoder)),
                           memory=wide_memory, memory_mask=wide_mem_valid,
                           position_state=wide_bias)
        if i not in S.kept_source_indices: continue         # keep running the entire backbone
        z = S.tap_projection[i](detach(h))                  # projection weight still receives a gradient
        L = token_count(z); require z and s share batch, width and aligned text positions
        g = sigmoid(S.gate_logit[i]/S.temperature)
        if kind==encoder and token_count(s)>L and S.visual_retention_enabled:
            mixed = mix_with_visual_retention(s,z,g,L,S.b[i])  # proposed optional conversion below
        else:
            z = append_zero_rows(z,count=token_count(s)-L); require shape(z)==shape(s)
            mixed = g*s + (1-g)*z
        s = S.block[i](mixed, self_mask=sm,
                       memory=side_memory, memory_mask=side_mem_valid,
                       position_state=side_bias)
    with gradients_disabled: h = output_dropout(F.final_norm(h),mode)
    return detach(h), output_dropout(S.final_norm(s),mode)

encode(batch,F,S,mode):
    with gradients_disabled: text = F.shared_embedding(batch.text_ids)
    joint = text; joint_valid = batch.text_valid
    if batch.has_images:
        with gradients_disabled: patches = F.frozen_visual_features(batch.images_or_cached_features)
        # The example uses task-specific projections of features and geometry.
        geo = concat_last(batch.boxes,box_area(batch.boxes))
        vis = S.visual_feature_projection(detach(patches)) + S.geometry_projection(geo)
        vis += S.image_order_embedding(batch.image_ids) + S.object_order_embedding(batch.region_ids)
        joint = concat_tokens(text,vis)
        joint_valid = concat_tokens(batch.text_valid,batch.region_valid)
    h,s = stack(encoder,text,joint,batch.text_valid,joint_valid,
                none,none,none,none,F.encoder,S.encoder,mode)
    return h,batch.text_valid,s,joint_valid

logits(enc,prefix,prefix_valid,F,S,mode):
    H,hm,U,um = enc
    with gradients_disabled: emb = F.shared_embedding(prefix)
    wide,side = stack(decoder,emb,emb,prefix_valid,prefix_valid,
                      H,hm,U,um,F.decoder,S.decoder,mode)
    u = S.final_upsample(side)
    if F.tied_embeddings: u = u / sqrt(F.model_width)
    return F.frozen_vocab_head(u)                           # differentiate with respect to u during training
~~~

Base checkpoints set visual_retention_enabled to false. Each stack invocation owns its positional-bias state. The visual input uses a portable geometry and order embedding with the release's row layout. Its VisualEmbedding can also apply feature/position normalization and reuse token embeddings for object order. Reuse the original visual front end and region IDs when importing that version. The released multimodal encoder adds learned relative-position bias only between text rows. It puts zero positional bias on every edge involving an image row, then applies the joint key-padding mask before attention. With one valid text and one valid image key, equal content scores and text–text position bias $\log 3$, a text query assigns weights 0.75 and 0.25. Giving the image key that same positive bias would yield two equal weights. Padded text occupies the same positions on both paths. In the joint sequence, visual rows follow the full padded text segment. Mask source padding in the side encoder and both decoder cross-attentions. On a two-image reasoning task, preserve image membership, per-image order and geometry. A text-only input needs none of these fields. The historical experiments use four image-and-text tasks. The paper reports no video transfer. [§4](https://proceedings.neurips.cc/paper_files/paper/2022/file/54801e196796134a2b0ae5e8adef502f-Paper-Conference.pdf) · [Visual embedding and masks](https://github.com/ylsung/Ladder-Side-Tuning/blob/1798e82e52f2f071084e6a10126c3da359176238/VL-T5/src/modeling_t5.py)

For $s=2$, $P_i(z_i)=8$ and $a_i=T\log 3$, the release gate is 0.75 and the side block receives 3.5. Giving that 0.75 to the backbone instead yields 6.5. At $a_i=0$ the mixed value is 5 and $\partial m/\partial a_i=(s-P_i(z_i))g(1-g)/T=-15$. The scalar example describes a local coordinate before the side block. On a visual row with side value 6 and no backbone counterpart, the released zero padding gives 3 at the initial half gate. Leaving that row unscaled gives 6. Both can be described informally as “text-only shortcuts,” yet the next side attention receives different values. No side feature is ever an input to a backbone block.

Figure 2 shows why an injected adapter still needs derivatives through the frozen operations above it. Figure 3 separates shared embeddings, two encoders, two decoders and the side readout. Figure 4b omits side blocks and their ladders at chosen source depths. This is fixed architecture selection. It does not randomly skip a pretrained host layer on every training step. For the high-capacity T5-3B example the side encoder and decoder each retain only original depth 23. Their initial projections still consume token embeddings, and their remaining blocks receive the last backbone taps.

## Initialize the narrow weights from the pretrained model

The paper selects output rows by $s_j=\sum_k |I_{jk}|$. For magnitude use $I=W$. For the empirical Fisher estimate use the average of **squared individual gradients**, $I_{jk}=N^{-1}\sum_n(\partial\log p(y_n\mid x_n)/\partial W_{jk})^2$. Squaring a minibatch mean gradient permits examples to cancel. The public language training script uses a separate unmodified teacher, shuffled labeled training examples in batches of one, the model's mean loss over unmasked target tokens, and up to 1,024 examples by default. It sums the squares without division. Multiplication by one common positive factor leaves single-matrix rankings unchanged. The sequence-summed log likelihood in the mathematical definition and the implementation's token-mean loss can weight examples of different lengths differently. This calibration requires a backbone backward pass and temporary importance storage even though downstream LST training avoids that pass. Magnitude initialization avoids calibration examples and those gradients. [§3.3](https://proceedings.neurips.cc/paper_files/paper/2022/file/54801e196796134a2b0ae5e8adef502f-Paper-Conference.pdf)

Inputs are the original T5 embedding and ordinary non-gated feed-forward blocks with weights in output-by-input order. Local indices always refer to the current producer or consumer's original dimension, and returned coordinates remain in original order. The source script's Fisher-v2 loop visits encoder self-attention and feed-forward groups, then decoder self-attention, encoder-decoder attention and feed-forward groups. A query/key/value group has equal source matrix shapes. This is an initialization heuristic. Its sequential index propagation does not enforce a single original residual basis across the graph. Correctly shaped new residuals still run at side width.

~~~text
importance(F,train_calibration,mode,N):
    if mode == magnitude: return copy_of_original_weights(F)
    require mode == fisher and N>0
    T = independent_teacher_copy(F); T.enable_weight_gradients(); I = zero_tensor_for_every_scored_weight(T); count=0
    for row in shuffled_training_only_examples(train_calibration,seed):
        if count == N: break
        require at least one valid target token
        T.clear_gradients()
        loss = mean_valid_target_token_cross_entropy(T.teacher_forced_logits(row),row.targets)
        grad = differentiate(loss,T.scored_weights)
        require all finite(loss,grad)
        for key in I: I[key] += square_elementwise(grad[key])
        count += 1
    require count>0
    release_teacher_and_gradients(T); return I

keep(scores,k):
    require all finite(scores) and 1 <= k <= len(scores)
    ranked = sort(range(len(scores)), key=(descending scores[j], ascending j))
    return sorted(ranked[:k])

transplant(F,new_side,I,r):
    # This reproduces the v2 traversal for the release's standard T5 weight groups.
    residual = keep(sum_over_vocab(abs(I.shared_embedding)), F.D/r)
    current = residual
    for stack_id in [encoder,decoder]:
        for i in range(F[stack_id].depth):
            ops = [self_attention, feed_forward] if stack_id==encoder else
                  [self_attention, cross_attention, feed_forward]
            for op in ops:
                if i in new_side[stack_id].kept:
                    copy_value(new_side.norm(stack_id,i,op),F.norm(stack_id,i,op)[current])
                groups = [[Q,K,V],[O]] if op in [self_attention,cross_attention] else [[Wi],[Wo]]
                for names in groups:
                    weights = F.matrix_group(stack_id,i,op,names)
                    ranks = I.matrix_group(stack_id,i,op,names)
                    joint = elementwise_product([a[:,current] for a in ranks])
                    selected = keep(sum_over_columns(abs(joint)),nrows(joint)/r)
                    if i in new_side[stack_id].kept:
                        for name,W in zip(names,weights):
                            copy_value(new_side.matrix(stack_id,i,op,name),W[selected,:][:,current])
                    current = selected
        copy_value(new_side[stack_id].final_norm,F[stack_id].final_norm[current])
        first = first_kept_source_depth(new_side[stack_id])
        copy_value(new_side[stack_id].block[first].relative_bias,
                   F[stack_id].block[0].relative_bias)      # full bucket-by-head tensor, head count unchanged
    # Embeddings and LM head still reference frozen original objects. No pruned LM head is installed.
    initialize_new_input_tap_and_output_projections(new_side); set_all_active_gate_logits(new_side,0)
    return new_side
~~~

For a feed-forward pair with two retained input coordinates, suppose the reduced incoming scores for three output rows are 1, 9 and 4. Keeping two rows yields original IDs 1 and 2. If the next weight row is $(10,20,30)$ it must receive columns $(20,30)$ in that order. A local reindex to $(0,1)$ before slicing reads $(10,20)$. For query, key and value, the v2 implementation multiplies their three aligned importance tensors elementwise and then sums absolute values per row; the three projections share the winning row IDs. Picking three independent top sets loses alignment. Unlike some other released pruning variants, v2 ranks across the full attention dimension. It does not promise recovery of the same original head identities after repacking into the unchanged number of narrower heads. Floating-point underflow can tie products of small Fisher scores. Use a higher-precision accumulator and a deterministic tie rule for a portable reconstruction. The author's source sorts by score and constructs the surviving IDs by set difference. Our explicit ascending storage order and tie rule make the mapping reproducible; compare the exact ordering before importing a previously saved sliced model.

For two calibration examples, gradients of $+2$ and $-2$ give a mean squared score of 4 for one coordinate. Gradients of 1 and 1 give 1 for another. Squaring their average gradients instead gives 0 and 1, reversing which coordinate survives.

One-shot pruning here means no train/prune/rewind loop. Every original block, including one whose side counterpart is dropped, determines the next indices in the source traversal. Relative-position bias for the first active block comes from original block zero. The narrowed block and normalization values are copied into independent trainable storage. The fresh wide-to-narrow and narrow-to-wide bridges and new gates were never selected rows of a pretrained ladder. These choices do not preserve the pretrained logits at initialization. Comparing pre-head activations and logits on a fixed raw input checks projection scale and row layout. A forward value alone cannot detect a detached input. On a nondegenerate supervised fixture differentiate the task loss through the frozen vocabulary matrix to the up projection and a side activation; verify a nonzero finite derivative there and no weight gradient in the shared head.

### Distillation as an alternative starting point

Section 2.2 describes a narrow student that both reconstructs masked text spans and matches the teacher's token distributions, without large-scale C4 pretraining. Figure 8 compares this with pruning *before* downstream tuning. The authors do not give enough information to recover the historical distillation corpus, target temperature, loss mixture or update budget. Here is a concrete alternative when unlabeled source text is available. Its chosen loss mixture, temperature and transplant policy require their own assessment. [§2.2 and Fig. 8](https://proceedings.neurips.cc/paper_files/paper/2022/file/54801e196796134a2b0ae5e8adef502f-Paper-Conference.pdf) · [Distillation objective](https://arxiv.org/abs/1503.02531)

Inputs are a frozen text teacher, a randomly initialized narrow encoder-decoder with retained side blocks, full-width shared frozen token embeddings and vocabulary head, and a development corpus disjoint from evaluation. The standalone student uses only its initial projections, narrow encoder and decoder blocks/norms, and final up projection. It never receives teacher features in this phase. Standard T5 span corruption replaces disjoint text spans with distinct sentinel tokens and concatenates the sentinel-marked removed spans into the target sequence.

~~~text
distill_start(teacher,student,development_text,mask_rng,steps,temperature,weight):
    require temperature>0 and 0<=weight<=1 and steps>0
    opt = fresh_optimizer(student.blocks_norms_and_input_output_projections)
    repeat steps times:
        ids,valid,target,tm = t5_span_corruption(next_batch(development_text),mask_rng)
        prefix,pm = shift_right_with_start(target,tm,teacher.decoder_start_id)
        with gradients_disabled: t = teacher.eval_logits(ids,valid,prefix,pm)
        e = student.enc_input(teacher.frozen_embed(ids))
        for i in student.enc_kept: e = student.enc_block[i](e,mask=valid)
        e = student.enc_norm(e)
        d = student.dec_input(teacher.frozen_embed(prefix))
        for i in student.dec_kept: d = student.dec_block[i](d,causal_mask=causal(pm),memory=e,memory_mask=valid)
        v = student.dec_up(student.dec_norm(d))
        z = teacher.frozen_vocab_head(v/sqrt(teacher.model_width))   # tied T5
        p = softmax(t/temperature,axis=vocabulary)
        kl = sum_vocab(p*(log_softmax(t/temperature)-log_softmax(z/temperature)))
        loss = mean_over_valid_targets((1-weight)*cross_entropy_per_token(z,target)
                                       + weight*temperature^2*kl,tm)
        update_if_all_finite(student,opt,loss)               # accepted state includes optimizer moments
    S = build_ladder_with_same_width_and_retained_depths()
    copy student blocks, final norms and input/output projections into corresponding S parameters
    freshly initialize all added tap projections; set active gate logits=0; discard distillation optimizer
    return S                                                # downstream fit below, with live ladder inputs
~~~

The same trained student can be evaluated without ladders as a compression control. Installing fresh half-open ladders changes its first prediction even though the copied side weights are identical. At a masked position with equal teacher and student distributions the KL gradient is zero, but a wrong hard target prediction still supplies a gradient if the hard loss has positive weight. Comparing the two starts requires charging distillation training or Fisher calibration to the setup budget separately from downstream updates.

## Train, decode and score the predictions

T5 writes class labels, numbers and answers as text. Its teacher-forced decoder predicts target position $j$ from the start symbol and earlier target tokens. At deployment feed generated tokens back as inputs until an end token or a fixed maximum. The following whole-prefix decoder is a portable reference implementation. It avoids caching errors and can be slower than the release. With incremental decoding, keep separate backbone and side self-attention key/value caches and separate encoder cross-attention caches. On beam branching reorder both stacks' caches and encoder-row mappings by the same selected parent IDs. Clear all per-example state at a new request. Treat the decoder's start token as valid even when its numeric ID equals the padding token. For a target [A, end, padding], the inputs are [start, A, padding] and the supervised output positions are the first two.

Inputs are fixed task-specific split IDs, tokenized/region-masked batches with target tokens and explicit target-valid masks, an initialized side state, and a task registry with official postprocessing, decoding limits/widths by task and metrics. Training and evaluation run with the same tokenizer and class mapping. Each optimization batch belongs to one task. Beam width $K$ and maximum generation length are positive. The reference beam ranks by cumulative log probability with deterministic ties and uses no length penalty; record the actual generation settings to reproduce a historical row, especially for captions. A finished hypothesis keeps its score and emits no more tokens.

~~~text
shift_right_with_start(target,valid,start):
    # Targets include EOS; right padding is excluded and each row has at least one target.
    require valid is a nonempty left-aligned run in every row
    prefix = fill_like(target,pad_id); prefix[:,0] = start
    for row in range(batch_size(target)):
        n = count_true(valid[row]); prefix[row,1:n] = target[row,0:n-1]
    return prefix, copy(valid)

decode_one(enc,F,S,K,limit):
    beams = [([F.start],0.0,false)]
    for step in range(limit):
        candidates = []
        for tok,score,done in beams:
            if done: candidates.append((tok,score,true)); continue
            lp = log_softmax(logits(enc,tok[None,:],all_true([1,len(tok)]),F,S,eval)[0,-1,:])
            for v in allowed_output_vocabulary_in_id_order:
                candidates.append((tok+[v],score+lp[v],v==F.eos))
        require candidates nonempty and at least one finite score
        beams = first_K(sort_by_score_desc_then_lexicographic_tokens(candidates),K)
        if every beam done: break
    return detokenize(best(beams).tokens,remove_start_and_end=True)

evaluate(F,S,split,K,limit):
    predictions = {}
    with gradients_disabled:
        for batch in eval_batches(split):
            enc = encode(batch,F,S,eval)
            for i,id in enumerate(batch.ids):
                require (batch.task,id) not already present
                one = select_row_preserving_batch_axis(enc,i)
                if batch.task==nlvr:
                    v = logits(one,[[F.start]],[[true]],F,S,eval)[0,0,:]
                    answer = int(v[F.true_token_id] > v[F.false_token_id])
                else:
                    beams = 1 if batch.task in [vqa,gqa] else K[batch.task]
                    answer = decode_one(one,F,S,beams,limit[batch.task])
                predictions[batch.task,id] = answer
    require predicted keys equal requested split keys
    return per_task_metrics(join_by_task_and_id(predictions,split.references))

fit(F,S,train,development,settings):
    freeze_all(F); require nonempty disjoint splits and positive update budget
    train_set = S.active_parameters  # active side blocks, norms, projections, gates, optional visual parameters and gains
    opt = fresh_AdamW(train_set,settings); best = none
    for epoch in range(settings.epochs):
        for batch in settings.scheduler_of_single_task_batches(train,epoch):
            enc = encode(batch,F,S,train_mode)
            y,tm = batch.targets,batch.target_valid
            prefix,pm = shift_right_with_start(y,tm,F.start)
            scores = logits(enc,prefix,pm,F,S,train_mode)
            nll = gathered_negative_log_softmax_at_valid_target_positions(scores,y,tm)
            if batch.task in [vqa,gqa,nlvr]:
                per_row = sum_valid_per_row(nll) / max(1,count_valid_per_row(tm))
                if batch.task==vqa: per_row *= batch.sampled_answer_credit
                loss = mean_over_batch(per_row)
            else: require any(tm); loss = sum_valid(nll)/count_valid(tm)
            grads = differentiate(loss,train_set)
            candidate,moments = adamw_propose(train_set,opt,grads,settings.lr(opt.step))
            if any_nonfinite(loss,grads,candidate,moments): stop_trial_and_keep_last_validated_snapshot()
            commit(train_set,opt,candidate,moments)
        scores = evaluate(F,S,development,settings.K,settings.output_limit)
        value = settings.prespecified_metric(scores)
        record task scores by epoch
        if finite(value) and (best is none or value>best.value): best=deep_snapshot(S,value)
    if settings.use_last: return deep_copy(S)                # public visual multitask trainer
    require best exists; return best.S                      # proposed development-selected alternative
~~~

For binary GLUE tasks score the decoded verbalizer rather than the probability of an arbitrarily chosen first token. CoLA uses Matthews correlation. SST-2, MNLI, QNLI and RTE use accuracy. MRPC and QQP average accuracy and binary F1; STS-B averages Pearson and Spearman correlations of decoded numbers. The release maps invalid numerical strings to −1 and an undefined correlation to zero. It treats an invalid binary string as wrong for the F1 computation. Report all eight task metrics and their unweighted mean. Visual question answering (VQA) needs answer credit and the dataset's evaluator rather than class-label exact match. GQA and NLVR2 use their benchmark accuracy, and MSCOCO captions use the consensus-based image description evaluation metric (CIDEr) against the corresponding captions for that image. Their arithmetic mean in Table 3 mixes different metric scales. The release dispatches task-specific losses, including answer-credit weighting for generative VQA. The visual launcher sets five beams, used for captioning. Its multitask prediction wrapper explicitly overrides the count to one for VQA and GQA. NLVR2 compares the true and false token logits at the first decoder step, with ties assigned false. For example, if a different token scores 10 while true and false score 2 and 1, the released answer is true even if unrestricted generation would emit that other token. [Tables 1–3](https://proceedings.neurips.cc/paper_files/paper/2022/file/54801e196796134a2b0ae5e8adef502f-Paper-Conference.pdf) · [Author's evaluation code](https://github.com/ylsung/Ladder-Side-Tuning/blob/1798e82e52f2f071084e6a10126c3da359176238/seq2seq/metrics/metrics.py) · [Vision-language task dispatch](https://github.com/ylsung/Ladder-Side-Tuning/blob/1798e82e52f2f071084e6a10126c3da359176238/VL-T5/src/multitask_model.py)

For two non-padding targets in the first example and one in the second, with token losses $(1,3)$ and $(5)$, the token-weighted language loss is 3. The per-example visual-reasoning reduction gives 3.5. Multiplying by question-answer credits of 1 and 0.5 respectively gives a VQA loss of 2.25. Incorrectly pooling all target tokens can thus alter the optimizer even with identical logits. During fitting the original vocabulary matrix requires no parameter gradient but must pass its input derivative back to the up projection and side decoder. The side decoder's cross-attention also updates the side encoder. Training an encoder-only BART ladder has a different readout: take the last end-of-sequence position per example from the up-projected side encoder, apply the classification head, train with labeled cross-entropy and decode its class argmax. The release enables gradients for this classification head and the side parameters. The released head checks that each row has the same end-token count; new inputs need at least one. Table 2 omits regression and reports the best of three seeds, so its 82.1 for LST versus 76.9 for Y-Tuning cannot be combined with the eight-task T5 mean. [BART head](https://github.com/ylsung/Ladder-Side-Tuning/blob/1798e82e52f2f071084e6a10126c3da359176238/seq2seq/third_party/models/bart/modeling_bart_encoder.py)

## Transfer the method to images with a text-only backbone

Store the base revision, ordered retained source depths, width/head layout, gate orientation/temperature, all side parameters, tokenizer, visual front end, task mapping and generation settings. Preserve shared frozen aliases when loading. Verify a text batch and a multimodal batch through preprocessing and decoding after reload. To resume a training step, also save optimizer moments and step, scheduler state, epoch, data-order cursor and dropout/random-generator state for exactly that checkpoint.

The published multimodal adaptation freezes the image encoder and supplies visual features only to the side encoder. A full backbone that had to receive a *trainable* image embedding before its first layer would restore the backward dependency the method seeks to avoid. The design also means that rich visual-language interaction can occur only in the narrow side stack. For visual evidence that has no source token counterpart, one modification is to let the retained visual state pass unscaled across a ladder. This targets a precise cost of the released zero padding. The branch below can start from an already fitted multimodal LST checkpoint with exactly the same function.

Inputs are an existing multimodal LST checkpoint, its text/visual row boundary $L$ including text padding, an active layer's gate $g$, previous side state, and projected text tap. Add one trainable scalar $b_i$ only to each *encoder* ladder. The decoder continues to mix aligned generated-text rows. Copy every original block, bias, norm, bridge, tied embedding and trainable visual projection with its original mode and preprocessing.

~~~text
mix_with_visual_retention(s,z_text,g,L,b):
    require z_text has exactly L text rows and s has at least L rows
    text = g*s[:,:L,:] + (1-g)*z_text
    visual = (g+(1-g)*b) * s[:,L:,:]
    return concat_tokens(text,visual)

convert_visual(F,S_old,fixtures):
    S = independent_copy(S_old); for each kept encoder depth i: S.encoder.b[i]=trainable_scalar(0)
    S.encoder.visual_retention_enabled = true               # stack dispatches before the side transformer
    require raw fixtures contain an image batch and a text-only batch with valid masks
    for batch,prefix,pm in fixtures:
        expected=logits(encode(batch,F,S_old,eval),prefix,pm,F,S_old,eval)
        actual=logits(encode(batch,F,S,eval),prefix,pm,F,S,eval)
        require identical label/token IDs and close(actual,expected)
    # Exercise the newly installed path through the actual downstream consumer.
    for i in S.encoder.kept_source_indices:
        use a fixed nondegenerate visual fixture with a sensitive output logit
        probe():
            enc = encode(fixture.batch,F,S,eval)
            return logits(enc,fixture.prefix,fixture.pm,F,S,eval)[fixture.row,fixture.time,fixture.vocab_id]
        q = derivative_of(probe(),with_respect_to=S.encoder.b[i]); require finite(q) and abs(q)>tol
        S.encoder.b[i]=epsilon; plus=probe(); S.encoder.b[i]=-epsilon; minus=probe()
        S.encoder.b[i]=0; require close(q,(plus-minus)/(2*epsilon),finite_difference_tolerance)
    mark S.encoder.b trainable and include it in S.active_parameters; return S
~~~

At $b_i=0$ the original visual coefficient is $g$. At $b_i=1$ the previous visual state passes through without attenuation. For $s_{vis}=6$, $g=0.5$ and unit upstream sensitivity, the new scalar's derivative is 3 on the first step. Unlike an initially closed output branch, the old side network still receives its original derivatives at conversion. Text-only rows provide no gradient to $b_i$. The proposed coefficients are unconstrained; inspect their effective multipliers, prefer a fixed 0/1 control if learned values amplify activations, and compare at equal steps and search effort. Use the unchanged training recipe first, then choose a separate gain learning rate or warmup by held-out visual task score. If the change helps captions while reducing question accuracy, keep per-task metrics and test whether the larger visual signal suppresses language features. A task requiring motion has no valid transfer from one unordered still-image feature bag without time-aligned inputs and a temporal model. That extension needs a different data contract.

## What the experiments can decide

| Comparison | Evidence and remaining uncertainty |
| --- | --- |
| Memory versus trainable parameters | T5-base on RTE, maximum memory in Table 1: full 17.6 GB, adapters 13.0, low-rank adaptation (LoRA) 12.6, BitFit 10.7 and LST 5.5. Updated shares for adapters, LoRA and LST are 1.63%, 1.71% and 1.74%. LST saves 68.75% relative to full. The reported 2.7 times compares the *fraction saved* with the roughly 26% adapter saving. It is not a ratio of resident bytes. Base inference peaks are 0.86 GB for full and 0.88 GB for LST. |
| More pretrained capacity under a memory cap | The Table 1 T5-large row reports 1.23% updated, 12.2 GB training, 2.88 GB inference and 87.1 mean. T5-3B reports 0.08%, 22.4 GB, 11.01 GB and 88.1. BitFit and base LST both score 84.1. Three seeds are averaged with standard deviations, except dagger-marked unstable scores reported best-of-three. A larger backbone, fewer retained blocks and different memory coexist in the scale-up. |
| Intermediate information and initialization | Figure 8 fixes $r=8$ and retains all side layers. Distillation/pruning give 58.5/61.5 for a standalone compressed network, 72.3/72.3 with late side fusion and 83.5/83.8 with ladders. Figure 7 at $r=8$ gives random/magnitude/Fisher 83.4/83.9/83.8, and at $r=32$ gives 82.9/83.5/83.6. These conditions favor intermediate features more clearly than any particular pruning score. Extra tap parameters, access to pretrained features and optimization all change together. |
| Width, depth and architecture | Figure 5 varies LST reduction 32, 16, 8, 4, adapter width 6–48 and LoRA rank 4–32. Figure 6 removes 0, 6, 12 or 18 side layers across both stacks, whereas comparator freezing starts at the encoder and then advances through the decoder. The supplement's design ablation gives transformer plus gates 83.8 at 7.0 GB, bottleneck side blocks plus gates 83.1 at 6.5 GB and transformer plus cross-attention 83.0 at 10.4 GB. The authors observed learning-rate sensitivity for cross-attention. Exact parity in tuning budgets is unknown. |
| Joint vision and language | Table 3 reports full/adapters/LST averages 77.5/76.9/76.9 at 36.2/28.4/15.3 GB, with LST updating 7.46%. LST scores 66.5 VQA, 55.9 GQA, 71.6 NLVR2 and 113.5 CIDEr. Full gives 67.1/56.3/74.3/112.2. These task differences matter more for a deployment than the common average. |

The language experiments use 10 epochs on large tasks and 20 on RTE, MRPC, STS-B and CoLA. For ordinary larger tasks the authors reserve 1,000 training samples for validation and use the published development set as test. They split the development set of the four small tasks in half. For MNLI they validate on mismatched and test on matched. LST and LoRA search $3\times10^{-4},10^{-3},3\times10^{-3}$; other baselines use earlier published choices. The supplement reports batch 100 and LST peak rate 0.003. The released language configuration gives 500 warmup steps, a maximum source length of 128 and seeds 0, 1, 2 through the launcher. The T5-base Table 1 side layers kept in **each** stack are 1,2,3,5,6,7,9,10,11 counting from zero. T5-large keeps 1,3,…,23; T5-3B keeps 23 alone. All use $r=8$. These are distinct from the no-drop ablations.

For the Contrastive Language–Image Pretraining (CLIP) visual encoder paired with T5, the authors follow a multitask vision-language protocol, evaluate VQA on Karpathy test, GQA on test-dev, NLVR2 on test-P and captioning on Karpathy test. They use 20 epochs, batch 300, $r=4$ and all layers, with LST learning rate 0.003. The launcher's batch size of 300 is a reference value. The released per-process training loaders set VQA/GQA/NLVR2/captioning to 300/500/100/250. The multitask trainer tracks per-task validation bests, saves LAST and tests the final state on its implemented test paths. GQA test-dev also serves as the monitored validation split; its separate end-of-training GQA test call is commented out. The precise checkpoint underlying the printed GQA row is consequently unavailable. Use a distinct development split for the optional validation-selected policy in fit. The visual launcher specifies AdamW, weight decay 0.03, warmup proportion 0.1, gradient clipping at 5, RN101 features, 36 visual locations, $224\times224$ inputs and seeds 9595–9597. The main paper states $10^{-4}$ for full visual tuning but supplementary Table 3 states $3\times10^{-4}$. Retain both values when reconstructing that baseline. The paper reports roughly 12 hours for T5 experiments and 16 hours for CLIP-T5 on one 48 GB A6000, without complete per-configuration wall times. [§4 and Tables 1–3](https://proceedings.neurips.cc/paper_files/paper/2022/file/54801e196796134a2b0ae5e8adef502f-Paper-Conference.pdf) · [Supplementary settings](https://proceedings.neurips.cc/paper_files/paper/2022/file/54801e196796134a2b0ae5e8adef502f-Supplemental-Conference.pdf)

## Account for the work and test the explanation

For a dense width-$D$ projection into side width $d$, the weight gradient still needs its input of shape $B\times L\times D$ even when that input is detached. A training system may retain that tap, recompute it or move it to another memory tier. LST eliminates the chain of **backbone** backward operations and the internal activations required solely for that chain. It retains frozen weights, forward workspaces, needed ladder inputs, side activations and attention intermediates, gradients, optimizer slots and output logits. The paper's $(|a|+|\sigma'|)/r$ estimate abstracts from these costs. Narrow linear maps often scale as $D^2/r^2$, but adjacent projections scale as $D^2/r$ and attention score storage depends on sequence length and head count. Timing must include the whole update and validation, with batch shape, target length, precision, cache policy and hardware held fixed. The source reports maximum allocated GPU bytes divided by $1024^2$ and then by 1,000. That statistic differs from allocator reservation or total device occupancy.

At inference the frozen backbone still runs. A side block consumes its matching backbone **output**, so that pair has a same-input dependency. Once a tap is ready, the next wide block and the current side block may overlap if resources permit. The paper supplies inference-memory numbers and a possible scheduling argument, without measured latency establishing a speedup. Separate full-prefix from cached decoding, time teacher calibration only once per initialization, and include new tasks' projections/checkpoints. Shared text encoder results can be reused only for the same tokenizer, text, mask, mode and frozen weights; an autoregressive decoder's backbone taps also depend on the generated prefix.

Within a fixed memory budget compare full tuning and checkpointed adapters, late fusion, no-tap compression and LST on the *same backbone*. Match initial weights and side width for the tap ablation; add a no-information tap control with equally many parameters if extra capacity is a competing explanation. Compare magnitude, Fisher and distillation at equal downstream budgets while reporting their different setup costs. Measure complete peak memory and generated outputs on the longest representative inputs. If performance depends on retraining early language features, external taps cannot repair the backbone's internal computation. If low latency dominates, benchmark a standalone compressed model. Later Res-Tuning replaces the narrow transformer with alternative detached horizontal and vertical tuners for vision; its evidence changes the candidates for a visual task but does not settle the T5 choice. [Later Res-Tuning, §§3–4](https://arxiv.org/pdf/2310.19859v1)

Per-paper authoring record
