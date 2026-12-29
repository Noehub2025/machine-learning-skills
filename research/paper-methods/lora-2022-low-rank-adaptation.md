# LoRA: learning a low-rank update to a frozen projection

## The decision and the edition

Low-Rank Adaptation (LoRA) is a good candidate when several downstream tasks share one writable deployment platform and one pretrained model, but each task needs its own small adaptation file. Freeze the original projection, train two factors in a parallel branch and add its result. For one task at a time, the two branches can be combined into a single weight before serving. Learning fewer parameters reduces optimizer state and per-task storage. Training still runs the backbone and propagates activation gradients through it. With a different adapter for each example in a batch, a single shared merged weight cannot represent the whole batch. [Hu et al., supplied §§3–5](https://arxiv.org/pdf/2106.09685v1)

The supplied file is the **20-page June 17, 2021 preprint, version 1**, with seven named authors. It reports GPT-2 and GPT-3 studies and includes Appendices A–G. The 2022 publication and the 26-page revised preprint list eight authors and also discuss RoBERTa and DeBERTa. This report uses the publication year for filing, v1 figure/table numbering for the evidence below and the public GPT-2 code for the engineering example. [Original preprint](https://arxiv.org/pdf/2106.09685v1) · [Revised preprint](https://arxiv.org/pdf/2106.09685v2) · [Microsoft publication record](https://www.microsoft.com/en-us/research/publication/lora-low-rank-adaptation-of-large-language-models/)

Earlier intrinsic-dimension experiments tuned models in a low-dimensional parameter subspace. LoRA chooses a particular factorization for each updated matrix and learns both factors. A bottleneck adapter inserted into the hidden-state stream may introduce an extra nonlinear stage. Prefix tuning changes accessible attention context. LoRA changes an existing linear operator and can merge into it. Appendix D combines prefix tuning and LoRA in v1: the learned prefix or per-layer prefix activations must still be supplied at inference, even after the linear LoRA weights are merged. [Intrinsic dimension](https://arxiv.org/abs/2012.13255) · [Earlier adapter report](adapters-2019-parameter-efficient-transfer.md) · [§4 and Appendix D](https://arxiv.org/pdf/2106.09685v1)

## Evidence and attribution

Figure 1 has a frozen wide path and a trainable narrow path whose outputs **add**. Figure 2 places validation accuracy against trainable parameter count for alternative methods. V1 Table 1 reports 73.4 versus 73.0 WikiSQL logical-form accuracy and 91.3 versus 89.5 matched MultiNLI accuracy for the 4.7M-parameter GPT-3 LoRA row and full tuning. These are different tasks and metrics. Table 3 holds the trainable budget near 18M while changing projection types and rank. Table 4 changes rank on WikiSQL and natural language inference. Appendix G Table 14 finds different preferred ranks for GPT-2 validation loss and test BLEU. Thus a low rank that worked on a GPT-3 transfer task is evidence for trying a low rank under similar conditions, not an intrinsic dimension for every downstream task. [Tables 1–4 and 14](https://arxiv.org/pdf/2106.09685v1)

A plausible explanation is that a high-quality pretrained model needs only a few task-relevant changes. Restricted updates can also regularize small datasets. Changing the target set changes the reachable functions and optimizer dynamics. Compare full tuning with a tuned rate, fixed-rank adapters at equal total budget, a frozen-feature baseline, and the same rank across different training budgets. Inspect held-out task acquisition and retention under the same prompts. Later work found that an adapter can learn less new material and forget less on the settings it examined. Two methods with the same retention need not have acquired the same skill. [Later learning-and-forgetting study](lora-2024-learning-and-forgetting.md)

## Implement one dense or fused projection

Inputs: row-vector activations $X$, frozen logical weight $W_0\in\mathbb R^{o\times i}$ and optional bias. One slice $J$ contains output rows with a common meaning, such as all query coordinates before splitting into attention heads. Use factors $A_J\in\mathbb R^{r\times i}$ and $B_J\in\mathbb R^{|J|\times r}$. The basic case takes $J$ as all outputs. A fused query/key/value projection takes disjoint row lists. The author GPT-2 model stores a transposed matrix with three contiguous equal partitions in query, key, value order, enables query and value and leaves the key untouched. The dense release initializes $A$ by Kaiming uniform and $B$ at zero; v1 specifies a random Gaussian $A$. The release's embedding variant reverses the zero side. The convolutional and embedding wrappers are extensions outside the original attention experiments. [§3](https://arxiv.org/pdf/2106.09685v1) · [Author layers](https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/loralib/layers.py) · [GPT-2 wiring](https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/examples/NLG/src/model.py#L87-L105)

~~~text
attach(pretrained, ordered_target_rows, r, alpha, dropout, stored_transposed):
    require 0 <= dropout < 1 and r >= 0
    W = pretrained.weight.T if stored_transposed else pretrained.weight
    require all target row lists are nonempty, in bounds and internally/globally disjoint
    freeze(pretrained.weight, pretrained.bias)
    if r == 0 or len(ordered_target_rows)==0:
        return layer(W,pretrained.bias,empty,empty,0,[],stored_transposed,0)
    require r>0; s = alpha/r
    for J in ordered_target_rows:
        A[J] = trainable(kaiming_uniform(r,W.cols))
        B[J] = trainable(zeros(len(J),r))
    return layer(W,pretrained.bias,A,B,s,ordered_target_rows,stored_transposed,dropout)

project(X,L,training):
    Y = X @ L.W.T + bias_or_zero(L.b)
    if L.ordered_target_rows is empty: return Y
    U = inverted_dropout(X,L.dropout) if training else X  # one sample for fused branch
    for J in L.ordered_target_rows:
        Y[:,J] += L.s * ((U @ L.A[J].T) @ L.B[J].T)
    return Y

attention(X):
    triple = project(flatten_batch_and_time(X),fused_QKV,training)
    Q,K,V = slice_using_host_layout(restore_batch_and_time(triple))
    H = softmax_over_allowed_keys(split_heads(Q) @ transpose_last_two_axes(split_heads(K)) / sqrt(head_dim)
                                  + causal_and_padding_mask) @ split_heads(V)
    return original_attention_output_projection(join_heads(H))
~~~

For a scalar input of two, zero base and bias, three slices Q/K/V, scales one, factors producing query update three and value update five, the fused result is $(6,0,10)$. With one unmasked key, attention weight is one and the value ten reaches the output projection. Concatenating only the active slices and writing them at the front would incorrectly modify the key. The rank bound applies to each independent slice. With $r=1$ the stacked query and value updates can have joint rank two if their input directions differ. A single factor pair shared across both constrains them to one input direction.

For a full slice with upstream derivatives $G$ and dropout off, $\nabla_B L=sG^\top XA^\top$, $\nabla_A L=sB^\top G^\top X$ and $\nabla_X L=GW_0+sGBA$. At attachment the added path contributes exactly zero, $B$ can move, and $A$ receives zero task gradient. Weight decay can still affect a nonzero $A$. Freezing the backbone does not mean detaching $Y$. Two zero factors trap both task gradients at zero. Dropout-on training is not equivalent to a single deterministic merged weight. [Paper §3 and author dense layer](https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/loralib/layers.py#L90-L152)

### Add prefix information while keeping the linear adapter

V1 studies two combinations in Appendix D. In both cases virtual positions occur before and optionally after the context, before the first completion token. Within the same host, prefix-embedding tuning learns input vectors once. Prefix-layer tuning learns separate hidden vectors at the virtual positions across the stack. Adjacent real-token states retain what they have already read. In Table 9, at query and value rank eight, WikiSQL/MNLI-m scores are 73.8/91.7 for LoRA, 75.0/91.4 with prefix embeddings, and 72.9/90.2 with prefix-layer tuning. Parameter counts differ. Joint optimization or available context length can affect this comparison.

Inputs: context, optional teacher-forced completion, causal decoder with $L$ blocks, prefix and infix lengths, and fixed location maps. The following v1 reconstruction specifies a portable placement convention. The code below follows Appendix D literally for prefix-layer tuning: learn the input embeddings and overwrite the virtual outputs after every block, including the last. With $k$ virtual positions and hidden width $d$, that literal convention stores $(L+1)kd$ virtual scalars. Section 5.1 instead summarizes the count as $Lkd$. We could not verify the exact historic indexing from the released GPT-2 code. The final overwrite matters when the last infix slot supplies the logit predicting the first real completion token. Add host positions once. Exact historic GPT-3 initialization and hook conventions were not recovered.

~~~text
prefix_forward(context,completion,mode,training):
    slots = [PRE slots, context tokens, INFIX slots, completion tokens] in that order
    virtual = ordered_indices(slots with PRE or INFIX tag)
    H = frozen_token_embeddings_for_real_rows_and_zeros_for_virtual(slots)
    H[virtual] = learned_input_vectors
    H += host_position_embeddings(positions(slots))
    for b in range(L):
        H = block[b](H, causal_mask(slots), selected_projection=LoRA, training=training)
        if mode == "layer": H[virtual] = learned_block_output[b]
    return frozen_lm_head(H), original_completion_positions(slots)

training: logits, target_positions = prefix_forward(context,gold,chosen_mode,true)
for j in target_positions: accumulate loss of logits[j-1] against token_at(j)
normalize over supervised targets; backprop to A,B and the selected virtual vectors
inference: use prefix_forward(context,generated_so_far,chosen_mode,false) in decoder
save virtual vectors, type, lengths, position convention and ordering with the adapter
~~~

With one context token and one infix slot, the last infix state's logit predicts the first completion token. Its label belongs to the real completion. With two blocks, altering a first-block virtual output in embedding mode can affect the next block; layer mode overwrites that row after the first block and again after the second. In a one-block scalar example with identity head, replacing the last infix output $2$ by $-2$ sends the opposite logit to the first real target. Its gradient reaches the replacement vector. Initialize vectors from a saved set of token embeddings or a recorded small random initialization as an engineering choice. Additional virtual positions consume context and change attention and positions even when their vector entries are zero. Compare the initial shifted-prompt baseline, separate prefix-only and LoRA-only controls, and joint tuning with separate rate groups and equal tuning effort. Merging the LoRA branch does not store these prefix tensors in its matrix. [§5.1, Appendix D, Table 9](https://arxiv.org/pdf/2106.09685v1)

## Train, save and serve

Inputs: context and completion token IDs in the model's fixed vocabulary, with an explicit completion boundary; a nonempty context is assumed for this conditional generation example. Freeze the other model parameters and keep the head tied or frozen as in the selected checkpoint. The released helper allows optional trainable biases. Those are per-task state if enabled and must be restored with the factors. The author's dataset constructs the next-token target and a matching mask before the model sees the batch. Shifting those targets a second time trains on the wrong tokens. [Dataset](https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/examples/NLG/src/data_utils.py) · [Loss](https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/examples/NLG/src/model.py) · [Bias/save selector](https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/loralib/utils.py)

~~~text
freeze(base_model); attach ordered adapters; opt = AdamW(A_and_B_and_explicit_task_params)
for logical_batch in stream:
    rows = []
    for id, context, completion in logical_batch:
        seq = truncate_to_context_limit(context + completion)
        if len(seq)<=len(context): continue
        x,y = seq[:-1],seq[1:]
        valid = [j+1 >= len(context) for j in positions(y)]
        rows.append((id,x,y,valid))
    pad x,y with valid token IDs; right-pad valid with false; mask padded keys
    n = global_sum(count_true(valid))
    if n==0: continue
    clear_gradients()
    for micro in rows_split_into_microbatches:
        lp = log_softmax(model(micro.x,training=true), axis=vocabulary)
        target_nll = -gather_last_axis(lp, micro.y)
        smooth_nll = -mean(lp, axis=vocabulary)
        loss = sum(((1-eps)*target_nll + eps*smooth_nll)[micro.valid])/n
        backward(loss)
    sum_gradients_across_workers(); unscale_and_clip_if_configured()
    if finite_gradients_and_update: commit_optimizer_step(); advance_lr()
    else: discard_proposed_step_and_keep_previous_optimizer_and_clock()
save(base_revision_and_digest, tokenizer, ordered_semantic_rows, dtype, orientation,
     rank, alpha, dropout, A,B, task_biases_or_head, unmerged_format_version)
~~~

Given context tokens $[3,4]$ and completion $[5,6]$, supervise $5$ from input $4$ and $6$ from input $5$. The author model divides the masked loss by the local mask sum plus $0.0001$; the portable global mean above weights each real token equally across accumulation and workers. For exact continuation also save optimizer moments, scaler, learning-rate clock, data cursor, random state and phase. The portable acceptance check stages a candidate and validates all affected tensors and slots before committing. Keep a completed-step checkpoint to recover from a partial accelerator failure. Table 8 gives E2E settings including rank four for queries and values, $\alpha=32$, AdamW, learning rate $2\cdot10^{-4}$, five epochs, 500 warmup steps and a linear schedule. Its reported E2E length penalty is 0.9; the public example command uses 0.8. State which one is used before comparing generated text. [Appendix C, Table 8](https://arxiv.org/pdf/2106.09685v1) · [Public command](https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/examples/NLG/README.md)

~~~text
restore_and_export(base, artifact, mode):
    require digest(base) == artifact.base_digest and verified_tokenizer_and_layout
    M = independent_copy(base)   # no mutation of shared training weights
    for site in artifact.sites:
        L = M[site]; assert L.shape_and_semantic_row_map == artifact.expected[site]
        W = logical_output_by_input_weight(L)
        if mode == "split":
            M[site] = install_loaded_factors(L, saved_rows,A,B,scale,dropout_off)
        else:
            E = copy_in_wide_precision(W)
            for J in saved_rows: E[J,:] += scale*(B[J] @ A[J])
            packed = cast_and_orient_like_base(E,L)
            require all_finite(packed)
            replace_weight_of_this_use(M,site,packed)
    restore_saved_task_biases_or_head(M)
    return M
~~~

Maintain a per-use map for tied parameters. If only one of two uses of a shared weight is adapted, replacing the common storage changes the untargeted use. Split only the affected use in a serving copy (and account for the extra storage) or retain the separate branch. The author's plain linear wrapper merges on evaluation and subtracts on switching back to training when enabled. The public GPT-2 fused constructor actually sets merge off. Saving an already merged full-model weight and then loading the factors on top of it doubles the change. For mixed-task serving, group request IDs by adapter, run each group against its verified base and scatter results back to the original request IDs.

Inputs: one prompt per request, beam width $k$, maximum generated length, end-token set and optional no-repeat length. The following recomputes prefix logits for clarity. A cache-based port must gather each selected parent's key/value cache in exactly the same order as its token history. The release keeps a best completed sequence per original item.

~~~text
M = restore_and_export(base, artifact, desired_mode)
for id,prompt in requests:
    live = [(history=[],sumlog=0)]; best = none
    require k>=1 and nonempty(prompt) and len(prompt)<=capacity
    last_allowed_length = min(max_new,capacity-len(prompt))
    for length in 1..last_allowed_length:
        candidates = []
        for hist,old in live:
            logits = M(prompt+hist,training=false)[last_real_position]
            banned = set(EOS) if len(hist)<minimum_history_length else empty_set
            if no_repeat_n>0:
                for ngram in contiguous_ngrams(hist,no_repeat_n):
                    suffix = [] if no_repeat_n==1 else last(hist,no_repeat_n-1)
                    if ngram[:-1] == suffix: banned.add(ngram[-1])
            if all vocabulary IDs are banned: continue
            logits[banned] = -infinity
            lp = log_softmax(logits,axis=vocabulary)
            for each v not in banned: candidates.append((hist+[v], old+lp[v]))
        live = []
        for h,S in top_k(candidates,key=sumlog, tie=lexicographic_token_IDs):
            if last(h) in EOS or length == last_allowed_length:
                score = S / length^length_penalty
                if best is none or score > best.score: best = (h,score)
            else: live.append((h,S))
        if live is empty: break
    emit(id, decode_generated_only(remove_terminal_eos(best.history)) if best else empty_output)
~~~

An EOS selected at the first allowed step produces an empty continuation. The release's no-repeat check runs over generated history; it also exposes repetition settings. A blocked parent with no legal next token contributes zero candidates. The served model, decoder, vocabulary and task-specific reference grouping all matter for BLEU or ROUGE. Do not compare two rank settings using different beams or penalties. [Author beam search](https://github.com/microsoft/LoRA/blob/c4593f060e6a368d7bb5af5273b8e42810cdef90/examples/NLG/src/gpt2_beam.py)

A server can also switch among multiple adapters for one batch. Use the **original batch position** as the scatter key, since a caller's external ID can repeat.

~~~text
answers = array_of_length(len(requests))
groups = group(enumerate(requests), key=(verified_base_id,adapter_id,head_id,tokenizer_id,format))
for key,pairs in groups:
    M = restore_and_export(base_for(key),artifact_for(key),desired_mode)
    for position,req in pairs:
        text = beam_decode_as_above(M,req.prompt,req.decode_settings)
        answers[position] = (req.external_id,text)
return answers
~~~

Requests with repeated external ID seven for two different adapters therefore occupy two separate result positions; a dictionary keyed just by seven would lose one. This grouping uses independent model views or immutable merged copies. Compare the grouped result to per-request execution, including repeated IDs and adapter order A/B/A. A later alternative, Punica, implements batched GPU operators for heterogeneous adapter IDs on a shared base. Its throughput and batching assumptions need measurement against the actual request distribution. [Punica](https://arxiv.org/abs/2310.18547)

Measure switching, copy residency and latency together if serving traffic mixes tasks.

## Rebuild the paper's rank analysis

Figures 3–6 compare the leading **right** singular vectors of the down factors across ranks and seeds with a random baseline. Compute overlap in the common **input** space. In the row-oriented convention, Section 6's right vectors of $A$ equal Appendix F's left vectors when its generic formula is applied to $A^\top$. For matrices with orthonormal columns $U_i,V_j$ spanning the requested leading subspaces, $\phi=\lVert U_i^\top V_j\rVert_F^2/\min(i,j)$. A value of one means the smaller subspace lies in the larger. It does not mean all remaining directions match. Signs of singular vectors do not matter. Appendix G and Table 5 also ask how much of the frozen matrix lies along directions of the *effective update*.

~~~text
_,sigma1,V1t = thin_svd(A_from_run_1)
_,sigma2,V2t = thin_svd(A_from_run_2)
for i,j within supported nonzero ranks:
    common = V1t[:i,:] @ V2t[:j,:].T
    overlap[i,j] = sum(square(common)) / min(i,j)
emit(layer_id, target_name, ranks_and_seeds, overlap)

D = s*(B @ A)
U,v,Vt = thin_svd(D)
keep = indices(v > declared_numeric_tolerance)
if keep is empty: return undefined_amplification
projected = U[:,keep].T @ W @ Vt[keep,:].T
return normF(D)/normF(projected) if normF(projected)>0 else undefined_zero_denominator
~~~

For input subspaces along the first coordinate versus the second, overlap is zero; including both coordinates in the second basis gives one. For $W=\operatorname{diag}(2,1)$ and $D=\operatorname{diag}(0,3)$ the projected magnitude is one and amplification is three. The supplied Table 5 gives approximately $6.91/0.32\simeq21.6$ for its rounded rank-four query example. Run the same computation with the top frozen-weight directions or a random basis of identical dimensions for the comparisons in Table 5. The ratio uses the **same consistently scaled** update in all comparisons; record whether a checkpoint stores scaled or unscaled factors. Figure 7 compares leading singular subspaces of the weight and update at different ranks. Ties cutting a degenerate singular subspace make an individual leading-vector interpretation unstable. Further, an invertible change of factor coordinates can alter $A$'s spectrum without changing $BA$. These observations describe trained solutions. They cannot identify a task's minimum rank. [§6, Figures 3–7, Table 5 and Appendices F–G](https://arxiv.org/pdf/2106.09685v1)

## Change rank or target coverage without losing track of the starting function

To widen a trained branch, preserve its old outer products and give the added slots one nonzero factor each. Setting both sides of a new slot to zero makes that slot inert. To shrink, approximate the **scaled update**, not the pretrained weight. The right approximation for matrix error need not preserve task decisions.

~~~text
convert_rank(A,B,s,new_r,new_s):
    require new_r>0 and new_s>0 and s>0
    if new_r<rows(A): require new_r<=min(rows(B),cols(A))  # this thin-SVD port's supported decrease
    require all_finite(A,B,s,new_s)
    if new_r >= rows(A):
        extra = new_r-rows(A)
        A1 = concat_rows(A, random_rows(extra,A.cols))
        B1 = concat_cols((s/new_s)*B, zeros(B.rows,extra))
    else:
        U,v,Vt = truncated_svd(s*(B@A),new_r)
        A1 = sqrt(v/new_s)[:,none] * Vt
        B1 = U * sqrt(v/new_s)[none,:]
        for j with v[j]==0: A1[j,:] = random_row(A.cols)
    require all_finite(cast_factor_type(A1),cast_factor_type(B1))
    return cast_factor_type(A1),cast_factor_type(B1)
for changed projection:
    A1,B1 = convert_rank(old_A,old_B,old_scale,new_rank,new_scale)
    replace_factors_on_same_rows(A1,B1,new_scale)
reset optimizer slots of converted tensors; compare pre/post outputs with dropout off
~~~

For rank one $A=B=[1]$, $s=2$, widening to rank two with $s'=1$ doubles the old $B$ column and adds one zero column. The output change remains two, and the new $B$ column can learn immediately. The retained dynamics still change with scale and optimizer reset. For shrinking, the discarded singular tail bounds linear-output perturbation by $\lVert X\rVert_2\lVert D-D'\rVert_2$ in operator norm. Keep $\alpha/r$ fixed for a controlled rank-only trial. If the scale must change, follow the rescaling above, then retune peak learning rate and warmup with equal validation effort. Inspect first-step factor gradients, held-out acquisition, retention and complete update time.

For cross-attention in a vision-language model, the query and value inputs may even have different widths. Attach separate factors on their actual input streams and preserve the host's mask and fusion rule. A new target projection starts with random $A$ and zero $B$, so adding it initially preserves outputs. Removing an already learned branch preserves the function only if its effect is zero or is merged into a new task-specific dense base. For black-box access to an inference API without weight or gradient access, this construction cannot be applied. If one base serves many unrelated tasks simultaneously, compare grouping by adapter against unmerged batched execution, including output reordering, batch fragmentation, memory for dense copies and latency under realistic task mixes. Original training at scale and the proposed conversions are not experimentally reproduced here.

Source and figure record
