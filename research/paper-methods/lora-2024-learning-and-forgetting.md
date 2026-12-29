# What LoRA learns and retains during language model specialization

## Conclusion and scope

Biderman et al. compare low-rank adaptation (LoRA) with full fine-tuning of Llama-2-7B on code and mathematics. **The training regime changes the answer.** After 20 billion StarCoder-Python tokens, rank 256 reached 0.224 HumanEval pass@1 against 0.263 for full tuning, but retained a higher mean score on three general benchmarks, 0.617 against 0.545. On four epochs of supervised Magicoder examples, the same rank reached 0.498 with retention 0.631. Full tuning after four epochs reached 0.470 with retention 0.512. Its best reported pass@1, 0.497, occurred after eight epochs when retention was 0.446. These points make a case for choosing on two measured outcomes. They do not establish a universal ordering by rank, optimization method, or domain. [Figures 1–3 and Tables S1–S8](https://arxiv.org/pdf/2405.09673v2)

The contribution is an **investigation** of a pre-existing method. It includes terminal training schedules at different budgets, a controlled comparison of target learning and source retention, generation diversity, matrix spectra, hyperparameter sweeps and resource measurements. This report connects the training and measurement procedures and proposes a test of whether rank is limiting on a new task. Source and version record

## From a low-rank layer to the four comparisons

For column-vector notation, an original linear map has weight $W_0\in\mathbb R^{o\times i}$. Its adapter is $\Delta=sUD$, where $D\in\mathbb R^{r\times i}$, $U\in\mathbb R^{o\times r}$ and $s=\alpha/r$. During training the layer returns $W_0x+sUD\,\mathrm{dropout}(x)$, adding any existing base bias once. At evaluation the effective weight is $W_0+sUD$. Hu et al. introduced this parameterization, using low-rank attention updates in several experiments. The present study changes the experimental conditions, including the data, projection coverage and tuning budgets. All main LoRA runs train seven projections per block: query, key, value and output in attention, and gate, up and down in the feed-forward network. Embeddings, normalization weights and vocabulary output remain frozen. Full tuning can change those too. Low-rank factorization and the choice of trainable sites are separate differences from full tuning. [Original LoRA, §§4–5](https://arxiv.org/abs/2106.09685) · [Biderman et al., §§2–3 and Appendix A](https://arxiv.org/pdf/2405.09673v2)

| Regime from the same base weights | Data and exposures | Sequence / global batch / per-device microbatch | Peak learning rate, then weight decay |
| --- | --- | --- | --- |
| Code continued pretraining (CPT) | StarCoder-Python sampled to 20B tokens | 4096 / 192 / 6 | Full and LoRA $10^{-5}$; decay $10^{-6}$ |
| Math CPT | OpenWebMath, 14.7B tokens; later exposure repeats data to 20B | 4096 / 192 / 6 | Full $10^{-5}$, LoRA $4\cdot10^{-5}$; decay 0 |
| Code instruction fine-tuning (IFT) | Magicoder-Evol-Instruct-110K, 72.97M tokens per epoch | 4096 / 192 / 6 | Full $5\cdot10^{-5}$, LoRA ranks 16 and 64 $2\cdot10^{-4}$, rank 256 $10^{-4}$; decay 0 |
| Math IFT | MetaMathQA, 395K pairs and about 103M tokens per epoch, generated from GSM8K and MATH training questions | 1024 / 768 / 24 | Full $10^{-5}$, LoRA ranks 16 and 64 $10^{-4}$, rank 256 $5\cdot10^{-5}$; decay 0 |

These main runs use 32 H100-80GB devices, mixed bfloat16 precision, global gradient clipping at 1, decoupled LionW with coefficients 0.9 and 0.95, LoRA ranks 16, 64 and 256, $\alpha=2r$ and adapter dropout 0.05. The authors name the base tokenizer for CPT and the chat tokenizer for IFT; all start from base model **weights**. Each IFT duration (1, 2, 4, 8 or 16 epochs) is trained separately with 10% warmup and cosine decay to 1% of peak. Code IFT uses 193 packed batches per epoch per the release, so multiplying the global sequence count by 4096 does not reproduce the number of non-padding tokens. Each CPT recipe trains one long trajectory, then forks earlier states for individual cooldowns over the last 20% of 0.25, 0.5, 1, 2, 4, 8, 16 or 20 billion tokens. This distinguishes a cooled endpoint from an intermediate point read directly off one 20B run. [Appendix A](https://arxiv.org/pdf/2405.09673v2) · [Training details](https://github.com/danbider/lora-tradeoffs/tree/af87f73979afd64906f9bb0a6c4c98b92cb5a510#training-details)

## Read the learning, retention and rank evidence together

| Comparison | What the figures establish |
| --- | --- |
| Figures 1–3, code vs math | Figure 1 gives target score against exposure. Figure 2 gives the unweighted mean accuracy of HellaSwag, ARC-Challenge and WinoGrande. Higher means **better retention**. Figure 3 plots these two scores from the same endpoint, retention horizontally and target vertically. Larger markers indicate longer training. Connecting observations from one recipe depicts duration order, including dominated points. It does not compute the nondominated set or imply intermediate checkpoints achieve the line. |
| Code CPT and IFT | On CPT, rank 256 at 20B roughly matches full tuning at 4B (0.224 vs 0.218) with better retention (0.617 vs 0.599), at five times the tokens. Full tuning extends the high-learning end beyond any tested adapter. In IFT the best rank-256 and full points have similar pass@1 but substantially different retention, as reported above. Epoch 4 ranks 16/64 reach only 0.358/0.417. |
| Math CPT and IFT | At 20B math CPT, rank 256 scores 0.202 on GSM8K and retains 0.616; full tuning scores 0.293 and retains 0.618. This full-tuning endpoint dominates that adapter endpoint. At 4B, full tuning already achieves 0.224. In math IFT rank 256 peaks at 0.634 after eight epochs (retention 0.584). Full tuning reaches 0.641 after two epochs (0.599 retained) and 0.642 after four (0.590 retained). Lower ranks can retain more while learning less. |
| Figures 4–5 and S9 | Code IFT alone compares full tuning with attention dropout 0.05/0.1 and weight decay $5\cdot10^{-5}$/$10^{-4}$. Neither setting reproduces the rank-256 retention gain at similar target learning. The histogram counts distinct output strings per problem separately for passing/failing generations. Whitespace, correctness rates and available samples per stratum all affect this measure. Appendix F uses 256 samples per problem at temperature 0.8 instead of 50 at 0.2. Full tuning leads at small $k$, and rank 256 approaches it at large $k$. §4.1 calls the curves equal beyond about 64; Appendix F describes full as superior throughout. The plot shows near convergence. No uncertainty or equivalence margin resolves that wording. |
| Figures 6, S7–S8 | Across depths and training durations of full-tuned StarCoder CPT, the number of singular directions explaining 90% of the update's squared magnitude often runs into the thousands. Middle-layer feed-forward up/down projections generally require more directions than attention. Figure 6 shows six projection families; gate is included in training but has no plotted panel. The authors describe some early updates as 10–100 times typical small ranks; the multiplier depends on the module, threshold and reference rank. The text lists eight endpoint budgets; the plot legend shows 4/8/12/16/20B. Keep these as separate observations. In layer 26's $4096\times4096$ query matrix, base and tuned spectra nearly overlap, yet their difference also needs over 1,500 directions for 90% (roughly 2,000 in the prose). Figure S8 repeats the qualitative effect with two independent Gaussian matrices and a small multiplier. |
| Figures 7, S1–S3 | Targeting feed-forward or all projections performs better than attention-only on Magicoder at matched rank, over 1/2/4 epochs. Different dimensions and target counts change the number of trainable parameters. The two-epoch rate study excludes the gate projection and uses $\alpha=32$, including at rank 64. Learning rates optimal in that sweep (code $5\cdot10^{-4}$, math $2\cdot10^{-4}$ for LoRA) differ from some main-run choices at longer durations. Figure S2 changes the optimizer. Figure S3 changes $\alpha$ at rank 256 and shows a substantial benefit from 512 under the tested conditions. |
| Figures S4–S6 and Tables S9–S13 | On mixed Tülu-v2 (about 326K examples), full and low-rank adaptations overlap on several measures. A single six-epoch run supplies hot checkpoints at 2/4/6 epochs. Rank 16 at epoch 4 scores 5.997 on MT-Bench vs 5.838 full; the authors' one-standard-error comparison covers 80 questions with two turns, and turns within a conversation are dependent. At epoch 6 mean retention is 0.657 vs 0.621 full. Rank 256 peaks at 0.335 on GSM8K; rank 64 peaks at 0.509 on MMLU. Greater rank does not consistently improve all outcomes. |
| Figure S10 and Tables S14–S16 | Theoretical unsharded state for 7B parameters is 112 GB full Adam or 84 GB full Lion. With 1% extra trainable parameters and a two-byte base, the corresponding totals are 15.12 and 14.84 GB. These counts exclude activations and communication. Eight H100s, all-linear adapters and the authors' implementation showed about 15% lower throughput than full tuning at fixed batch size, roughly 40% lower small-batch peak memory and about 15% savings at larger batches. Appendix I refers both to microbatch one and a cap of eight with accumulation from global batch 64. The exact microbatch for every plotted condition is unavailable. |

[Figures 1–7, Appendices A–I and result tables](https://arxiv.org/pdf/2405.09673v2)

The same label “learns less” can refer to target score at fixed tokens, the highest observed score after searching durations, or the score at fixed retained ability. Those questions yield different choices above. Retention is performance on three proxies, not access to the original pretraining distribution. Lower rank can reduce interference by restricting possible changes, or because a weak or poorly optimized adapter moved less. A similar target score with higher retention in code IFT helps distinguish these accounts. Math CPT supplies a counterexample to universal protection at matched learning. The English content of OpenWebMath and the proximity of MetaMathQA to GSM8K training questions are plausible reasons domains differ. Neither domain comparison randomizes the content, format and number of examples independently. [§§3–4, 6](https://arxiv.org/pdf/2405.09673v2)

A later primary experiment trained Llama 3 and Qwen3 models for one epoch on Tulu3 or an OpenThoughts3 subset, swept rank and learning rate independently, and used a constant rate. High-rank LoRA could match the full fine-tuning supervised loss under those conditions. The plotted line takes the minimum over rates **at each training step**; a different run can supply each point. Its metric, base, data and schedule differ from Biderman's end-of-run task scores. It provides a reason to sweep the learning rate and evaluate a single fixed run before attributing a gap to rank. It does not retest these retention or solution-diversity results. [Schulman et al., Methods and results](https://thinkingmachines.ai/blog/lora/)

## Implement the layers and the investigation

### Trainable state and the actual prediction path

Inputs are a pinned decoder-only Llama checkpoint with its tokenizer, a method, targeted layer paths, rank, scale, seed and dropout probabilities. We use row-major batches of activations with weights stored as [output,input]. The paper's written product uses the opposite factor names/order. In this convention PEFT's stored A is D and B is U. Every target gets independent factors. Host primitives preserve pretrained rotary positions, residuals, attention masks and normalization constants.

```text
build(base, method, targets, r, alpha, seed, adapter_p=0.05):
    require method in {base_method,lora,full}
    q = new_model_view(immutable_base=base, base_digest=hash(base), method=method)
    q.host = deep_copy(base) if method==full else read_only(base)
    q.sites = {}; q.trainable = []
    if method==lora:
        callable_paths = {b.path(n) for b in q.host.blocks for n in [query,key,value,output,gate,up,down]}
        require targets nonempty, no duplicates, and set(targets) subset of callable_paths
        for path in targets:
            o,i = shape(q.host.W[path]); require 0<r<=min(o,i) and alpha>0
            D = uniform([r,i], -1/sqrt(i), 1/sqrt(i), rng=private_rng(seed,path))
            U = zeros([o,r])
            q.sites[path] = record(D=D,U=U,s=alpha/r,p=adapter_p)
            q.trainable.extend([D,U])
    if method==full: q.trainable = unique_parameters(q.host)
    # For method=base_method, a read-only native host and empty sites serve as the untuned control.
    set_owned_parameter_gradient_flags(q,exactly=q.trainable)
    return q

linear(q,path,x,training):
    y = x @ transpose(q.host.W[path]) + base_bias_if_present(q.host,path)
    if path in q.sites:
        a = q.sites[path]
        y += a.s * ((dropout(x,a.p,training) @ a.D.T) @ a.U.T)
    return y

logits(q, tokens, positions, causal_key_mask, training):
    H = q.host; h = H.embedding[tokens]
    for b in H.blocks:
        v = b.input_norm(h)
        Q,K,V = [linear(q,b.path(name),v,training) for name in [query,key,value]]
        c = native_causal_attention_with_rotary(Q,K,V,positions,causal_key_mask,
                                                attn_dropout=b.attn_p if training else 0)
        h = h + linear(q,b.path(output),c,training)
        v = b.post_attention_norm(h)
        f = silu(linear(q,b.path(gate),v,training)) * linear(q,b.path(up),v,training)
        h = h + linear(q,b.path(down),f,training)
    return H.vocab_projection(H.final_norm(h))            # scores for NEXT token at each position

reopen_for_eval(base, artifact):
    require hash(base)==artifact.base_digest and matching_tokenizer_and_layout(artifact)
    if artifact.parent_ref exists:
        parent=registry.load_verified_artifact(artifact.parent_ref)
        require parent.base_digest==artifact.base_digest and parent.training_cost.unit==artifact.stage_cost.unit
        require artifact.training_cost==parent.training_cost+artifact.stage_cost
    else: require artifact.training_cost==artifact.stage_cost
    if artifact.method in {full,merged}:
        h=load_all_verified_weights(artifact.payload)
        return inference_record(host=h,sites={},method=artifact.method,immutable_base=base,base_digest=hash(base))
    require artifact.method==lora and all payload paths belong to the seven executed projection families
    q = build(base,base_method,[],0,0,0); q.method=lora
    for path in artifact.payload.keys():
        D,U,s,p = verified_named_values(artifact.payload,path); o,i=shape(base.W[path])
        require shape(D)==[rows(D),i] and shape(U)==[o,rows(D)] and s>0 and 0<=p<1
        q.sites[path]=readonly_record(D=D,U=U,s=s,p=p)
    return q                                              # all dropout disabled by logits(...,false)

merge_for_serving(q):
    require q.method==lora and q is unmerged
    h = deep_copy(q.host)
    for path,a in q.sites: h.W[path] = cast_like(h.W[path], float32(h.W[path])+a.s*(float32(a.U)@float32(a.D)))
    return inference_record(host=h,sites={},method=merged,base_digest=q.base_digest)  # apply delta once

publish_endpoint(base,state,run,fixtures):
    q=state.q; require fixtures nonempty and hash(base)==q.base_digest
    payload = complete_host_state(q.host) if q.method==full else named_site_factors_scales_and_dropout(q.sites)
    a = immutable_artifact(run_id=run.id,stage=state.step,method=q.method,
                           realized_nonpad_input_tokens=state.realized_nonpad_input_tokens,
                           realized_supervised_tokens=state.realized_supervised_tokens,
                           base_digest=hash(base),tokenizer=run.tokenizer,evaluation_encoder=run.evaluation_encoder,
                           domain=run.domain,parent_ref=state.parent_ref,stage_cost=state.completed_cost,
                           training_cost=state.parent_cost+state.completed_cost,diagnostic=run.diagnostic,payload=payload)
    original_ref=registry.write_immutable_bytes(serialize(a))
    original=deserialize_checked(registry.read_bytes(original_ref)); restored=reopen_for_eval(base,original)
    models=[(original,restored)]; serving_ref=original_ref
    if q.method==lora:
        dense=merge_for_serving(restored)
        m=copy_manifest_with_new_payload(original,method=merged,payload=complete_host_state(dense.host))
        serving_ref=registry.write_immutable_bytes(serialize(m))
        on_disk=deserialize_checked(registry.read_bytes(serving_ref))
        models.append((on_disk,reopen_for_eval(base,on_disk)))
    for raw in fixtures:
        ids,positions,mask=run.evaluation_encoder(raw)
        expected=logits(q,ids,positions,mask,false)
        # Use a single unpadded prompt, deterministic first-argmax ties and the same positive reply allowance/stops.
        greedy=run.parity_generation.with_temperature(0); require greedy.max_new_tokens>=1
        seq=generate_with_ids(q,ids,greedy,raw.id,0); require seq succeeded and len(seq.emitted_ids)>0
        for loaded,graph in models:
            ids2,pos2,mask2=loaded.evaluation_encoder(raw)
            require (ids2,pos2,mask2)==(ids,positions,mask)
            require all_finite_and_close(logits(graph,ids2,pos2,mask2,false),expected,run.dtype_tolerance)
            actual=generate_with_ids(graph,ids2,greedy,raw.id,0); require actual succeeded
            require actual.emitted_ids==seq.emitted_ids and actual.stop_reason==seq.stop_reason
    registry.bind_checked_references(original_ref,serving_ref)
    return original.with_verified_content_id(original_ref)
```

Writing $G$ for the data gradient with respect to the effective weight when dropout is off, the factor gradients are $sG D^\top$ for $U$ and $sU^\top G$ for $D$. With dropout on, form the branch gradient using the dropped input instead. Zero $U$ preserves the base output initially; only $U$ receives a first-step data gradient if $D$ and the signal are nonzero. Decay can still shrink $D$. Making both factors zero would suppress both data gradients. The original description uses a Gaussian for the nonzero factor. A contemporaneous PEFT implementation uses the Kaiming-uniform setting above with `init_lora_weights=true`, consistent with the saved configuration. Its exact installed version was not supplied. Merged and unmerged evaluation are algebraically equivalent before rounding; compare raw-token logits with declared precision tolerance and use deterministic decoding for parity. [Paper, §2](https://arxiv.org/pdf/2405.09673v2) · [PEFT layer](https://github.com/huggingface/peft/blob/748f7968f3a31ec06a1c2b0328993319ad9a150a/src/peft/tuners/lora/layer.py) · [Saved configuration](https://huggingface.co/LoRA-TMLR-2024/magicoder-lora-rank-16-alpha-32/blob/524a8b52c066b9977e8384cd5c99a73e529f9ed8/adapter_config.json)

### Construct targets, step Lion and fork training at the right time

Inputs are raw CPT documents or IFT prompt/response records plus a manifest fixing their order, split, tokenizer, serialization, packing, sequence length and loss mask. The reconstruction trains all non-padding within-document target tokens for CPT and only response content and its end token for single-turn IFT. It inserts a beginning/end token per record, blocks attention between packed records and resets positions. These choices make the reconstruction executable; exact packing, chat delimiters and loss masks for the historical jobs are unavailable. Use the tokenizer's declared chat template or a saved literal serializer, with role delimiters included exactly once.

```text
training_rows(record, recipe):
    if recipe.kind==CPT:
        ids = [BOS] + tokenize_without_specials(record.text) + [EOS]; target = [false]+[true]*(len(ids)-1)
    else:
        turns = paired_roles(record)      # Magicoder instruction/response; MetaMathQA query/response;
                                          # Tülu ordered user/assistant messages including earlier turns
        ids,role_spans = recipe.serializer.tokens_and_roles(turns,recipe.tokenizer)
        target = [role_spans[t] in {last_assistant_content,last_assistant_eos} for t in indices(ids)]
    if recipe.kind==CPT: pieces = successive_nonoverlapping_slices(ids,target,recipe.max_len)
    else: pieces = [right_truncate_together(ids,target,recipe.max_len)]
    for ids,mask in pieces:
        mask[0] = false                   # no previous context for first token after a cut
        if any(mask): yield (ids,mask,record.id)

pack_records(records,recipe):
    row=empty_row()
    for record in records:
        for ids,target,source_id in training_rows(record,recipe):
            if occupied(row)+len(ids)>recipe.max_len: yield pad(row); row=empty_row()
            row.append(ids,target,source_id,piece_id=fresh_occurrence_id(),positions=range(len(ids)))
    if occupied(row)>0: yield pad(row)
    # pad uses false targets and an identifiable pad segment. Shuffle and group packed rows into global batches.

fresh_state(q,stream_cursor,seed,parent=None):
    cost_zero=zero_cost_in_declared_unit(stream_cursor.run_cost_unit)
    parent_cost,parent_ref=cost_zero,None
    initial_input_tokens,initial_supervised_tokens=0,0
    if parent exists:
        prev=registry.load_verified_artifact(parent.id)
        require not prev.diagnostic and prev.base_digest==q.base_digest and prev.training_cost.unit==cost_zero.unit
        parent_cost,parent_ref=prev.training_cost,prev.id
        initial_input_tokens,initial_supervised_tokens=prev.realized_nonpad_input_tokens,prev.realized_supervised_tokens
    return state(q=q,moments=zeros_for_each(q.trainable),step=0,stream_cursor=stream_cursor,
                 parent_ref=parent_ref,parent_cost=parent_cost,realized_nonpad_input_tokens=initial_input_tokens,
                 realized_supervised_tokens=initial_supervised_tokens,
                 rng=private_generator(seed),completed_cost=cost_zero,initial_digest=digest_of_start(q,seed,stream_cursor))

training_loss_sum(q,mb,rng,training):
    idx = {(b,t): t>=1 and mb.target[b,t] and mb.piece[b,t-1]==mb.piece[b,t]}
    if idx empty: return record(sum_loss=0,count=0)
    mask = nonpad_key & same_piece & causal_order; allow only self for unused pad queries
    z = with_rng(rng,logits(q,mb.ids,mb.positions,mask,training))
    return record(sum_loss=sum(-logsoftmax(z[b,t-1])[mb.ids[b,t]] for b,t in idx),count=len(idx))

train_step(state, packed_global_batch, next_cursor, lr, cfg):
    q = state.q; total = count_targets_across_all_ranks_and_microbatches(packed_global_batch)
    # Count physical non-padding input positions once across disjoint data-parallel samples, across all microbatches.
    seen=allreduce_sum(sum(mb.nonpad.sum() for mb in local_microbatches(packed_global_batch)))
    require total>0; grad = zeros_like_each(q.trainable); loss_sum=0
    # Count exactly the same (b,t) predicate as training_loss_sum, summing local counts globally.
    rng = independent_copy(state.rng)                 # supplies all dropout draws in this trial
    for mb in local_microbatches(packed_global_batch):
        part = training_loss_sum(q,mb,rng,training=true)
        if part.count>0: grad += autodiff(part.sum_loss,q.trainable); loss_sum += part.sum_loss
    # All ranks participate, including ranks with no real targets. Indexed loss helper below handles empty shards.
    grad = allreduce_sum(grad)/total; loss_sum = allreduce_sum(loss_sum)
    if any_nonfinite(loss_sum,grad): return failed
    g = clip_global_norm(grad,1); old = state.moments; P = q.trainable
    for p in P:
        direction = sign(0.9*old[p]+0.1*g[p])
        next_p[p] = (1-(lr/cfg.peak_lr)*cfg.decay[p])*p - lr*direction
        next_m[p] = 0.95*old[p]+0.05*g[p]
    if any_nonfinite(next_p,next_m): return failed
    commit_all(P=next_p, moments=next_m, step=state.step+1, stream_cursor=next_cursor, rng=rng.after_forward,
               completed_cost=state.completed_cost+this_global_step_cost_in_run_unit,
               realized_nonpad_input_tokens=state.realized_nonpad_input_tokens+seen,
               realized_supervised_tokens=state.realized_supervised_tokens+total)
    return state

schedule(t,H,recipe):
    if recipe.kind==IFT:
        W = round(0.1*H)
        if t<W: return recipe.peak_lr*t/W
        u = (t-W)/max(1,H-W)
        return recipe.peak_lr*(0.01+0.99*(1+cos(pi*u))/2)
    W,C = recipe.warmup_steps(H),recipe.cooldown_start(H)
    if t<W: return recipe.peak_lr*t/W
    if t<C: return recipe.peak_lr
    return recipe.peak_lr*(H-t)/max(1,H-C)

train_endpoint(initial, horizon_steps, recipe, shared_snapshots):
    H = horizon_steps
    if recipe.kind==CPT:
        C = recipe.cooldown_start(H)
        ok = [s for s in shared_snapshots if s.step<=C and s.initial_digest==initial.initial_digest and
              s.history_matches(recipe optimizer, data order, rng policy, flags and schedule(t,H,recipe) for every prior t)]
        state = independent_restore(latest_by_step(ok)) if ok else copy(initial)
    else: state = copy(initial)                      # independent IFT endpoint
    while state.step<H:
        mb,next_cursor = peek_batch(state.stream_cursor,recipe)
        state = train_step(state,mb,next_cursor,schedule(state.step,H,recipe),recipe)
        if state==failed: return failed
        if recipe.is_long_CPT_backbone_run and save_here(state.step):
            save_immutable_full_state(state,recipe.history) # register snapshot with the long recipe
        if recipe.is_Tulu_six_epoch_run and crosses_epoch(state) in {2,4,6}:
            recipe.saved_hot_endpoints.append(publish_endpoint(state.q.immutable_base,state,recipe,recipe.raw_parity_fixtures))
    return publish_endpoint(state.q.immutable_base,state,recipe,recipe.raw_parity_fixtures)

run_duration_study(base,recipe,budgets,suites):
    stream=recipe.replayable_cursor(pack_records(recipe.ordered_training_records,recipe))
    initial=fresh_state(build(base,recipe.method,recipe.paths,recipe.r,recipe.alpha,recipe.seed),stream,recipe.seed)
    endpoints=[]
    if recipe.kind==CPT:
        long=recipe.with_backbone_save_enabled()
        endpoints.append(train_endpoint(initial,max(budgets),long,[]))
        for H in budgets below max(budgets): endpoints.append(train_endpoint(initial,H,recipe,long.saved_snapshots))
    elif recipe.is_Tulu_six_epoch_run:
        train_endpoint(initial,max(budgets),recipe,[]); endpoints=recipe.saved_hot_endpoints_at([2,4,6])
    else:
        for H in budgets: endpoints.append(train_endpoint(initial,H,recipe,[]))
    for a in endpoints where a succeeded:
        q=reopen_for_eval(base,a)
        if not recipe.is_Tulu_six_epoch_run: save_paired_row(a.id,a.realized_nonpad_input_tokens,measure(q,recipe.domain,suites))
        else:
            save(a.id,a.realized_nonpad_input_tokens,measure(q,math,suites),mixed_task_metrics(q,suites.subjects,suites.conversations,suites.chat))
```

Budgets reaching the trainer are numbers of completed global updates derived from a recorded stream of exposures and epoch boundaries. The full job manifest must state how it rounds a token horizon and handles a final partial batch. In this reconstruction, the stored duration counts actual non-padding input positions committed in global updates, including special tokens and repeated exposures. A separate counter counts the next-token targets in the loss. Restoring a CPT fork restores both counters. For example, an approved update with six input positions and four targets advances them by six and four even if its padded batch holds eight positions. The paired result and the spectrum both read the first stored counter. A historical checkpoint identified only by a nominal branch label, such as “4B,” can be reported separately with that label; the realized count cannot be recovered from the name. Each run saves results under a unique method, seed, data and schedule identifier. The data cursor and dropout generator advance only when the trial commits a complete update. A failed trial leaves its reusable source snapshot intact. In a distributed implementation that averages gradients automatically, compensate for the number of ranks to realize the global token denominator. A microbatch with 1 target and another with 9 must contribute weights 1/10 and 9/10. Equal averaging of their mean losses would change the gradient. Fixed embeddings and normalization operators still transmit input gradients.

For CPT, Appendix A sets warmup/time scale to 1,000 batches and the longest cooldown to 5,086. Foundry's inverse-square-root schedule has an asymptote coefficient of 1 here, so its middle is flat. Short budgets need special handling. At 192 sequences of length 4,096, 0.25B fully occupied tokens span only about 318 steps, less than the stated warmup. The exact short-run overrides were not recovered. A concrete portable schedule uses $C=H-\mathrm{round}(0.2H)$ and $W=\min(1000,\mathrm{round}(0.1H))$ for short runs that otherwise overlap warmup and cooldown, otherwise $W=1000$. Restore model, moments, data order and all random states only from a branch point whose entire earlier schedule, masks and stream match the target. If the warmup changed, start fresh. Record both exposed tokens and tokens with a supervised loss. [Appendix A](https://arxiv.org/pdf/2405.09673v2) · [LionW](https://github.com/mosaicml/llm-foundry/blob/8274c6cf0e756816c7dc303370b68c7bb1663b27/llmfoundry/optim/lion.py) · [Cooldown implementation](https://github.com/mosaicml/llm-foundry/blob/8274c6cf0e756816c7dc303370b68c7bb1663b27/llmfoundry/optim/scheduler.py)

### Measure target learning, useful variation and source retention

Inputs are an evaluation-only checkpoint, benchmark records with stable IDs and frozen manifests. Each manifest fixes few-shot examples, tokenizer, prefix spacing, context and generation limits, stop strings, random seeds, and treatment of failures. A generated wrong answer or timed-out program is a scored failure. A missing sample or runner failure leaves a measurement incomplete. No generated program was executed for this report.

```text
generate_with_ids(q, prompt_ids, spec, problem_id, draw):
    require integer_token_ids(prompt_ids) and spec.max_new_tokens>=1
    context = min(q.host.context_limit,spec.context_limit)
    if len(prompt_ids)==0 or len(prompt_ids)+spec.max_new_tokens>context: return evaluation_failure
    ids = copy(prompt_ids); emitted=[]; reason=length_limit
    rng = stream(spec.evaluation_seed,problem_id,draw)
    repeat up to spec.max_new_tokens:
        z = last_position(logits(q,ids,ordinary_positions(ids),causal_mask(ids),false))
        if any_nonfinite(z): return evaluation_failure
        if spec.temp==0: tok = first_argmax(z)
        else:
            probs = softmax(z/spec.temp); order = stable_sort_tokens_by_probability_desc(probs)
            keep = shortest_prefix(order) whose summed probability >= spec.top_p
            tok = categorical(renormalize(probs[keep]), rng)
        emitted.append(tok)                 # include a terminating EOS in parity, omit it from decoded text
        if tok==EOS: reason=eos; break
        ids.append(tok)
        if any declared stop string occurs in decoded_new_tokens(ids,prompt_ids): reason=stop_string; break
    return record(emitted_ids=emitted,stop_reason=reason,text=decoded_new_tokens_trimmed_at_first_stop(ids,prompt_ids,spec.stops))

generate(q,prompt_ids,spec,problem_id,draw):
    result=generate_with_ids(q,prompt_ids,spec,problem_id,draw)
    return evaluation_failure if result failed else result.text

code_metrics(q, problems, spec, ks):
    H={}; diversity={}
    require all 1<=k<=spec.n for k in ks and every problem ID unique
    for p in problems:                           # anchor test has 164 independent problem IDs
        prompt = spec.strip_or_preserve(p.signature_and_docstring)
        passed=[]; strings=[]
        for j in range(spec.n):
            text = generate(q,spec.tokenizer.encode(prompt,add_specials=spec.prompt_specials),spec,p.id,j)
            if text==evaluation_failure: return incomplete
            source = prompt+text
            outcome = benchmark_runner(source,p.tests,p.entry_point,timeout=spec.timeout)
            if outcome is infrastructure_failure: return incomplete
            passed.append(outcome==all_tests_passed); strings.append(text)
        c = sum(passed); n = len(passed)
        for k in ks: H[p.id,k] = 1 if n-c<k else 1-product((n-c-i)/(n-i) for i in range(k))
        for flag in [true,false]:
            rows = [j for j in range(n) if passed[j]==flag]
            diversity[p.id,flag] = (len(rows),len(set(strings[j] for j in rows)))
    for flag in [true,false]:
        histogram[flag] = counts_by_unique_string_count(diversity,flag,include_zero=true)
    return record(scores={k:mean(H[p.id,k] for p in problems) for k in ks},diversity=diversity,histogram=histogram)

gsm_accuracy(q, items, manifest):
    hits = []
    for p in items:                              # 1,319 test problems in reported benchmark
        demonstrations = [manifest.train_by_id[i] for i in manifest.five_fixed_train_ids[p.id]]
        prompt = join([format("Question: {q}\nAnswer: {a}",d.question,d.gold_work)
                       for d in demonstrations], separator="\n\n") + "\n\nQuestion: " + p.question + "\nAnswer:"
        ans = generate(q,manifest.tokenizer.encode(prompt,add_specials=manifest.prompt_specials),manifest.greedy,p.id,0); if failed(ans): return incomplete
        found = first_regex_capture(ans, pattern="#### (-?[0-9.,]+)")
        gold = substring_after_last(p.gold_work,"#### ")
        clean = lambda x: remove_final_period(remove_commas_and_dollar_signs(strip(x))).lower()
        hits.append(found exists and clean(found)==clean(gold))
    return mean(hits)

source_scores(q, datasets, manifests):
    for task in [HellaSwag,ARC_Challenge,WinoGrande]:
        hits = []
        for item in datasets[task]:
            m = manifests[task]
            ds = concatenate_correctly_answered_demos(m.ordered_demo_ids[item.id], m.delimiters)
            if task==WinoGrande:
                pairs = [(ds+context,item.common_continuation) for context in item.context_options]
            else:
                pairs = [(ds+item.query+m.answer_delimiter,choice) for choice in item.choices]
            scores = []
            for context,cont in pairs:
                # Harness split encoding: context with its special-token policy; continuation with no BOS.
                ctx,tail = m.encode_context_and_completion(context,cont, apply_prefix_space=m.prefix_space)
                require nonempty(tail) and len(tail)<m.context_length<=q.host.context_limit
                ctx = keep_rightmost_context_with_predecessor(ctx,m.context_length-len(tail))
                ids = concat(ctx,tail); z = logits(q,ids,ordinary_positions(ids),causal_mask(ids),false)
                if any_nonfinite(z): return incomplete
                logp = [logsoftmax(z[len(ctx)+j-1])[tail[j]] for j in range(len(tail))]
                scores.append(mean(logp))        # minimum continuation perplexity
            hits.append(first_argmax(scores)==item.gold_index)
        accuracy[task] = mean(hits)
    return accuracy, sum(accuracy.values())/3
```

HumanEval uses zero-shot signatures and docstrings. Main figures sample 50 completions with temperature 0.2 and top-p 0.95, then estimate pass@1. The versioned BigCode implementation's named `humaneval` strips outer prompt whitespace and stops at specified new top-level constructs, code fences or separators. It concatenates the completion to the prompt and appends the problem's tests and entry-point check in the runner. Pin the variant and stopping policy. Appendix F uses $n=256$ and temperature 0.8; the paper does not specify a new top-p value. The estimator averages $1-\binom{n-c}{k}/\binom{n}{k}$ **over problems**, retaining repeated samples. With [correct A, correct A, wrong B], pass@1 is 2/3, pass@2 is 1, and each outcome group has one unique string. Deduplicating before computing pass@1 would give 1/2. For Figure 5 save the raw completion, processed completion and test outcome. Declare which string defines identity and whether empty pass/fail groups get their own bin; the plotting code and these details were not released. Counts are sensitive to both sampling and the number of passing/failing slots. Compare conditional unique counts at matched stratum size before making a semantic-diversity claim. [HumanEval harness](https://github.com/bigcode-project/bigcode-evaluation-harness/blob/84b96da31b7f840b55c5733325346176140cdb6b/bigcode_eval/tasks/humaneval.py) · [Original estimator](https://arxiv.org/abs/2107.03374) · [Figures 5 and S9](https://arxiv.org/pdf/2405.09673v2)

GSM8K uses five worked examples, greedy generation and strict answer extraction. The pinned harness stops on a new question or end markers and matches the numeric string after the first qualifying four-hash delimiter. A correct number in plain prose with no delimiter fails the strict filter. Replacing it with a last-number parser measures another task. For the three source tests, divide the log probability by continuation length. For two alternatives with log-probability sums −2 and −3 on one and three tokens respectively, mean scoring selects the second. In WinoGrande the two candidate prefixes use a common continuation; scoring the pronoun options alone reverses the conditioning direction. A concrete May 2024 Foundry manifest sets HellaSwag/ARC-Challenge/WinoGrande shots to 10/10/0. A coexisting v0.3 file lists 0 or 10, 3 or 25, and 5 respectively. The paper does not identify which manifest/rows it selected. These triples are documented witnesses, not asserted historical settings. Preserve each benchmark accuracy before taking the three-way mean; otherwise the largest dataset controls the reported retention. [GSM8K strict filter](https://github.com/EleutherAI/lm-evaluation-harness/blob/a9eaaf46f1e246e5ce090e37f2f99fe1cfe5a919/lm_eval/tasks/gsm8k/gsm8k.yaml) · [Gauntlet task manifest](https://github.com/mosaicml/llm-foundry/blob/8274c6cf0e756816c7dc303370b68c7bb1663b27/scripts/eval/yamls/tasks.yaml) · [Continuation scorer](https://github.com/mosaicml/llm-foundry/blob/8274c6cf0e756816c7dc303370b68c7bb1663b27/llmfoundry/eval/metrics/nlp.py#L331-L358)

Inputs for the Tülu follow-up include 57 subject-specific multiple-choice sets, 80 two-turn conversations, a fixed chat renderer, predeclared generation settings, and the official single-answer grading templates with optional reference solutions. Freeze the evaluator model/version and its returned ratings where reproducibility matters. The publication describes GPT-4 grading; its exact judge snapshot, prompt files and sampling seeds were not provided.

```text
mixed_task_metrics(q,subjects,conversations,spec):
    subject_scores=[]
    for subject in subjects:
        hits=[]
        for item in subject:
            prompt=spec.mmlu_template(subject,item,spec.fixed_demos[item.id])
            # Portable four-answer-letter scorer. Freeze any prefix-space or multi-token conventions.
            scores=[mean_causal_logprob_of_continuation(q,prompt,label) for label in ["A","B","C","D"]]
            if any_nonfinite(scores): return incomplete
            hits.append(first_argmax(scores)==item.gold_index)
        subject_scores.append(mean(hits))
    grades=[]
    for conv in conversations:
        history=[]; previous_reference=[]
        for t in [0,1]:
            history.append((user,conv.question[t]))
            prompt_ids = spec.chat_tokenizer.apply_chat_template(history,tokenize=true,add_generation_prompt=true)
            # All earlier messages are retained; if the full prompt plus reply allowance cannot fit, mark incomplete.
            reply = generate(q,prompt_ids,spec.chat_generation(conv.category),conv.id,t)
            if failed(reply): return incomplete
            history.append((assistant,reply))
            if reference_required(conv.category): previous_reference.append(conv.reference[t])
            request = spec.judge_template(conv.category,t,history,previous_reference)
            rating = parse_single_official_grade(spec.fixed_judge(request))
            if rating outside 1..10 or missing: return incomplete
            grades.append(rating)
    return mean(subject_scores),mean(grades),sample_std(grades)/sqrt(len(grades))
```

The last statistic mirrors the paper's 160-turn standard error. Resampling conversations as clusters would preserve their within-pair dependence. A frozen judge protocol, exact demonstration records, and the historical MMLU task settings would be necessary for closer replication. For a new experiment, score GSM8K and the three source benchmarks with the same caller and compare the same hot Tülu checkpoint across all measures. The Tülu runs use length 4096, batch 192, full peak rate $5\cdot10^{-6}$ and adapter rate $10^{-4}$. [Appendix C and Tables S9–S13](https://arxiv.org/pdf/2405.09673v2)

### Pair the measurements and select a real checkpoint

Inputs are a base model, a list of unique terminal model IDs, one frozen suite for each split, a fixed training-token or compute cap, and a minimum acceptable retention. Frozen checkpoint metadata records recipe, method, rank, scale, module mask, seed, budget, optimizer and cooldown status. Structural validity requires every candidate's target and source predictions to come from the same model. Use development metrics for a prospective decision. The paper descriptively plots the reported benchmarks at many durations, so a maximum selected from those points is exploratory.

```text
measure(q,domain,suite):
    if domain==code:
        summary=code_metrics(q,suite.problems,suite.code_spec,[1]); if summary incomplete: return incomplete
        target=summary.scores[1]
    else: target=gsm_accuracy(q,suite.math,suite.gsm_spec)
    src=source_scores(q,suite.sources,suite.source_specs)
    if target is incomplete or src is incomplete: return incomplete
    per_task,retention=src
    if any_nonfinite(target,retention,per_task): return incomplete
    return record(target=target,retention=retention,source=per_task)

frontier_and_choice(base, artifacts,domain,dev,heldout,cap,retention_floor):
    native=build(base,base_method,[],0,0,0)   # base_method denotes the frozen native control
    base_score = measure(native,domain,dev); require complete(base_score)
    rows=[]
    for entry in artifacts:
        a=entry.artifact; require not a.diagnostic and a.training_cost.unit==cap.unit
        require same_base_and_eval_contract(a,base,dev) and a.domain==domain
        q=reopen_for_eval(base,a); v=measure(q,domain,dev)
        if not complete(v): record_failed(a.id); continue
        rows.append(record(id=a.id,target=v.target,retention=v.retention,source=v.source,
                    learning_gain=v.target-base_score.target, forgetting_loss=base_score.retention-v.retention,
                    cost=a.training_cost))
    allowed=[u for u in rows if u.cost<=cap]
    frontier=[u for u in allowed if not any(v.target>=u.target and v.retention>=u.retention
                  and (v.target>u.target or v.retention>u.retention) for v in allowed)]
    eligible=[u for u in frontier if u.retention>=retention_floor]
    if eligible empty: return frontier,no_feasible_checkpoint
    w=first_sort(eligible,descending=[target,retention],ascending=[cost,id])
    result=measure(reopen_for_eval(base,lookup_exact_artifact(w.id)),domain,heldout)
    if result incomplete: return frontier,w.id,incomplete_heldout_evaluation
    return frontier,w.id,result
```

For the StarCoder example, a target floor slightly above 0.22 would admit the 20B rank-256 score; imposing a four-billion-token cap excludes that point. The budget unit determines feasibility. A cap on optimizer steps, training tokens or device-hours can produce different winners. Keep separate charts for domain, regime, metric definition and decoding temperature. For uncertainty in the comparison, pair bootstrap resamples by benchmark problem across checkpoints, perform a second resampling over training seeds when available, and state where only a single run is known. The paper does not give complete per-seed raw predictions. [Figure 3 and Appendix D](https://arxiv.org/pdf/2405.09673v2)

### Reconstruct the update and test what its rank means

Inputs are exact matching checkpoint revisions, canonical layer paths, a fixed floating-point precision and a variance threshold. Reassemble all shards of a weight before subtracting. Confirm orientation, architecture, shape, scaling and unmerged state per path. Casting saved low-precision tensors to higher precision permits safer subtraction but cannot recover differences erased at save time. Here “effective rank” is the smallest number of singular values whose **squares** account for at least 90% of the squared Frobenius norm; it differs from algebraic, entropy-based and stable rank.

```text
spectrum(A, fraction=0.9):
    require 0<fraction<=1 and all_finite(A)
    s=singular_values_descending(float64(A)); E=sum(s*s)
    if E==0: return record(s=s,F=zeros(len(s)),k=0)
    cumulative=cumsum(s*s)/E
    k=first_index(clamp_last_entry_to_one(cumulative)>=fraction)+1
    return record(s=s,F=cumulative,k=k)

analyze(base,full_endpoints,paths):
    records=[]
    for a in full_endpoints:
        require a.method==full and a.base_digest==hash(base)
        for path in paths:
            W0=float64(reassemble(base,path)); W1=float64(reassemble(a,path))
            require same_site_layout_and_shape(base,a,path)
            delta=W1-W0
            for tag,A in [(base_weight,W0),(tuned_weight,W1),(update,delta)]:
                s,F,k=spectrum(A)
                records.append((a.id,a.realized_nonpad_input_tokens,path.block,path.module,tag,s,F,k))
    return records                 # plot rank by depth, module and duration; compare spectra for one matched site

gaussian_control(seed,scales):
    A,B=two_independent_standard_normal_matrices([1000,1000],seed)
    s0=spectrum(A).s
    for c in scales where c>0:
        mix=spectrum(A+c*B); small=spectrum(c*B)
        output(c,mean(abs(s0-mix.s)),mix.k,small.k,s0,mix.s,small.s)
```

For singular values [4,1], the first component carries 16/17 of the energy and the 90% rank is one. Dividing 4 by 5 would incorrectly return two. Subtract matrices **first**, not their separately sorted singular values: $W_0=\operatorname{diag}(2,1)$ and $W_1=\operatorname{diag}(1,2)$ have the same singular values but $W_1-W_0$ has two equal, nonzero singular values. A factorized update has algebraic rank at most $r$ before saving/rounding. A full optimizer can find many weak directions. This establishes a limitation on exactly reproducing *that matrix*, not the minimum rank for the task. Only code CPT received this primary spectral analysis. [§§4.6, 6 and Appendix E](https://arxiv.org/pdf/2405.09673v2)

## Apply the evidence to a new specialist

**If the question is whether rank limits performance**, compare a function-preserving rank expansion with a same-rank continuation, a freshly trained larger adapter, and full tuning on a comparable budget. Do not pick the expansion width by copying the 90% spectral rank. A width sufficient for predictions may be much smaller. In Llama-2-7B with hidden width 4,096 and feed-forward width 11,008, the four attention projections alone cost $4r(4096+4096)$ factors per block, the three feed-forward projections $3r(4096+11008)$. Across 32 blocks, all seven maps give 39,976,960 trainable factor entries at rank 16 and 639,631,360 at rank 256. Appendix H’s one-percent illustration therefore cannot stand in for the rank-256 memory budget. Their equal-rank comparison changes parameter count. To test where capacity helps, match the totals across target sets as closely as integer ranks allow, record the residual count difference, and give each rate grid the same search budget.

Inputs are an accepted low-rank task artifact, a pinned base, a new width $R>r$, independent random initialization, matching training records, and development records for target and source. Each arm has its own mutable parameter and optimizer state. The expansion preserves the previous deterministic evaluation map immediately. The procedure starts a fresh optimizer in both continuation arms to make a matched test; exact training-trajectory continuation would require the original moments, cursor, step, scheduler and random state.

```text
widen(base,artifact,R,new_alpha,seed,fixtures,gradient_fixture):
    old=reopen_for_eval(base,artifact); require artifact.method==lora and nonempty(fixtures)
    new=independent_copy_of_adapter_task_with_readonly_base(old)
    for path,a in old.sites:
        r,i=shape(a.D); o=rows(a.U); require r<R<=min(i,o)
        s2=new_alpha/R; require s2>0
        D2=concatenate_rows(copy(a.D), uniform([R-r,i],-1/sqrt(i),1/sqrt(i),rng=private_rng(seed,path)))
        U2=concatenate_columns((a.s/s2)*copy(a.U),zeros([o,R-r]))
        new.sites[path]=record(D=D2,U=U2,s=s2,p=a.p)
    new.trainable=all_current_factor_refs(new); enable_exactly_these_owned_parameters(new)
    for f in fixtures:
        ids,positions,mask=artifact.evaluation_encoder(f)
        require finite_close(logits(old,ids,positions,mask,false),logits(new,ids,positions,mask,false))
    # A labeled nondegenerate packed batch from training; no stochastic masks or decay for this derivative check.
    require set_of_parameter_ids(new.trainable)==set_of_parameter_ids(all_current_factor_refs(new))
    gb=one_global_batch(pack_records(gradient_fixture.raw_training_records,gradient_fixture.recipe))
    require positive_supervised_count(gb); eps,tol=gradient_fixture.difference_step,gradient_fixture.tolerance
    f = lambda: sum(training_loss_sum(new,mb,seed,training=false).sum_loss for mb in gb.microbatches)
    derivative = autodiff(f(),new.trainable)
    for path,a in new.sites:
        r=rows(old.sites[path].D)
        require near_zero(derivative[a.D][r:,:])
        j = argmax_absolute_coordinate(derivative[a.U][:,r:]) transformed to full U column indices
        require abs(derivative[a.U][j])>tol
        # Perturb and restore the registered production tensor on a working copy; calculate the SAME task loss.
        numeric = central_difference(f,a.U,j,epsilon=eps)
        require finite_close(numeric,derivative[a.U][j],tol)
    probe=independent_writable_task_copy(new); probe.trainable=all_current_factor_refs(probe)
    # Disable dropout for this one diagnostic. The Llama host has zero attention dropout in this control.
    for a in probe.sites.values(): a.p=0
    state=fresh_state(probe,gradient_fixture.cursor,seed)
    cfg=gradient_fixture.recipe.with_peak_lr_and_zero_decay(gradient_fixture.positive_lr).with_diagnostic(true)
    require set_of_parameter_ids(state.q.trainable)==set_of_parameter_ids(all_current_factor_refs(state.q))
    after=train_step(state,gb,gradient_fixture.next_cursor,cfg.peak_lr,cfg); require after succeeded
    for path,a in after.q.sites:
        r=rows(old.sites[path].D); require any_nonzero(a.U[:,r:]) and equal(a.D[r:,:],new.sites[path].D[r:,:])
    probe_artifact=publish_endpoint(base,after,cfg,fixtures)
    checked=reopen_for_eval(base,probe_artifact)
    require equal_named_factors(checked.sites,after.q.sites)
    return new                              # discard the diagnostic copy; real training uses original dropout

compare_capacity(base,old_artifact,R,data,dev,heldout,recipes,cap,floor):
    require cap.unit==old_artifact.training_cost.unit
    candidates=[evaluation_entry(artifact=old_artifact)]
    for recipe in recipes:                        # predeclare same grid and late-stage tokens for the two continuations
        for arm in [continue_low,widen_high,fresh_high,full_baseline]:
            if arm==continue_low: q=writable_factor_copy(reopen_for_eval(base,old_artifact))
            if arm==widen_high: q=widen(base,old_artifact,R,2*R,recipe.seed,dev.fixed_raw_fixtures,recipe.labeled_gradient_fixture)
            if arm==fresh_high: q=build(base,lora,old_artifact.payload.keys(),R,2*R,recipe.seed)
            if arm==full_baseline: q=build(base,full,[],0,0,recipe.seed)
            P = unique_parameters_to_train_for_method(q); set_owned_parameter_gradient_flags(q,exactly=P)
            q.trainable=P
            prior=old_artifact if arm in [continue_low,widen_high] else None
            start=fresh_state(q,recipe.data_start[arm],recipe.seed,parent=prior)
            a=train_endpoint(start,recipe.horizon[arm],recipe.for_arm(arm),[])
            if a==failed: continue
            saved=registry.load_verified_artifact(a.id)
            require saved.training_cost.unit==cap.unit and saved.parent_ref==(prior.id if prior else None)
            candidates.append(evaluation_entry(artifact=saved))
    return frontier_and_choice(base,candidates,old_artifact.domain,dev,heldout,cap,floor)
```

If the old scale is 2 and the new scale is 1, doubling the old output columns exactly compensates the new multiplier. Fresh output columns start at zero; their matching random input rows provide a direction for the first output-column data gradients. The first data gradient to those new input rows is zero. At nonzero learning rate the inherited factors can update immediately. Keep target paths, dropout and data order aligned, including the continuation stream after the original exposure. Compare immediate fixture parity, identical continuation peak/warmup/duration and a separately budgeted rate sweep. The saved artifact carries both its stage cost and cumulative training cost with the parent content ID. A sequence costing 4, then 3, then 2 carries 7 at the first continuation and 9 at the second; diagnostic updates run on a separate copy and cannot enter a deployable lineage. Count the old training budget in both continuation arms; give the from-scratch high-rank and full arms comparable total exposure or report how much each consumed. A surviving advantage at equal source score, tokens and cost supports expansion for that task. The original version competes as an incumbent at its original cost. An exact score tie prefers the cheaper version. If no candidate, including the incumbent, meets the stated constraints, report that none qualifies and leave the serving choice unchanged.

For a model with very tight device memory, count persistent state first and then profile real shapes. With $P$ pretrained elements and $p$ added factor elements, the Appendix H assumptions give $16P$ bytes for full Adam and $12P$ for full Lion, against $2P+16p$ and $2P+12p$ with a frozen bfloat16 base. Ideal sharding divides these terms across devices; activations, temporary all-gathers, allocator behavior and padding remain. For a new comparison warm up both implementations at matched sequence length, actual micro/global batch, sharding, precision and accumulation. Synchronize devices around complete optimizer steps, count non-padding tokens across ranks over elapsed time, reset peak counters after warmup, and record the largest per-device peak. The paper's estimates cannot themselves establish a speed or memory saving for a particular runtime. [Appendices H–I](https://arxiv.org/pdf/2405.09673v2)

## Remaining gaps and review status

The paper provides useful matched endpoint tables, but lacks complete job manifests, seeds, exact formatting/masking, infrastructure failure policies, raw per-problem predictions, and the code that formed the diversity bins and spectral figures. The public weights have value for follow-up analysis, but their existence does not document the historical optimizer state required to resume a trajectory. No model was trained or benchmarked here. The independent reviewers examined the reconstruction, including the conditions of the proposed rank expansion. Sources
