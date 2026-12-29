# QLoRA: fine-tuning through a frozen four-bit language model

## When the method changes the decision

Quantized Low-Rank Adaptation (QLoRA) makes large pretrained models available for supervised fine-tuning when storing the frozen backbone is the binding memory cost. It stores selected weight matrices as four-bit indices, decodes them for higher-precision computation, and trains ordinary low-rank adapters through that backbone. Three choices have separate effects: the NormalFloat 4 (NF4) codebook sets the weight approximation, nested quantization compresses the block scales, and a paged optimizer can move optimizer state out of device memory under pressure. None reduces the number of tokens whose activations pass through the network. The authors report fine-tuning a 65-billion-parameter LLaMA on a single 48 GB GPU under their recipe. [Dettmers et al., NeurIPS 2023, §§3–5 and Appendix J](https://papers.nips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html)

Low-Rank Adaptation (LoRA) already separated frozen weights and trainable factors. Blockwise quantization and dynamic eight-bit coding had earlier uses in low-memory training. QLoRA combines a distribution-specific weight codebook, compression of its metadata and paged state with adapters spread through the transformer. The storage and compute formats may differ within one forward pass. Figure 1 shows the gradient path crossing the frozen base on its way to earlier adapters. Figure 8's memory bars separate model, gradients and optimizer state under the figure's batch and sequence assumptions. Counting only trainable parameters would miss the largest bar in that example. [Original LoRA](https://openreview.net/forum?id=nZeVKeeFYf9) · [Earlier eight-bit optimizers](https://arxiv.org/abs/2110.02861) · [Figures 1 and 8](https://papers.nips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html)

## Encode and decode the frozen weight

Inputs: a finite nonempty floating-point matrix $W\in\mathbb R^{o\times i}$ stored in output-major contiguous order. One first-level scale covers 64 consecutive scalar positions, including blocks crossing row boundaries. Figure 7 constructs normal quantiles, normalizes their endpoints and combines positive and negative ranges with one exact zero. Appendix H gives the fixed 16 representatives. The asymmetry matters: there are seven negative entries, zero and eight positive entries. Index 7 represents zero and code 0 represents $-1$. The following ordered values are shown to about eight significant digits. For an interoperable writer use the published binary32 table and threshold decisions in the pinned kernel. [Appendix H](https://papers.nips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html) · [Quantization/dequantization kernel](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0d344b70ba971b97675f7383cd5a1b3884181ebf/csrc/kernels.cu)

~~~text
C4 = [-1,-0.69619280,-0.52507305,-0.39491749,-0.28444138,-0.18477343,
      -0.09105004,0,0.07958030,0.16093020,0.24611230,0.33791524,
       0.44070983,0.56261700,0.72295684,1]

dynamic_scale_map():
    values = [0,1]
    for j in 0..6:
        boundaries = equally_spaced(0.1,1, count=2^j + 1)
        for neighboring a,b in boundaries:
            v = float32((a+b)/2 * 10^(j-6))
            values.extend([-v,v])
    return sort(values)  # 256 entries; use the writer's stored map on reload

encode(W, nested):
    require numel(W)>0 and all_finite(W,cast_float32(W)); W = cast_float32(W)
    # nearest_index uses the lowest table index of all minimum-distance entries
    flat = row_major_flatten(W); N = len(flat)
    for j, block in enumerate(contiguous_chunks(flat,64)):
        a[j] = max(abs(block))
        for t,w in enumerate(block):
            n[64*j+t] = 7 if a[j]==0 else nearest_index(C4,w/a[j])
    if N is odd: n.append(7)                       # deterministic unused nibble
    for k in 0..len(n)/2-1: byte[k] = 16*n[2*k] + n[2*k+1]
    require all_finite(a)
    if not nested: return (shape(W),N,byte,plain=float32(a),C4)
    C8 = dynamic_scale_map(); mu = mean_float32(a)
    require all_finite(mu,a-mu)
    for h, group in enumerate(contiguous_chunks(a-mu,256)):
        d[h] = max(abs(group))
        for t,v in enumerate(group):
            q[256*h+t] = index_of_zero(C8) if d[h]==0 else nearest_index(C8,v/d[h])
    require all_finite(d)
    state = (shape(W),N,byte,mu,float32(d),uint8(q),C8,C4)
    require all_finite(decode(state)); return state

decode(state):
    for k in 0..state.N-1:
        j = k // 64
        scale = state.plain[j] if plain else state.mu + state.d[j//256]*state.C8[state.q[j]]
        code = state.byte[k//2] >> 4 if k even else state.byte[k//2] & 15
        flat[k] = scale * state.C4[code]
    require all_finite(flat)
    return reshape_in_original_order(flat,state.shape)
~~~

Here nearest index minimizes absolute distance; on an exact tie choose the lower index in this portable format. The original nested implementation centers first-level absolute maxima by their tensor-wide mean, uses the dynamic blockwise eight-bit map on the residuals and saves the second-level scale plus the offset. It is not a generic IEEE eight-bit cast. Restore the **writer's** shape, dtype, quantization type, maps, block sizes and packing order rather than guessing from byte length. An all-zero block reconstructs zero with the explicit portable rule; a partly filled final byte does not add an output weight. For $[-2,0,2]$ in one block the bytes are hexadecimal 07 and F7, the sole scale is two, centered scales are all zero, and decoding returns three values. Reading the low nibble first changes the first result to zero. [Functional encoder and decoder](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0d344b70ba971b97675f7383cd5a1b3884181ebf/bitsandbytes/functional.py#L762-L899)

For full blocks, storing one 32-bit scale per 64 weights adds $32/64=0.5$ bits per weight. Two-level storage adds $8/64+32/(64\cdot256)\simeq0.127$ bits and saves about $0.373$. Per-tensor offsets, maps, tensor metadata, padding and unquantized layers still take memory. Figure 2 compares zero-shot accuracy across formats and model sizes. Table 2 gives mean language-model perplexity of 27.41 for NF4 with double quantization versus 31.07 for E2M1 Float4 across the listed families. Causal comparisons need matched base, block size, nested setting and evaluation precision. The quantiles describe a distributional design, not an optimal error guarantee for every normalized weight block. [§§3–4 and Appendix I](https://papers.nips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html)

## Train adapters through the decoded model

Inputs: frozen base state including embeddings, normalization, output head, vocabulary and tokenizer; one adapter per chosen projection. For a row input $X$, let $A\in\mathbb R^{r\times i}$ and $B\in\mathbb R^{o\times r}$, with scale $s=\alpha/r$. Keep the decoded base outside the optimizer. Its multiply still has a derivative with respect to $X$. The pinned bitsandbytes version dequantizes for the linear operation. Another backend may fuse decoding and multiplication. Decode work and scratch memory must be counted in both forward and backward. [Author model setup](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L248-L261) · [MatMul4Bit backward](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0d344b70ba971b97675f7383cd5a1b3884181ebf/bitsandbytes/autograd/_functions.py#L493-L550)

~~~text
for target in eligible_transformer_linear_projections_excluding_lm_head:
    frozen[target] = encode(original[target], nested=true)
    A[target] = trainable(kaiming_uniform(rank, input_width))
    B[target] = trainable(zeros(output_width,rank))
freeze_all_other_parameters()
linear(X,k,training):
    Wq = stop_gradient(cast_compute(decode(frozen[k])))
    require all_finite(Wq)
    U = inverted_dropout(X,p) if training else X
    Z = U @ A[k].T
    return X @ Wq.T + bias_or_zero(frozen_bias[k]) + s*(Z @ B[k].T)

pack(example):
    source = truncate(tokenize(BOS + example.source, add_special=false), source_limit)
    target = truncate(tokenize(example.target + EOS, add_special=false), target_limit)
    ids = source + target
    labels = (source if train_on_source else repeat(IGNORE,len(source))) + target
    return ids, labels, [true]*len(ids)

while training_budget_remains and training_stream.has_next:
    # Portable safety mode; expensive host I/O is additional to the historical recipe.
    flush_and_atomically_replace_prebatch_snapshot(all_job_state_including_cursor_and_rng)
    logical_batch = training_stream.next()
    build rows with pack; right_pad(ids=PAD,labels=IGNORE,attention=false)
    count = global_count(labels[:,1:] != IGNORE)
    if count == 0: continue
    clear_gradients()
    for microbatch in logical_batch:
        logits = causal_model(microbatch.ids, attention=microbatch.attention, layers=linear, training=true)
        mask = microbatch.labels[:,1:] != IGNORE
        numerator = sum(cross_entropy(logits[:,:-1][mask],microbatch.labels[:,1:][mask]))
        backward(numerator / count)
    grads = sum_gradients_across_workers(); unscale_if_needed(grads)
    if nonfinite(grads): discard_gradients(); continue
    clip_global_norm(grads,clip_limit)
    paged_adamw_step(all_adapter_parameter_tensors,grads); advance_successful_step_and_schedule()
save(base_revision,quantizer_identity,packed_base_or_exact_reference,tokenizer,
     target_identities,A,B,alpha,rank,dropout,unquantized_state)
~~~

For a target token at packed position two, the supervised logit is at position one. Padding, source and deliberately ignored labels contribute zero loss. The portable global token mean gives a three-token example three times as much weight as a one-token example; averaging one loss per microbatch changes the objective for unequal lengths. The historical training script uses a framework trainer and its own reduction conventions. It tokenizes source and target separately; truncation can remove a nominal end token. For OpenAssistant (OASST1) the authors follow the top-ranked reply at every level of the conversation tree, yielding 9,846 examples. The script supplies an empty source and puts the selected conversation into the target. As a result, response-only masking in that collator still supervises user turns inside that target. For ordinary instruction/answer pairs it can exclude the prompt. [§5 and Table 9](https://papers.nips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html) · [Formatting and collator](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L448-L495)

With dropout off, upstream derivative $G$ gives $\partial L/\partial X=G\hat W+s(GB)A$, where $\hat W$ is the decoded base. At initialization $B=0$ gives zero adapter output and zero task gradient to $A$, but $B$ can move and earlier layers still receive $G\hat W$. The starting function matches the quantized model. For a single row with scale two, a normalized weight of $0.5$ maps to approximately $0.4407$, just below the decision boundary at about $0.50166$; the output on that coordinate therefore differs from the full-precision model. Freezing the *output activation* would cut the wrong gradient path.

### Page optimizer state at the update boundary

The 65B launcher uses 32-bit paged AdamW. NVIDIA unified memory supplies the migration. The pinned allocator uses managed buffers for tensors with at least 100,000 parameter elements and ordinary device buffers below that threshold. Eviction depends on runtime pressure, bus bandwidth and device support. Moving all backbone weights or all gradients to the CPU on every step would change the design. [Pinned optimizer](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0d344b70ba971b97675f7383cd5a1b3884181ebf/bitsandbytes/optim/optimizer.py#L245-L324) · [65B launcher](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/scripts/finetune_guanaco_65b.sh)

~~~text
paged_adamw_step(trainable, grads):
    # Portable recovery uses the caller's durable completed-step snapshot.
    # Concrete conservative implementation: write all adapter tensors, moments, step clocks,
    # sampler, scaler and RNG to a temporary host checkpoint; flush then atomically rename.
    # The saved cursor must refer to a completed step, before consuming the next logical batch.
    recovery = latest_verified_complete_prebatch_checkpoint(); require readable(recovery)
    for p in trainable with a gradient:
        if first_update(p):
            allocate_zero_first_and_second_moments(p, fp32,
                managed = paging_enabled and numel(p)>=100000)
            state[p].t = 0
        if state[p].managed: prefetch_both_moments_to_compute_device(p)
        wait_for_prefetch_dependency()
        t = state[p].t + 1; g = grads[p]
        m = beta1*state[p].m + (1-beta1)*g
        v = beta2*state[p].v + (1-beta2)*square(g)
        u = (m/(1-beta1^t)) / (sqrt(v/(1-beta2^t))+epsilon)
        p_new = (p - lr*u)*(1-lr*weight_decay)  # pinned kernel, zero decay in launcher
        if not finite(cast_param_dtype(p_new),m,v):
            synchronize_pending_writes(); restore_all_state(recovery); stop_with_error()
        write(p,p_new); write(state[p],m,v,t)
    synchronize_pending_pages_before_checkpoint_or_next_use()
~~~

Paging changes residency and latency while logical optimizer state survives. A failure after a partial update requires restoring **all** adapter tensors, moments and persistent step state from the same completed update. A resumable job also needs its optimizer, mixed-precision scaler when applicable, successful-step count, scheduler, sampler and random state. The author's adapter save callback by itself does not establish an exact continuation. Report peak allocated and reserved device memory over backward and update, host memory, page traffic, sequence lengths, validation and generation cache costs, tokens per second and time to finish the same training budget. Crossing a PCIe bottleneck can make a technically fitting run unattractive.

## Produce predictions and assess the comparison

~~~text
restore exact packed base, frozen high-precision components and matching tokenizer
attach A,B to their original named sites using saved scale; disable dropout
for prompt_id, prefix in requests:
    out = []
    while len(out) < max_new and len(prefix)+len(out) < context_limit:
        logits = model(prefix + out, training=false)[last_real_position]
        token = lowest_id_argmax(logits)   # portable deterministic serving choice
        if token == EOS: break
        out.append(token)
    emit(prompt_id, decode_tokens(out))

for id,subject,prompt,gold in five_shot_questions:
    require one distinct token per contextualized choice A,B,C,D
    v = model(prompt,training=false)[last_real_position, choice_token_ids]
    correct[subject].append(lowest_index_argmax(v)==gold)
return mean(mean(items) for items in correct.values() if items are nonempty)
~~~

The Massive Multitask Language Understanding (MMLU) callback reads the logit *before* the first answer position and compares the four answer tokens; the global score averages subject accuracies. One perfect one-item subject and one entirely wrong nine-item subject give $0.5$, while pooling questions gives $0.1$. Check tokenization in context before using the same rule with a new tokenizer. For multi-token choices a different evaluator must score whole completions. The Guanaco chat experiments also use generated answers and model or human judges. The often quoted 99.3% is a relative GPT-4 rating against ChatGPT on the Vicuna benchmark, not a fraction of questions answered correctly. Appendix E examines ordering and judge disagreement. Figure 6 contains the human comparison form. [Tables 3–6 and Appendix E](https://papers.nips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html) · [MMLU callback](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L740-L779)

### Reconstruct the two-order chat rating

The study used nucleus sampling with $p=0.9$ and temperature $0.7$ for its chat evaluations. To sample one token, divide the current logits by the temperature, apply softmax, sort probabilities decreasingly, retain the shortest prefix with cumulative mass at least $0.9$, renormalize and sample with a saved random stream. Continue to EOS or the length limit. Reuse the **same generated answers** for both judge orders. The deterministic decoder above answers a different deployment question.

Inputs: 80 Vicuna question IDs, a candidate and reference response ID per question, numeric GPT-4 ratings out of ten for the same answers in both display orders. A ratio of aggregate scores reproduces each point estimate when the two answers are identified by their contents. The reported confidence-interval procedure remains unverified.

~~~text
for order in [candidate_first, reference_first]:
    candidate_total = reference_total = 0
    require exactly one matched numeric judgment per question in this order
    for id in fixed_question_ids:
        j = numeric_judgment[id, order]
        require j.displayed_answer_ids == expected_id_order(candidate_id[id], reference_id[id], order)
        # Classify by IDs in the stored slots; infer no positions from the filename.
        score_by_id = zip_as_dict(j.displayed_answer_ids,j.numeric_scores)
        require valid_positive_scores_out_of_ten(score_by_id)
        candidate_total += score_by_id[candidate_id[id]]
        reference_total += score_by_id[reference_id[id]]
    ratio[order] = 100 * candidate_total / reference_total
return mean(ratio), ratio
~~~

Table 4 gives 96.7% with the reference first and 101.9% with the candidate first, for a mean of 99.3% and reported 95% interval of ±4.4 percentage points. The released rating files allow a stronger check than reading the table alone. All 80 question IDs matched, with answer IDs reversed in all 80 cases. The filenames suggest the opposite order from the records. All 80 reference IDs matched the released GPT-3.5 answers. Independently, deriving IDs from the 80 truncated Guanaco answers matched their slots in both orders. With the reference first the candidate/reference totals are $664/687$, or 96.65%. With the candidate first they are $681/668$, or 101.95%. Their mean, 99.299%, reproduces the published 99.3%. We verified the point estimates by aggregating saved judgments. Reproducing the ±4.4 interval would require the historical interval procedure. [Reference answer IDs](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/eval/generations/vicuna/answer_gpt35.jsonl) [Released ratings](https://github.com/artidoro/qlora/tree/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/eval/ratings-gpt4/vicuna/relative-gpt-3.5) · [Table 4 and Appendix E](https://papers.nips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html)

For the paper's relative Elo experiment, a judged match between two labeled model responses is one observation. The challenger score is one for a win, one half for a tie and zero for a loss. Both updates use their *old* ratings. Table 4 instead uses the judges’ numerical scores for responses presented in both orders; retain which score belongs to which model before computing its relative percentage. Three-class win/loss/tie judgments feed Elo. [Author evaluation guide](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/eval/EVAL_README.md) Keep the question, displayed order and corresponding model IDs together when assigning the winner. For instance equally rated models starting at 1,000 with $K=32$ become 1,016 and 984 after a decisive match.

~~~text
select one benchmark and one judge population; require unique match IDs
for trial in range(10000):
    R = dictionary(all_models, initial=1000)
    # Portable order-sensitivity analysis: shuffle the fixed labeled set without replacement.
    for match in seeded_permutation(judged_matches, trial):
        a,b = match.first_model_id,match.second_model_id
        result = {first_wins:1, tie:0.5, second_wins:0}[match.displayed_outcome]
        expected = 1/(1+10^((R[b]-R[a])/400))
        change = 32*(result-expected)
        R[a],R[b] = R[a]+change, R[b]-change
    save_final_ratings(trial,R)
for id in all_models:
    emit(id, mean(ratings[:,id]), quantile(ratings[:,id],0.025), quantile(ratings[:,id],0.975))
~~~

These percentiles quantify sensitivity to match order in the portable version. They are not intervals for generalization to new questions. Fix the sampling policy and match count when comparing ratings. The paper randomizes comparisons over 10,000 seeds; an identical resampling protocol and the same labels are required to claim reproduction. Rating comparisons also depend on model set, data and evaluation prompt. Figures 4–5 compare rank and *which modules* receive adapters on Alpaca. A weak effect of rank when adapting all layers is not a general statement about necessary rank. Compare base quantization alone, floating-point LoRA with the same targets, NF4 without nested scales, and QLoRA using the same supervised examples. Full-model tuning is an additional control, available only in part of the study. [§§4–5 and Appendices C–E](https://papers.nips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html)

## Adapt the recipe or reject it

The 65B author launcher sets rank 64, $\alpha=16$, dropout 0.05, rate $10^{-4}$, a constant scheduler setting, 16 accumulation steps, one example per device, checkpointing and 1,875 steps. It also passes a warmup ratio of 0.03; check whether the selected constant scheduler consumes it before assuming a ramp. Appendix D reports 0.1 dropout for smaller models. Preserve the base revision, training mask, effective tokens per update and targets before changing rank. When increasing rank, either keep $s=\alpha/r$ fixed or treat a change of $s$ as a separate intervention. Compare gradient norms, answer loss, generated task performance and retention under an unchanged recipe, then under equal peak-rate and duration search. A short context with adequate parameter memory may gain little from paging. Long-context adaptation may still be limited by activations despite four-bit weights. [Appendix D](https://papers.nips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html) · [Launcher](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/scripts/finetune_guanaco_65b.sh)

For a vision-language projection or a domain classifier the mapping still needs frozen weights, the same input preprocessing, trainable projections and a labeled task. A domain-specific head can be kept in higher precision and trained explicitly. Count it in the checkpoint and optimizer. Quantizing already tied embeddings and output heads separately, or applying this setup to an inference-only black-box API, violates the proposed conversion contract. For deployment one can keep the split quantized/floating paths or form $M=\hat W+sBA$ in a separate dense copy. Requantizing $M$ incurs a second approximation. Compare pre- and post-export logits and chosen outputs at deployment precision; the adapter-only file cannot be applied safely to a different decoded base.

**When quantization error dominates the first update**, compare a residual-initialized adapter with the ordinary zero-output one. A one-pass proposal takes the top singular directions of $W-\hat W$ on those projections, requiring the original floating-point weights during conversion. This is related to LoftQ, which jointly chooses a quantized base and low-rank factors and can iterate. Keep the decoded base fixed for the one-pass comparison. [LoftQ](https://arxiv.org/abs/2310.08659) · [Related PiSSA conversion](pissa-2024-principal-singular-adaptation.md)

~~~text
for target in original_targets:
    require s>0 and 0<r<=min(shape(W[target]))
    Wq = decode(packed[target]); residual = float32(W[target])-Wq
    require all_finite(residual); U,v,Vt = truncated_svd(residual,r)
    A[target] = sqrt(v/s)[:,none] * Vt
    B[target] = U * sqrt(v/s)[none,:]
    for k with v[k] == 0:
        A[target][k,:] = kaiming_uniform_row(input_width)
        B[target][:,k] = 0
    install adapter on the same frozen Wq with scale s>0
reset adapter optimizer slots; evaluate dropout-off logits and validation loss before training
return initialized_model
~~~

This minimizes the Frobenius residual at that rank for the fixed decoded base in exact arithmetic. It does not in general preserve either previous output. Both nonzero factors can receive task gradients on the first step. If a retained singular value is zero, both its factors start at zero and the slot cannot learn through their product: initialize one side of that slot with a random vector and leave the other zero to preserve the output while opening a gradient path. Compare this initialization and ordinary QLoRA at equal rank, target coverage, training and tuning budget; reject it if lower matrix error fails to improve or retain held-out task quality. A full-precision checkpoint, factorization workspace and additional conversion time are practical dependencies. This document reports source inspection and analytical checks; hardware speed, memory and task outcomes were not replicated.

Source and figure record
