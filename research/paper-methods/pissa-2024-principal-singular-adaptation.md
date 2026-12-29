# PiSSA: training the leading singular components of pretrained weights

Fanxu Meng, Zhaohui Wang and Muhan Zhang, *Principal Singular Values and Singular Vectors Adaptation of Large Language Models*, NeurIPS 2024. This study uses the supplied 34-page arXiv v4, revised April 9, 2025. The proceedings PDF has 35 pages. The online arXiv abstract and the authors' README give different counts or headline scores from the supplied PDF. Numerical comparisons below identify the PDF table or figure. Source and version record

## Conclusion and scope

PiSSA changes which part of a pretrained matrix receives the first update. Put its strongest rank-$r$ component in a trainable two-matrix branch and subtract exactly that component from the frozen weight. The two paths still give the pretrained linear map at initialization in exact arithmetic. Both factors can then learn on the first supervised batch. After training, the difference between the final and initial products can have rank as high as $2r$. This difference matters when shipping an adapter for an unchanged base model. [Paper, §§3–4 and Appendix C](https://arxiv.org/pdf/2404.02948v4)

The paper's strongest evidence concerns instruction tuning under its published recipe. Table 2 reports 53.22% GSM8K accuracy for PiSSA on LLaMA 2-7B, versus 42.85% for Gaussian-initialized low-rank adaptation (LoRA) and 43.23% for Kaiming-initialized LoRA. On a second group's one-epoch, rank-128 experiment using the same 100K math dataset, changing the training recipe reversed the order of principal- and minor-component adaptation. Compare the candidates at the same training budget and give each a learning-rate search before choosing one. [PiSSA, Table 2](https://arxiv.org/pdf/2404.02948v4) · [MiLoRA, §5.5 and Table 9](https://arxiv.org/html/2406.09044v3)

Quantized PiSSA (QPiSSA) protects an explicit high-precision low-rank component and quantizes the remainder. For LLaMA 2-7B, rank 128, one split reduced the reported average initial quantization error by 10.7% against direct quantization. Five alternating refinements reduced it by 19.4%. These are relative reductions in a weight-matrix error, measured before training. Neither number predicts the change in answer accuracy. [Paper, Table 8](https://arxiv.org/pdf/2404.02948v4)

## What changes in a linear layer

Use stored weights $W_0\in\mathbb R^{o\times i}$, an output width $o$ and input width $i$. A batch of input rows $X$ produces $XW_0^\top+b$. The paper writes row-oriented $XW$ and calls the two factors $A,B$ in input-to-output order. Below, $D$ is the down projection of shape $r\times i$ (PEFT's lora_A) and $U$ the up projection of shape $o\times r$ (lora_B). Use $s=\alpha/r>0$ and an unchanged bias. With singular triplets $W_0=P\operatorname{diag}(\sigma) V^\top$ in descending order, set

$$
U_0=P_{:,1:r}\operatorname{diag}\sqrt{\sigma_{1:r}/s},\qquad
D_0=\operatorname{diag}\sqrt{\sigma_{1:r}/s}\ V_{:,1:r}^\top,\qquad
R=W_0-sU_0D_0.
$$

Then $W_{\rm eff}=R+sUD$ and $R+sU_0D_0=W_0$. The paper's generation experiments choose $\alpha=r$, so $s=1$. Keeping $s$ explicit prevents double scaling when $\alpha$ differs. The subtraction also works for an approximate product. Exact leading singular vectors minimize the rank-$r$ reconstruction error in Frobenius norm, whereas approximate factors can leave some large directions in the residual. Both constructions reconstruct the original sum before quantization and storage rounding. Within tied singular values, bases and signs can vary. Save the actual factor tensors and residual. Disabling an unconverted PiSSA branch exposes $R$. [Paper, Eqs. 2–5](https://arxiv.org/pdf/2404.02948v4) · [PEFT initialization](https://github.com/huggingface/peft/blob/de88c703065fdd3a05521da1054c0463d16ea33c/src/peft/tuners/lora/layer.py)

Let $G=\partial L/\partial W_{\rm eff}$ in stored orientation. The chain rule gives $g_U=sGD^\top$, $g_D=sU^\top G$. If LoRA starts with random $D$ and zero $U$, $g_D=0$ and $g_U$ still depends on the task gradient. In PiSSA both can be nonzero, depending on the projections of $G$. With simultaneous ordinary gradient descent at rate $\eta$, the first-order effective update is

$$
\delta W=-\eta s^2(GD^\top D+UU^\top G)+O(\eta^2).
$$

It weights directions according to the factor Gram matrices. It need not align with full fine-tuning, and AdamW's per-coordinate moments change this expression. No orthogonality constraint keeps learned factors in their original subspaces. A zero singular slot initializes both its own up column and down row to zero and therefore keeps both factor gradients at zero under the stated optimizer. A simple counterexample uses $W_0=\operatorname{diag}(4,1)$, $r=s=1$ and $G=e_2 e_2^\top$. Both PiSSA factor gradients vanish although a full update can learn. With $G=e_2e_1^\top$, the up factor immediately moves outside the initial output subspace. Large singular values describe how strongly the pretrained layer maps inputs. Task relevance additionally depends on inputs and supervision. [Paper, Table 1 and Appendix M](https://arxiv.org/pdf/2404.02948v4)

The inherited operations are LoRA's factorized linear branch, backpropagation through a frozen backbone, and merge at inference. The contribution is the weight-based initialization with an offset, its use before quantization, and the experiments. LoftQ starts by quantizing the original weight and fitting its error. LoRA-GA chooses directions from a supervised weight gradient. PiSSA can build its split offline with no task examples. These alternatives have different information requirements. [LoRA](https://arxiv.org/abs/2106.09685) · [LoftQ, §3.2](https://arxiv.org/html/2310.08659v4) · [LoRA-GA, Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/62c4718cc334f6a0a62fb81c4a2095a1-Paper-Conference.pdf)

## Build the trainable and frozen parts

Inputs are one finite, unquantized floating-point matrix in output-by-input layout, integer rank between 1 and its smaller dimension, positive scale, and a solver. A stored input-by-output weight must be transposed on entry and transposed back on export. A thin QR returns an orthonormal basis and a rectangular coefficient matrix when needed. The portable randomized range finder uses $q=r$ columns to match the pinned library's requested subspace size. Its random numbers and factor signs can differ from the library. A seeded generator belongs to each (trial, site, refinement) tuple. All products used for splitting are at least float32.

~~~text
triplets(M, r, solver, rng):
    require 1 <= r <= min(M.shape) and all_finite(M)
    if solver == exact:
        P, sig, Vt = economy_svd(M)                 # singular values descending
    else:
        k = solver.subspace_iterations; require k is a nonnegative integer
        omega = independent_standard_normals(M.columns, r, rng)
        Q, _ = thin_QR(M @ omega)
        repeat k times:
            Z, _ = thin_QR(transpose(M) @ Q)
            Q, _ = thin_QR(M @ Z)
        H, sig, Vt = economy_svd(transpose(Q) @ M)
        P = Q @ H
    return P[:, :r], sig[:r], Vt[:r, :]

split_factors(M, r, scale, solver, rng):
    P, sig, Vt = triplets(M, r, solver, rng)
    root = sqrt(sig / scale)
    return P * root[None, :], root[:, None] * Vt

new_site(W0, cfg, path):
    W = as_float32_copy(W0.in_output_by_input_layout())
    r = cfg.rank[path]; require integer(r) and 1 <= r <= min(W.shape)
    s = cfg.alpha[path] / r; require finite(s) and s > 0 and cfg.branch_dropout == 0
    if cfg.method in {lora, qlora}:
        D = draw_random_down(r, W.columns, cfg.down_init, rng(cfg.seed,path,0))
        U = zeros(W.rows, r)
        F = W if cfg.method == lora else pack_NF4(W, cfg.codec)
    elif cfg.method == pissa:
        U, D = split_factors(W, r, s, cfg.solver, rng(cfg.seed,path,0))
        F = cast_to_frozen_dtype(W - s * (U @ D), cfg)
    elif cfg.method == qpissa:
        require cfg.refinements >= 1
        target = W
        for t in 1..cfg.refinements:
            U, D = split_factors(target, r, s, cfg.solver, rng(cfg.seed,path,t))
            F = pack_NF4(W - s * (U @ D), cfg.codec)
            target = W - unpack(F)
    elif cfg.method == loftq:
        require cfg.refinements >= 1
        branch = zeros_like(W)
        for t in 1..cfg.refinements:
            F = pack_NF4(W - branch, cfg.codec)
            U, D = split_factors(W - unpack(F), r, s, cfg.solver, rng(cfg.seed,path,t))
            branch = s * (U @ D)
    else: fail unknown method
    return site(frozen=F, U=trainable_copy(U), D=trainable_copy(D), scale=s,
                initU=immutable_copy(U), initD=immutable_copy(D), layout=W0.layout)
~~~

For the random control, a portable Gaussian down factor has independent entries of standard deviation $1/r$ (PEFT's gaussian setting). The Kaiming-uniform default for this linear layer has bounds $\pm 1/\sqrt i$. Both controls have a zero product. On float32, unquantized $W_0=\operatorname{diag}(9,1)$, $r=1$, $s=4$, a valid split is $U_0=(1.5,0)^\top$, $D_0=(1.5,0)$ and $R=\operatorname{diag}(0,1)$. Input $(1,2)$ yields $(9,2)$ before training. Subtracting an unscaled product would produce $(15.75,2)$. Dropout on the input of a nonzero branch also breaks per-example training-time reconstruction, even though evaluation disables it. [PEFT 0.14.0, reset_lora_parameters and pissa_init](https://github.com/huggingface/peft/blob/de88c703065fdd3a05521da1054c0463d16ea33c/src/peft/tuners/lora/layer.py)

### Which quantity is quantized

Here pack_NF4 denotes a fixed blockwise NormalFloat 4-bit codec. Flatten a matrix in the agreed layout, split it into the backend's blocks, scale each block by its absolute maximum, map each normalized entry to the nearest codebook value and retain the four-bit codes and scales. Zero blocks decode to zero. Pin the codebook, block layout/size, tie rule, statistic compression and compute dtype to the runtime, and preserve its full packed state. Use its reference pack/unpack and quantized matmul when comparing runs. Other eligible backbone modules may also be quantized by a loader. Record their concrete inventory and give all quantized controls that same treatment. Embeddings, normalization and output heads require the architecture-specific policy. [QLoRA, §3](https://arxiv.org/abs/2305.14314) · [Conference supplement](https://proceedings.neurips.cc/paper_files/paper/2024/file/db36f4d603cc9e3a2a5e10b93e6428f2-Supplemental-Conference.zip)

QPiSSA's first fit targets $W_0$. On the second round it targets $W_0-\mathrm{dequant}(F_1)$, and the new frozen codes encode $W_0-sU_2D_2$. Both factors and codes come from that same round. LoftQ instead starts with a zero branch and fits $W_0-\mathrm{dequant}(Q(W_0))$ on its first round. These are alternating *initialization* rounds using a Frobenius approximation. They are separate from randomized SVD subspace iterations and gradient-based training steps. The printed Algorithm 1 starts indexing from 0 then refers to a missing $A_1$ and an older product. The venue supplement and public pissa_quant both resolve the order. Their saved residual is a dequantized floating tensor, subsequently loaded with a quantization configuration. The public initializer disables statistic compression, while the later train script defaults to double quantization. Do not silently presume that this second encoding yields identical codes. The pseudocode persists the actual pack used by training. [Appendix E](https://arxiv.org/pdf/2404.02948v4) · [Public initializer](https://github.com/MuLabPKU/PiSSA/blob/a6e4c9c1d8bc1b73c0fd2f524be8e00e26043395/utils/init_qpissa.py)

Inputs are matching original weights and freshly initialized sites, grouped by projection type. The example aggregator averages defined per-matrix percentages within type and the seven type means equally. Table 4 specifies seven columns and their mean; the authors' within-type weighting script was unavailable. The nuclear norm is the sum of all singular values, including the tail.

~~~text
initial_error(W0, sites, codec):
    ratios = dictionary_of_lists(); raw = []
    for path, site in sites:
        W = float64(W0[path].in_output_by_input_layout())
        Q0 = unpack(pack_NF4(as_float32(W), codec))
        reference = sum(singular_values(W - float64(Q0)))
        F = unpack_if_packed(site.frozen)
        E = W - (float64(F) + site.scale * float64(site.initU) @ float64(site.initD))
        absolute = sum(singular_values(E))
        value = undefined if reference == 0 else 100 * (1 - absolute / reference)
        raw.append((path, reference, absolute, value))
        if defined(value): ratios[projection_type(path)].append(value)
    per_type = {t: mean(ratios[t]) if nonempty(ratios[t]) else undefined
                for t in declared_target_types}
    avg = mean(per_type.values()) if all_defined(per_type) else undefined
    return raw, per_type, avg
~~~

In real arithmetic the single-pass error against the original base equals $\lVert R-\mathrm{dequant}(Q(R))\rVert_*$, whereas QLoRA starts with $\lVert W_0-\mathrm{dequant}(Q(W_0))\rVert_*$. Removing leading components lowers the residual's Frobenius energy. The codec uses local block ranges, so this does not guarantee a smaller quantization error for every matrix, nor a lower prediction loss. For a matrix directly representable by the codec the percentage reduction is undefined. For a diagnostic with direct-error singular values $3,1$ and candidate-error singular values $2,1$, the relative reduction is 25%, independent of the training loss. Computing a full nuclear norm can cost substantially more than the randomized initializer. [Paper, Eqs. 6–8 and Appendix H](https://arxiv.org/pdf/2404.02948v4)

## From a supervised batch to a saved model

The worked implementation is for decoder-only math instruction tuning. It preserves the named pretrained model's embeddings, rotary positions, causal attention, grouped key/value heads, gated feed-forward layers, normalization, residual paths, output head and tied tensors where present. Only the called weights at the seven listed projection sites in each dense LLaMA-style block are replaced. An expert model requires explicit routing and an inventory of executed expert projections before using this implementation. For models with shared or fused target weights, split the actual physical weight and preserve its aliasing, or reject that architecture. The public reference examples use separate projections. [Author training examples](https://github.com/MuLabPKU/PiSSA/tree/a6e4c9c1d8bc1b73c0fd2f524be8e00e26043395/scripts)

Inputs are an immutable pretrained model and tokenizer, a list of fully qualified target paths, and a configuration specifying method, dtypes, codec, rank, scale and numeric tolerances. A model view owns its task state. The native forward calls the supplied projection function on the actual module path and input each time it would invoke that module. Unpacked frozen weights are constants with respect to parameters. Their multiplication remains differentiable with respect to the input. For full tuning use an independent, wholly trainable floating copy of the same model. The base control is an independent read-only view of the original.

~~~text
build(base, cfg):
    require cfg.method != base_only or cfg.preserves_original_host_and_precision
    M = own_copy_of_host(base, cfg.precision_and_untargeted_codec_policy)
    M.sites = {}; M.tokenizer = base.tokenizer; M.cfg = immutable_copy(cfg)
    M.base_digest = base.digest; M.context_limit = base.context_limit
    M.serving_config = immutable_copy(base.serving_config_with(cfg.precision_and_untargeted_codec_policy))
    set_all_parameter_flags(M.host, cfg.method == full)
    if cfg.method in {base_only, full}: return M
    require cfg.paths equal the declared existing, distinct layer weight paths
    require every target is a supported untied rank-two projection with known layout
    for p in cfg.paths:
        z = new_site(base.weight[p], cfg, p)              # read original float weights
        M.sites[p] = register_site(M.host, p, z)          # replace original kernel, keep bias once
    require trainable_parameter_objects(M) == union_of_all_registered_U_and_D(M)
    return M

logits(M, ids, mask):
    def project(path, X):
        if path not in M.sites: return M.host.native_affine(path, X)
        z = M.sites[path]
        main = frozen_linear(X, z.frozen, bias=M.host.bias[path])
        low = cast(X, z.D.dtype) @ transpose(z.D)
        return main + cast(z.scale * (low @ transpose(z.U)), main.dtype)
    return M.host.native_forward(ids, attention_mask=mask, projection=project).logits

example(record, tokenizer, limit):
    prefix = alpaca_instruction_response_prefix(record.instruction)
    # Portable boundary policy: tokenize the two segments without auto-BOS/EOS.
    p = tokenizer.encode_no_special_tokens(prefix)
    a = tokenizer.encode_no_special_tokens(record.output + newline) + [tokenizer.eos_id]
    leading = tokenizer.configured_single_BOS_sequence()   # zero or one token
    ids = (leading + p + a)[:limit]
    prompt_count = min(length(leading)+length(p),length(ids))
    labels = [IGNORE]*prompt_count + ids[prompt_count:]
    return Example(id=record.id, ids=ids, labels=labels)

batch_loss(M, records):
    rows = [example(rec, M.tokenizer, M.cfg.train_limit) for rec in records]
    ids = right_pad(rows.ids, M.tokenizer.pad_id)
    mask = positions_less_than_real_lengths(rows.ids)
    y = right_pad(rows.labels, IGNORE)
    h = logits(M, ids, mask)
    keep = (y[:,1:] != IGNORE) and mask[:,1:] and mask[:,:-1]
    J = sum_over_kept_positions(negative_log_softmax_at(h[:,:-1,:], y[:,1:]), keep)
    return J, count(keep)              # gather only kept targets; IGNORE is never an index

fit(base, cfg, train_rows, restart=None):
    if restart exists:
        M, opt, schedule, cursor, rng_state = restore_complete_training_state(restart)
        verify_source_config_optimizer_and_order(restart, base, cfg, train_rows)
        bind_optimizer_to_current_trainable_objects(opt, M); restore_rng(rng_state)
    else:
        M = build(base, cfg); require nonempty(trainable_parameter_objects(M))
        opt = AdamW(trainable_parameter_objects(M), cfg.betas, cfg.epsilon, cfg.decay)
        schedule = warmup_then_decay(cfg.peak_lr, cfg.warmup, cfg.duration, cfg.decay_curve)
        cursor = start_of_seeded_epoch_order(train_rows, cfg.seed)
    while cursor.has_examples_within_duration:
        group, next_cursor = cursor.peek_effective_batch()
        # Each worker gets its share of this global batch and pads real rows by length.
        local_rows = group.rows_assigned_to_this_worker
        n_local = sum(count_not_IGNORE(example(x,M.tokenizer,cfg.train_limit).labels[1:])
                      for x in local_rows)
        n = workers.sum(n_local)
        if n == 0: cursor = next_cursor; continue
        M.train(); opt.zero_grad(); temporarily_disable_automatic_gradient_allreduce()
        for shard in microbatches(local_rows):
            J, count_shard = batch_loss(M, shard)
            if count_shard > 0: backward(J)                # sum on this worker only
        for param in common_order(trainable_parameter_objects(M)):
            param.grad = workers.sum(local_grad_or_zeros_like(param)) / n
        if any_worker_reports_nonfinite_loss_or_gradients(): return failed_trial
        opt.step(rate=schedule.current)
        if any_worker_reports_nonfinite_parameters_or_moments(): return failed_trial
        schedule.advance(); cursor = next_cursor
        if checkpoint_due: save_atomically(M, opt, schedule, cursor, rng_now(), cfg, base.digest)
    require at_least_one_positive_rate_update and completed_planned_exposure
    M.eval(); return M
~~~

The portable loop uses a single global count of supervised next-token labels across accumulated microbatches. With distributed execution, sum the local gradients/counts consistently, correcting for any framework averaging. A batch where individual shards have one and three targets gives their losses weights $1/4$ and $3/4$ when computed from shard means. The release tokenizes the concatenated text and estimates the prompt length by tokenizing the prefix alone. Automatic special tokens or a token spanning the join can hide an answer token. The portable path encodes the two segments separately and supplies special tokens only once. This can change tokenization at the join. For an exact release replay, retain the original preprocessing and compare representative encoded rows and masks with this path. The length-based padding mask here preserves real end-of-sequence tokens when padding shares their ID. Some public scripts compare token IDs to the pad ID instead. The source uses a fixed Alpaca-style instruction header and response marker, the later release appends a newline before the end token and the venue example does not. Treat these as distinct recipes. A restart restores the exact residual or packed bits, factors, original factors, optimizer moments and data position as one unit. A standalone task adapter cannot resume a training trajectory by itself. [Released preprocessing and training](https://github.com/MuLabPKU/PiSSA/blob/a6e4c9c1d8bc1b73c0fd2f524be8e00e26043395/train.py) · [Venue scripts](https://proceedings.neurips.cc/paper_files/paper/2024/file/db36f4d603cc9e3a2a5e10b93e6428f2-Supplemental-Conference.zip)

### Read predictions and choose an endpoint

Inputs include one immutable evaluation policy binding tokenizer fingerprint (including special-token handling), stop IDs, context size, positive maximum new tokens, greedy decoding and the parser version. The development and final test manifests fix problem IDs, raw prompt bytes and gold answers before evaluating candidates. Other inputs are distinct held-out problem IDs, the stored benchmark prompt bytes, expected answer and problem type. The release generates from each stored evaluation instruction directly; the Alpaca wrapper above applies to training. For deployment supply the appropriate pinned prompt template and tokenizer explicitly. The following worked scoring path is for GSM8K. Pinned MATH string normalization, code generation and chat judging have separate protocols. The caller compares finite, completed runs on disjoint development problems and evaluates a fixed winner once on the test set. This is a proposed choice procedure. The author math launch runs its final endpoint without a development-set selector.

~~~text
greedy(M, raw_prompt, max_new):
    M.eval(); ids = M.tokenizer.encode(raw_prompt, pinned_special_token_policy)
    require 0 < length(ids) and 1 <= max_new and length(ids)+max_new <= M.context_limit
    emitted = []
    repeat max_new times:
        scores = logits(M, [ids], all_true_mask(1, length(ids)))[0,-1,:]
        require all_finite(scores)
        token = lowest_id_maximizer(scores)
        emitted.append(token); ids.append(token)
        if token in M.tokenizer.stop_ids: break
    return Generation(token_ids=emitted, text=M.tokenizer.decode(emitted, skip_special_tokens=True))

gsm_hit(text, gold):
    marker = "The answer is: "
    if marker absent from text: return false
    tail = text.after_last(marker).strip()
    m = first_regex_match(tail, pattern=r"[-+]?\d*[.,/]?\d+")
    if absent(m): return false
    a = remove_commas(m)
    if slash in a:
        num, den = split(a, slash)
        if den == "0": v = parse_finite_float_or_invalid(num)       # release quirk
        elif invalid_integer(num,den) or integer(den) == 0: return false
        else: v = finite_float_or_invalid(exact_fraction(num,den))
    else: v = parse_finite_float_or_invalid(a)
    return valid_finite(v) and round_to_nearest_even(v) == float(gold)

gsm_score(M, rows, policy):
    require unique_nonempty_ids(rows) and finite_numeric_gold(rows)
    if M.tokenizer.fingerprint != policy.tokenizer_fingerprint or
       M.tokenizer.stop_ids != policy.stop_ids or M.context_limit != policy.context_limit:
        return Score(status=incomplete, reason=incompatible_host)
    out = {}
    for rec in rows:                                      # same raw evaluation record per problem
        try: g = greedy(M, rec.stored_eval_instruction, policy.limit)
        except invalid_context_or_nonfinite_logits_or_runtime_failure:
            return Score(status=incomplete, reason=failed_generation, problem_id=rec.id)
        out[rec.id] = (g.token_ids, gsm_hit(g.text, rec.gold))
    return Score(status=complete, score=mean(hit for ids,hit in out.values()), cases=out)

select_math(base, configs, train, dev, policy):
    require unique_nonempty_disjoint_problem_ids(train, dev)
    # All candidates use this shared tokenizer, raw prompt inventory, context and decode limit.
    entries = []
    for c in configs:
        if c.method == base_only: M = build(base, c); M.eval()
        else: M = fit_or_record_trial_failure(base,c,train)     # calls fit, captures candidate errors
        if failed(M): continue
        result = gsm_score(M,dev,policy)
        if complete_and_finite(result): entries.append((result.score, c, M))
    if empty(entries): return no_completed_trial
    return sort(entries, by=[descending_score, fewer_trainable_weights, stable_config_id]).first

final_math(artifact_or_view, train_ids, dev_ids, test, policy):
    require disjoint_problem_ids(train_ids,dev_ids,test.ids)
    M = open_if_artifact_else_existing_view(artifact_or_view)
    return gsm_score(M,test,policy)                        # exactly once after all choices
~~~

Call final_math after all choices are frozen. For a rank-cap comparison, record the selected compressed artifact and the exact reference by digest, then score each once on the same untouched test manifest. Each test result belongs to its own artifact. If no export qualifies, leave the capped service without a selected artifact. A candidate that cannot generate all required outputs is marked incomplete; it does not contribute a shorter scoring denominator. The public generation default is greedy, top-$p=1$, up to 1,024 new tokens, with the model's end token and no additional stop strings. Supply the marker “The answer is: ” and use the source numeric regex, an optional sign, zero or more digits, at most one punctuation character from period/comma/slash, then at least one digit. Its integer rounding can accept an inexact decimal, and the zero-denominator branch returns the numerator. Keep the parser and version fixed across methods. The MATH script takes the suffix after the last marker, removes a trailing sentence period and compares normalized strings including common fraction and root spellings. The public code launch applies code cleanup before the HumanEval and MBPP evaluators. MT-Bench uses a conversation judge; the repository's conversation launch does not recover every historical judge and decoding setting. Record the prompt, sample count, evaluator version and incomplete requests per benchmark. With a short context, reduce the common generation allowance or define a separate overlength stratum before comparing methods; do not score a shorter denominator for one candidate. [Released generation and scoring](https://github.com/MuLabPKU/PiSSA/tree/a6e4c9c1d8bc1b73c0fd2f524be8e00e26043395/utils)

## Export, switch tasks and verify the original base

An ordinary unquantized PiSSA task has three deployment forms. Keep $R$ and $(U_t,D_t)$ for the native split. Merge to $R+sU_tD_t$ for a dense single-task checkpoint. Or attach a converted LoRA to the original $W_0$ by representing

$$
\Delta W=s(U_tD_t-U_0D_0)
=s\begin{bmatrix}U_t&-U_0\end{bmatrix}
\begin{bmatrix}D_t\\D_0\end{bmatrix}.
$$

The two factors are concatenated along their rank dimension. Multiplying elementwise differences of factors creates cross terms and loses the required update. Preserve $s$ when the width doubles: with $\alpha/r$ this means doubling $\alpha$. With rank-stabilized scaling $\alpha/\sqrt r$, multiply $\alpha$ by $\sqrt2$. PEFT 0.17.1 rejects its combination of rank/alpha patterns with rank-stabilized conversion. Its saved initial adapter must load in ordinary weight-loading mode to avoid decomposing the residual a second time. [Appendix C](https://arxiv.org/pdf/2404.02948v4) · [PEFT export and restrictions](https://github.com/huggingface/peft/blob/53c25fe4fdd7c6aa4b40db0560815ea570d32303/src/peft/peft_model.py)

For QPiSSA, subtracting the initial factor product represents only how the *branch* changed. A native quantized model uses $\widehat R+sU_tD_t$. Against a pristine base the exact correction additionally contains $\widehat R+sU_0D_0-W_0$, which can have high rank. Directly quantizing $W_0$ gives a different anchor again. Other quantized layers also matter. Keep the native packed residual and codec, or materialize a dense model from the actual runtime weights. In the latter case storage/latency changes and rounding or different kernels can change outputs. Requantizing the merged result is another approximation with its own evaluation. [PEFT model conversion warning](https://github.com/huggingface/peft/blob/53c25fe4fdd7c6aa4b40db0560815ea570d32303/src/peft/tuners/lora/model.py)

Inputs are the fitted causal-model view, original artifact digest, tokenizer and nonempty unlabeled raw prompts, with identical context allowance, rounding tolerance and greedy tie/stopping policy. A serialized artifact contains its form, base or residual digest, complete target path/layout manifest, untouched-model dependency, bias policy, tokenizer/template/config and all required task tensors. Loading a residual artifact copies its actual frozen state, including untargeted quantized modules and all quantizer metadata. Activating a different task constructs a separate view and replaces its entire overlay; it never adds a second adapter to an already modified base.

~~~text
verify_predictions(ref, candidate, fixtures, tol):
    require nonempty(fixtures); ref.eval(); candidate.eval()
    for raw, n in fixtures:                               # n>=1 and fits both contexts
        left = ref.tokenizer.encode(raw, pinned_special_token_policy)
        right = candidate.tokenizer.encode(raw, pinned_special_token_policy)
        require left == right and nonempty(left) and n >= 1
        l = logits(ref, [left], all_true_mask(1,length(left)))
        r = logits(candidate, [right], all_true_mask(1,length(right)))
        require finite_and_close(l,r,tol) and l.shape == r.shape
        require greedy(ref,raw,n).token_ids == greedy(candidate,raw,n).token_ids

export_model(M, original, form, fixtures, tol):
    require M.cfg.method in {pissa,qpissa} and M.base_digest == original.digest
    if form == native:
        pkg = manifest_for_native_residual(M, frozen_host_and_codes=M.actual_frozen_state)
        for p,z in M.sites: pkg.attach(p, z.U, z.D, z.scale, load_mode=weights_only)
    elif form == dense:
        pkg = materialize_all_frozen_weights(M.host)       # dequantize actual non-targets too
        for p,z in M.sites:
            W = unpack_if_packed(z.frozen) + z.scale * z.U @ z.D
            pkg.replace_weight(p, cast_to_export_dtype_and_layout(W,z.layout))
        pkg.remove_all_branches_keep_bias_and_ties()
    elif form == original_base_lora:
        require M.cfg.method == pissa and same_untargeted_state_and_bias(M,original)
        pkg = manifest_for_ordinary_lora(original)
        for p,z in M.sites:
            require finite_and_close(original.canonical_weight(p),
                unpack_if_packed(z.frozen) + z.scale * z.initU @ z.initD,tol)
            pkg.attach(p, columns(z.U,-z.initU), rows(z.D,z.initD),
                       scale=z.scale, rank=2*z.D.rows, alpha=2*z.D.rows*z.scale,
                       scaling_rule=alpha_over_rank, load_mode=weights_only)
    else: fail unknown form
    write_immutable_staging_artifact(pkg, tokenizer=M.tokenizer, config=M.serving_config)
    live = open_verified_staged_model(pkg)                  # native, dense or original + ordinary factors
    verify_predictions(M,live,fixtures,tol)
    return publish_staged_artifact_after_checks(pkg)

serve(raw_prompt, task_reference, limit):
    M = open_verified_model_for(task_reference)            # resolves exact residual/base/tokenizer
    return greedy(M, raw_prompt, limit)
~~~

With the earlier $W_0=\operatorname{diag}(9,1)$ and $s=4$, suppose $U_t=(1.5,0.5)^\top$ and $D_t=(1,1)$. Then the native weight is $\left[\begin{smallmatrix}6&6\\2&3\end{smallmatrix}\right]$. At input $(1,2)$ native, merged and converted outputs should all be $(18,8)$. Adding the trained factors directly to $W_0$ gives $(27,8)$. A quantization error of $0.1$ at residual entry $(2,2)$ adds $0.2$ to the native second output on this input. The floating-base concatenation alone cannot supply it. In floating point, cancellation, casts, serialization or a near-tie in generation can matter even when a weight check passes. Validate raw-token results on representative fixtures.

## What the experiments establish

| Comparison | Conditions and observation | Decision affected |
|---|---|---|
| Five generation benchmarks, Table 2 | LLaMA 2-7B, Mistral-7B-v0.1 and Gemma-7B. Separate 100K subsets of MetaMathQA, CodeFeedback and WizardLM-Evol-Instruct, one epoch each. Math supplies GSM8K and MATH; code supplies HumanEval and MBPP; conversations supply MT-Bench. Means and standard deviations across three runs. PiSSA leads both LoRA initializers in all 15 model/benchmark cells. Gemma GSM8K 77.78±0.32 versus 75.11±0.64 Gaussian and 74.53±0.47 Kaiming. LLaMA 2 MT-Bench 4.88±0.03 versus full tuning 4.91±0.01. | A credible initializer for this family and training horizon. A single score cannot establish parity with full tuning across tasks. Preserve which LoRA control gave each difference. |
| Data volume and training horizon, Figures 4–5, 12–13 | Full MetaMathQA-395K for three epochs. Curves show loss, parameter gradient norms and periodic GSM8K accuracy. LLaMA 2 PiSSA reduces loss faster early on. LLaMA 3-8B QPiSSA compares favorably with QLoRA and LoftQ. For Mistral and Gemma the full model's held-out trajectories deteriorate at some later points. | Measure early and final performance separately. A norm from two factored parameters and a norm from a dense model live in different coordinates. The curves cannot establish a cleaner task gradient or a better local minimum. |
| Precision, Appendix D, Table 7 | Full tuning on LLaMA 2-7B scores 63.15 GSM8K in bfloat16 versus 68.31 in float32. The order reverses on Mistral-7B, 73.09 versus 65.88. §5 uses bfloat16 for full tuning, float32 for floating adapters and their hosts, NF4 and float32 adapters in low-bit experiments. | The full-versus-adapter contrast includes precision. Match it, or show results at both precisions; the public bfloat16 launch is a separate execution recipe. |
| Architecture and rank, Figures 6–7, 14–17 | Dense and mixture-of-experts models up to LLaMA 3-70B. For the larger entries the comparison is quantized. GSM8K for 70B is 86.05 versus 81.73. Rank sweep uses powers of two from 1 to 128, one epoch on MetaMathQA-100K. Gemma's held-out curve can fall at the largest ranks while training loss falls. | Choose an affordable rank with validation. Figure 6 combines two precision regimes. Its grouped bars compare methods within a model and task, and do not isolate an effect of size. |
| Quantization and layer variation, Tables 4, 8–9 | The headline average of 19.4% on LLaMA 2-7B is for five rounds, rank 128; LoftQ is 14.6% with five. At rank 128 on LLaMA 3-70B, key projections reach 49.0% versus 8.2% for down projections under five rounds. §§5.3–5.4 use five, §5.5 uses one. Table 9 separately reports nuclear norms for NF4/INT8 and WikiText-2 perplexity for GPTQ. | Budget refinement passes separately. A model perplexity and a layer norm have different units and cannot be pooled. Measure initial state and downstream task to decide whether extra passes help. |
| Natural language understanding, Table 3 and Appendix L | DeBERTa-v3-base on eight GLUE tasks. PiSSA averages 89.83 versus 88.50 for imported Gaussian LoRA (five runs) and 88.62 for the authors' Kaiming LoRA (three). PiSSA MNLI 90.37 lies between Gaussian 90.65 and Kaiming 89.96. CoLA uses Matthews correlation; STS-B Pearson; MNLI matched/mismatched accuracy; remaining tasks accuracy. | The stated seven-of-eight finding depends on the baseline. Use a native sequence-classification or regression head on the appropriate single/pair input and compare the same seeds, head, budget and evaluator. |
| Structured variants, Appendix A and Table 5 | LLaMA 3-8B GSM8K: PiSSA 76.75, with DoRA magnitude treatment 77.51, with the reported AdaLoRA-inspired variant 78.59. That variant separates the singular value vector and adds orthogonality regularization; it omits dynamic rank pruning. | Reproducing this row requires the extra optimization terms. A plain top-$r$ split and a dynamic rank scheduler do different things. |

Generation recipe in §5 uses AdamW, effective batch 128, peak $2\times10^{-5}$, cosine decay, 3% warmup, zero weight decay, zero adapter dropout and $\alpha=r$. Hardware is NVIDIA A800-SXM4 80 GB. The public LLaMA 2-7B math launch uses $r=\alpha=128$, limit 512 training tokens, up to one epoch, and seven module types. Its floating path uses eight devices, four examples per device and four accumulation steps. Its QPiSSA path uses one device and 128 accumulation steps. The scripts accept bfloat16 and load precomputed factors. Those flags and the paper's float32 description should be recorded separately. Exact historical environments, search budgets and run manifests for every plotted point remain unavailable. [Paper, §5 and Appendix D](https://arxiv.org/pdf/2404.02948v4) · [Math launches](https://github.com/MuLabPKU/PiSSA/tree/a6e4c9c1d8bc1b73c0fd2f524be8e00e26043395/scripts/metamath_llama2_7b)

Appendix L instead reports rank 8, $\alpha\in\{8,16\}$, a linear schedule, batch choices 6/8/16/32 and learning rates $3\times10^{-5},5\times10^{-5},10^{-4}$ through $6\times10^{-4}$ in $10^{-4}$ increments for the latter group. For example PiSSA on CoLA uses 20 epochs, batch 16, $10^{-4}$ and $\alpha=8$; QNLI uses 10 epochs, batch 32, $10^{-4}$ and $\alpha=16$. It lists query/key/value targeting and 1.33M trainable parameters. At width 768 in 12 blocks, three standard square rank-eight projections per block account for $12\cdot3\cdot8(768+768)=442{,}368$ factor scalars. The report therefore preserves the published count separately from the count this stated inventory produces. The exact historical head and trainable-module manifest are needed to reconcile them. [Appendix L](https://arxiv.org/pdf/2404.02948v4) · [DeBERTa configuration](https://huggingface.co/microsoft/deberta-v3-base/blob/main/config.json)

### Reading the figures against their claims

- Figure 1 draws two parallel linear paths, with both orange factors in series and an addition after the frozen path. The quantized object changes from the whole original matrix in QLoRA to the residual in QPiSSA. Figure 2a follows a two-layer digit classifier transferred from odd to even MNIST classes. Its two-dimensional loss surface uses a projection of a trajectory; the supplement animation shows different endpoints even for this toy. Similar curves in a projection do not establish that a language model reaches the same optimum. Figure 2b compares reductions in initialization error with different refinement counts.
- Figure 3 shows one first-layer LLaMA 2 query weight, its ordered singular values, a magnified leading range, entry histograms and two quantization-error spectra. The narrower residual and smaller leading error are visible for that layer. Figures 9–11 extend the inspection with layer-distribution fits and error spectra. Figure 9's caption describes a stepwise loss ratio, whereas its panels plot fitted distributions; use the axes and Appendix G. The Student's $t$ fits and smaller residual scales support the authors' explanation without guaranteeing a normal distribution.
- Figures 4 and 5 have step axes and early-step insets for loss and gradient norms; the accuracy bars are periodic checkpoint evaluations. Figures 12 and 13 extend the comparison across three training epochs. Figure 6's bars span different host sizes and tasks. Figure 7's rank sweep separates quantization, training loss and two held-out scores. In Figure 14 the higher QPiSSA bars mean a larger reduction; a sentence in Appendix K.1 describes the direction the other way around.
- Figure 8 compares leading, middle and trailing singular components on three math-tuned models. Leading components generally give better results in this setup, but changing the component changes both its directions and its singular-value scale. Figures 15–17 show model-specific saturation and early training/gradient differences across eight ranks. Figure 18 and Table 11 use a fixed batch or a 50-step endpoint to inspect early movement. Each method approaches its own endpoint. Projection to two dimensions and factor-coordinate norms leave task-gradient alignment unidentified. [Full figures and appendices](https://arxiv.org/pdf/2404.02948v4)

### Why the recipe changes the decision

In MiLoRA Table 9, one epoch on LLaMA 2-7B and MetaMathQA-100K at rank 128 gives mean GSM8K/MATH exact-match scores of 29.4 for principal components, 23.6 for LoRA and 22.6 for minor components under the PiSSA recipe. Under the alternative recipe, the same mean scores are 30.8, 33.7 and 35.1. The alternative family uses a higher rate, smaller batch and different schedule and placement; its general settings also change dropout and scaling. The matched rank and epoch comparison changes multiple variables together. Its Table 8 reports a separate general-text teacher cross-entropy after math tuning, 6.07 for PiSSA versus 2.54 for MiLoRA. That probe describes behavioral drift on a particular text distribution. It cannot show that every knowledge-bearing direction was preserved. [MiLoRA, §§5.4–5.5 and Appendix A](https://arxiv.org/html/2406.09044v3)

A discriminating comparison starts all methods from the same raw prompt logits and records effective weight updates on a fixed supervised batch, using the same actual rate, optimizer, example order and clipping. First compare top, bottom and random/zero initialization at the published recipe. Then give each equal dev-only tuning effort, for example rates $2\times10^{-5},10^{-4},3\times10^{-4}$ at the same exposure, changing batch, schedule or target inventory in subsequent matched comparisons. Count the extra updates from a smaller effective batch at fixed epochs. A scale-matched direction control can pair trailing singular vectors with the leading singular values in split_factors and subtract that exact product on the floating path. It keeps factor norms and the starting function equal while changing orientation; it is an experimental control, not a decomposition into the true trailing weight components. Measure task accuracy, retention on a separate task or fixed teacher distribution, and actual effective update magnitude. A difference at the common recipe can motivate a trial. Only differences remaining after the crossed controls address the proposed mechanism.

## Deployment adaptation under a rank cap

A serving system may accept ordinary LoRA against a shared base but cap its width below $2r$. A practical modification is to compress the *signed difference* of the two products after training. A small singular value of the pretrained $W_0$ says little about the spectrum of this difference. Compute its singular values from two thin QR decompositions. Keep the exact converted adapter as the reference, and accept a smaller one only when it fits the cap and its decoded development answers stay within a predeclared task allowance. This proposal concerns frozen serving artifacts. There is no new training stage or optimizer to restart.

Inputs are a verified unquantized ordinary converted adapter over the original base, one positive cap on uniform exported rank, per-layer stored factors and scales, a fixed common development split, and a maximum accuracy drop in absolute units. The proposed selector chooses the smallest serialized adapter meeting that criterion. Score all development cases including parse failures; require complete results. No labels from the final test split enter compression.

~~~text
compact_for_serving(exact_pkg, cap, dev, drop, sizes, policy):
    require exact_pkg.form == original_base_lora and 0 <= drop <= 1 and cap >= 1
    ref = open_verified_model_for(exact_pkg)
    ref_result = gsm_score(ref,dev,policy)
    if not complete_and_finite(ref_result): return incomplete_reference
    ref_score = ref_result.score
    pool = []; notes = []
    if max(target_ranks(exact_pkg)) <= cap:
        pool.append((exact_pkg.serialized_adapter_bytes, ref_score, exact_pkg))
    for k in unique_sorted_positive(sizes with k <= cap):
        pkg = empty_ordinary_lora_on_same_verified_base_and_tokenizer(exact_pkg)
        for path, z in exact_pkg.sites:
            # z.U [o,h], z.D [h,i]; h=2r. Handles h > min(i,o).
            Qu, Ru = thin_QR(as_float64(z.U))
            Qd, Rd = thin_QR(transpose(as_float64(z.D)))
            P, sig, Vt = economy_svd(z.scale * Ru @ transpose(Rd))
            j = min(k, length(sig)); roots = sqrt(sig[:j])
            U = (Qu @ P[:,:j]) * roots[None,:]
            D = roots[:,None] * (Vt[:j,:] @ transpose(Qd))
            pkg.attach(path, cast_for_runtime(U), cast_for_runtime(D),
                       rank=j, alpha=j, scale=1, scaling_rule=alpha_over_rank,
                       load_mode=weights_only)
            notes.append((k,path,sum(sig[j:]**2)))         # squared Frobenius truncation error
        try: trial = immutable_stage_and_reopen(pkg)
        except serialization_or_load_failure: continue    # leave this candidate unpublished
        result = gsm_score(trial.model,dev,policy)
        if complete_and_finite(result) and result.score >= ref_score - drop:
            pool.append((trial.serialized_adapter_bytes, result.score, trial.package))
    if empty(pool): return no_qualified_export, notes
    chosen = sort(pool, by=[fewest_bytes, descending_score, stable_digest]).first.package
    return publish_verified_staged_or_existing(chosen), notes
~~~

If the difference has singular values 3 and 1 and the cap is one, the squared Frobenius truncation error is 1. A token near a decision boundary can still flip. The development scorer sees the *reopened* artifact after casting and attaching the smaller factors, so it can reject that export. Keep the uncompressed reference available even if a particular service cannot load its width. For a proposed use with per-task accuracy limits, replace the single development criterion with one constraint per task. A rank cap imposed only on GPU memory also requires measuring runtime bytes on the destination. Independent SVD compression of ordinary adapters has been studied for multi-adapter serving. Here its input is specifically the signed change since PiSSA initialization. The threshold and development set must reflect the task to be served. [Independent adapter compression, §2.1](https://openreview.net/pdf?id=Y7ivapjW7G)

The QR route requires roughly $O((o+i)(2r)^2+(2r)^3)$ work when $2r$ fits both dimensions and avoids constructing a dense task delta. An ordinary shared-base export of a QPiSSA adapter needs the additional dense quantization correction described above; compressing the two signed products alone cannot supply it.

## Practical boundaries and remaining evidence

A single floating projection stores $oi$ frozen entries and $r(o+i)$ trainable ones. AdamW adds two moment arrays for the trainable factors. The native branch adds about $r(i+o)$ multiply-accumulates per token to the $oi$ frozen projection, plus their backward work. Frozen backbone weights avoid their parameter gradients, while gradients to activations still traverse that backbone. NF4 packs weights plus scales and metadata; dequantization, frozen activations, temporaries, optimizer dtype and evaluation affect peak memory. A dense merge can recover the original inference graph, with one full model per merged task. A native split can share a residual only when its actual split, quantization and base match. Rank-$2r$ conversion restores sharing of the original and initially doubles factor storage. Measurements should include initialization, one completed update, validation generation and serving at target sequence lengths. [Paper, §§3–5](https://arxiv.org/pdf/2404.02948v4)

An economy SVD costs roughly $O(oi\min(o,i))$ per matrix; a randomized range finder uses roughly $O((1+n_{\rm iter})oir)$ plus small factorizations. Run one layer at a time and pin the seed and input dtype if dense factorization workspaces exceed memory. Table 6 at rank 128 reports 435.84 s for exact SVD, 11.41 s with four subspace iterations, 22.67 s with sixteen, with terminal training losses 0.2264, 0.2271 and 0.2266 respectively. These are initialization timings and training endpoints for the authors' setup. Large quantized loads can require a high-precision source, temporary dequantized buffers and multiple SVD passes before the memory-efficient run begins. A quantized-only checkpoint with an unknown original cannot reconstruct the original split or substantiate the reported original-weight error. [Appendix B, Table 6](https://arxiv.org/pdf/2404.02948v4)

The pretrained architecture, tokenizer, numeric layout and target paths transfer directly within a compatible decoder family. Math instruction tuning transfers weights while supplying new supervision. A sequence-classification transfer replaces the generation readout and metrics. For a convolution or fused operator, the paper's language results do not specify how to unfold weights, preserve groups or allocate rank across tied consumers. Later author examples include a diffusion notebook; that does not establish the reported language gains for another architecture. Without accessible pretrained floating weights, neither the exact split nor a fair test against the same original is defined.

This report reconstructs the method, published measurements and two checkpoint workflows. The optional shared-base compression and the proposed matched comparisons have no measured task outcome here. Numerical traces are algebraic. No model was trained or timed in this study. Source record
