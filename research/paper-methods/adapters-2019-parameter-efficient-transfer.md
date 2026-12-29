# Houlsby adapters for parameter-efficient transfer in natural language processing

## Conclusion and scope

Houlsby et al. give each downstream task a small, trainable transformation at two points in every encoder block. One copy of the pretrained language model serves all tasks. In the paper's General Language Understanding Evaluation (GLUE) results, the task-selected adapters scored **80.0** against **80.4** for full fine-tuning, with an average **3.6%** of the original parameters trained per task. Fixed width 64 scored **79.6** at **2.1%**. The PDF abstract agrees with the first comparison. The proceedings webpage says 0.8 at 3.6%, which mixes the two differences visible in Table 1. For a service that supports many tasks, the evidence favors testing the storage saving. A single request still executes the encoder and the added projections. [Paper, §§2–3 and Table 1](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf) · [Web abstract](https://proceedings.mlr.press/v97/houlsby19a.html)

This study covers the Bidirectional Encoder Representations from Transformers (BERT) encoder, the initial gradients, sentence and span readouts, task isolation, validation and a proposed conversion for shared computation. It distinguishes the published recipe from the authors' TensorFlow demonstration. Source record

## Construction and development

A task head can read the last hidden states of a frozen encoder. It cannot change what its earlier attention layers write into those states. Full fine-tuning can change those layers, but each task then owns a distinct set of weights. Earlier residual adapters for visual domains suggested a third choice. A small task-specific network can edit a hidden state while the original layers continue to process it. Houlsby et al. apply a nonlinear bottleneck to every token independently. The next attention layer can distribute the change across tokens. The two insertions at each depth act on different signals and have distinct parameters. Concurrent projected attention layers also give tasks their own capacity, but Stickland and Murray jointly update a shared encoder across tasks. They address a different data-access and retention problem. [Paper, §§1–2 and 4](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf) · [BERT and PALs](https://proceedings.mlr.press/v97/stickland19a.html)

For a row vector $z$ of hidden width $d$, let $D$ have shape $d\times m$ and $U$ have shape $m\times d$. An adapter returns $A(z)=z+\phi(zD+b_d)U+b_u$. BERT sends the output of attention through its pretrained output projection and dropout to obtain $z$. It computes $h=\mathrm{LN}_a(x+A_a(z))$. The feed-forward network expands $h$, applies its activation, projects back to $d$, and applies dropout to obtain $v$. The block returns $\mathrm{LN}_f(h+A_f(v))$. The inner shortcut carries the projected branch. The outer shortcut carries the incoming sublayer state. The task owns the affine scale and offset of each layer normalization (LN), including the embedding normalization in the release. The shared base retains the pretrained originals for the next task. [Figure 2 and §2.1](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf) · [Released block](https://github.com/google-research/adapter-bert/blob/1a31fc6e92b1b89a6530f48eb0f9e1f04cc4b750/modeling.py#L903-L971)

One site costs $2dm+d+m$ scalars, including both biases. For $L$ blocks the release-style adapter and normalization bank has $2L(2dm+d+m)+(2L+1)2d$ scalars before the task head. BERT Base at $L=12$, $d=768$, $m=64$ uses 2,379,264 adapter scalars and 38,400 normalization scalars. A two-class head adds 1,538. The main matrix multiplications add $4LBTdm$ multiply-accumulates for batch size $B$ and padded length $T$, plus activation, bias and sum work. The total parameter storage is one base plus the sum of private banks. A full fine-tune needs one model per task. Checkpoint formats that also store the shared weights or optimizer moments on every export can erase much of the file-size saving. [Paper, §2.1 and Tables 1–2](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf)

## What the figures and experiments establish

| Evidence | Result and interpretation |
| --- | --- |
| Figures 1 and 3 | Horizontal position counts trained parameters on a log scale. The vertical axis subtracts the full fine-tune score within each task. Curves and bands summarize the 50th, 20th and 80th task percentiles. The spread is across tasks. The GLUE panel uses validation scores, the additional-task panel uses test accuracy. Small adapters stay near full fine-tuning across a range of widths. The top-layer-only baseline loses more on GLUE. |
| Figure 2 | The attention output projection and second feed-forward projection each precede an adapter, an outer sum, and a norm. The enlarged adapter has a separate shortcut around both projections. The green norms train alongside the bottleneck. The classifier sits outside the drawing. |
| Figure 4 | On matched Multi-Genre Natural Language Inference (MNLI), the Base top-layer-only fit trains about 9M parameters for 77.8% validation accuracy. Width 64 gives 83.7% with about 2M, against 84.4% full. Layer-normalization-only training loses about four points on MNLI and 3.5 on the Corpus of Linguistic Acceptability (CoLA). Three-seed standard errors describe these curves. This comparison changes both placement and update capacity. |
| Figure 5 | Stanford Question Answering Dataset (SQuAD) v1.1 validation **span F1** reaches 90.4 at width 64, 89.9 at width 2, and 90.7 for full tuning. Caption wording says accuracy, but the plotted metric and §3.5 specify F1. These are selected validation results. |
| Figure 6 | Each upper-triangle cell removes both trained adapters across an inclusive layer interval, without retraining. Diagonal cells remove one block's pair and lose at most about two accuracy points. On MNLI, removing blocks 0–4 barely moves accuracy. Removing all pairs yields majority-class accuracies of 37% on MNLI and 69% on CoLA. CoLA's ablation metric is accuracy, distinct from Table 1's Matthews correlation. The lower triangle contains placeholders. In the separate initialization panel, large scales hurt CoLA especially. |
| Supplement Figure 1 | At each learning rate other hyperparameters are reselected. The orange F1 curve stays near 90 while the top-layer fine-tuning curve falls to roughly 73 at $10^{-3}$. Bars give standard errors over three seeds. The supplement does not name the task in this figure or §B. The plotted stability is conditional on reselection. |

[Figures 1–6 and Tables 1–2](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf) · [Supplement, §§A–B](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a-supp.pdf)

GLUE used BERT Large, 24 blocks and about 330M parameters. For adapters the authors swept learning rates $\{3\cdot10^{-5},3\cdot10^{-4},3\cdot10^{-3}\}$, epochs $\{3,20\}$ and widths $\{8,64,256\}$ or fixed 64. They selected by validation, with five random starts and best validation model selection. The test numbers came from the GLUE server. QQP and MRPC use positive-class F1, STS-B uses Spearman correlation, CoLA uses Matthews correlation, and the remaining columns use accuracy. WNLI was omitted. Matched and mismatched MNLI count separately, with separately tuned settings, so nine fine-tunes are counted. The selected sizes include 256 for MNLI and 8 for RTE. The fixed-width and selected-width totals round to 1.2 and 1.3 times one base. Table 1's reported totals cannot be reconstructed by simply averaging its nine visible columns. Their arithmetic means are 82.02 (full), 81.54 (selected widths), and 81.10 (fixed width). Preserve the published totals and per-task metric labels; the precise aggregate inputs are unavailable. The published full comparator and the selected adapter test entries do not establish a matched per-seed superiority claim. In §3.6, averaging validation **accuracy** over eight classification columns, omitting the regression task, yields 86.2, 85.8 and 85.7 at widths 8, 64 and 256. That is a different comparison from the test column average. [Table 1 and §§3.1–3.2, 3.6](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf)

On 17 additional classification datasets, BERT Base adapters earned mean test accuracy 73.3, full tuning 73.7 and variable top-layer tuning 74.0. They respectively used 1.14%, 100% and 52.9% parameters per task, giving storage totals of 1.19, 17 and 9.9 bases. The mean hides substantial differences. SMS spam falls from $99.3\pm0.2$ to $95.1\pm2.2$, whereas the political-message task rises from $38.9\pm0.6$ to $44.1\pm0.2$ (standard errors). Each method gets its own selected epochs from 20, 50 and 100, using inspected validation curves. The rate grid is $\{10^{-5},3\cdot10^{-5},10^{-4},3\cdot10^{-3}\}$, adapter widths 2 to 64 in powers of two and top-block counts 1, 2, 3, 5, 7, 9, 11, 12. The supplement gives, for example, 3,961 training examples in US economic performance, with 100 full-tuning epochs versus 20 adapter epochs. The no-BERT automated search attained 72.7 after exploring, on average, over 10,000 configurations per task using 30 CPU machines for one week per task. Different pretrained features and optimization budgets make it a competitiveness check. [Table 2 and §3.3](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf) · [Supplement, Tables 1–5](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a-supp.pdf)

A plausible explanation for the storage/accuracy tradeoff is that pretrained representations already contain most of the needed information. A small residual edit can redirect their later use. The output of one branch lies in the row span of $U$, translated by $b_u$, yet the next nonlinear and attention operations can transform it. Stronger effects in higher layers after training are compatible with task-specific upper features, compensation among layers, or the shorter derivative path from the head. Removing a trained branch does not estimate what a model trained from the start without it would learn. A disambiguating comparison pairs bottom, top and random masks with equal numbers of sites, before and after retraining; it holds norms, widths, batches and learning-rate budgets fixed. The paper also tried alternative nonlinearities, extra normalization/depth, attention-only sites and parallel or multiplicative constructions, and reported similar outcomes without complete numerical comparisons. [§§3.4–3.6](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf)

## Implement the method

### Construct a task without changing another task

Inputs are an immutable pretrained post-normalized BERT checkpoint and a task specification. The specification fixes vocab and casing, segment and truncation rules, maximum length, output kind, ordered labels, development selection metric, reporting metric, and, for spans, window/decoder settings. The returned private state owns its tensors. Random draws use a fresh seed for every candidate. A full-tuning comparator owns its copy of the base. State is saved by exact key and shape.

```text
new_task(base, spec, method, width, scale, seed, top_count=0):
    q = fresh_record(spec=immutable_copy(spec), source_hash=hash(base), method=method, runtime_dtype=base.dtype)
    q.host = deep_copy(base) if method in {full, top} else read_only_view(base)
    q.adapters, q.norms = empty_maps()
    rng = private_generator(seed)
    if method in {adapter, norms_only}:
        for name in [embedding_norm] + all_attention_and_ffn_norm_names(base):
            q.norms[name] = independent_copy(base.affine[name])     # gamma AND beta
    if method == adapter:
        for block in range(base.depth):
            for site in [attention_out, ffn_out]:
                q.adapters[block,site] = (
                    trunc_normal([d,width], scale, limit=2*scale, rng=rng), zeros(width),
                    trunc_normal([width,d], scale, limit=2*scale, rng=rng), zeros(d))
    k = class_count(spec) if spec.kind == class else (1 if spec.kind == regression else 2)
    q.head = linear(d, k, weight=trunc_normal([d,k], 0.02, limit=0.04, rng=rng), bias=zeros(k))
    q.update = tensors(q.head, q.adapters, q.norms)
    if method == full: q.update += parameters_on_output_path(q.host,spec.kind)  # span excludes pooler
    if method == top:
        require 1 <= top_count <= base.depth
        q.update += all_parameters(last_blocks(q.host, top_count))
        if spec.kind != span: q.update += all_parameters(q.host.pooler)
    # head_only uses the frozen native host and no adapter or private norm
    set_parameter_flags_on_owned_tensors(q, exactly=q.update)
    return q

norm(q, name, x):
    gamma, beta = q.norms[name] if name in q.norms else q.host.affine[name]
    return layer_norm(x, axes=[-1], gamma=gamma, beta=beta, epsilon=q.host.ln_epsilon)

adapt(q, block, site, z):
    if (block,site) not in q.adapters: return z
    D, bd, U, bu = q.adapters[block,site]
    return z + gelu_tanh_approx(z @ D + bd) @ U + bu
```

The release registers the adapters, LN affine values and head in three optimizer collections. Its checkpoint matching initializes existing BERT variables by name. The embedding, attention and feed-forward normalization copies therefore start at their pretrained values. The frozen pooler is used for sentence outputs. The release uses a tanh approximation to the Gaussian error linear unit (GELU), width 64, zero biases and truncated normal scale $10^{-3}$ for **both** matrices. The paper describes scale $10^{-2}$ for its experiments. With an incoming row derivative $e$, the up-weight derivative is $\phi(zD+b_d)^\top e$, and the down-weight derivative is $z^\top[(eU^\top)\odot\phi'(zD+b_d)]$. Both can move on the first nonzero-rate update. An alternative with random $D$ but zero $U,b_u$ gives exact initial identity and zero first data gradient to $D$; $U$ and $b_u$ can still receive gradients. The optimizer's first warmup step can have learning rate zero even with nonzero gradients. A frozen host weight still contributes its input derivative to earlier private parameters. [Release initializer and collections](https://github.com/google-research/adapter-bert/blob/1a31fc6e92b1b89a6530f48eb0f9e1f04cc4b750/modeling.py#L321-L360) · [Optimizer](https://github.com/google-research/adapter-bert/blob/1a31fc6e92b1b89a6530f48eb0f9e1f04cc4b750/optimization.py#L25-L84)

### Encode raw records and reach the task head

Inputs are raw sentences, sentence pairs or SQuAD v1.1 question–passage records. The tokenizer supplies WordPieces and original character offsets. Packing assigns position IDs 0 through the padded sequence length minus one, retains a window ID, maps input/source labels by example ID and distinguishes real rows from artificial padding rows. Every window has a stable example ID, token IDs, token-type IDs and binary key mask. Classification labels are optional at inference. For spans, offsets identify passage tokens only. The portable encoder preserves the host's dropout probabilities, normalization epsilon and attention implementation. All dropout is disabled at evaluation.

```text
features(q, record, training):
    s = q.spec; tokenizer = s.tokenizer
    if s.kind != span:
        a = tokenizer.wordpieces(record.first); b = tokenizer.wordpieces(record.second) if record.has_pair else []
        while len(a)+len(b) > s.max_len-(3 if record.has_pair else 2):
            if not record.has_pair or len(a)>len(b): pop_last(a)
            else: pop_last(b)
        w = pack_and_pad([CLS]+a+[SEP], b+[SEP] if record.has_pair else [],
                         types=(0,1), pad_mask=0, max_len=s.max_len, id=record.id)
        if training and s.kind==class: w.raw_label = record.label
        if training and s.kind==regression: w.numeric_target = require_finite_float(record.score)
        return [w]
    a = tokenizer.wordpieces(record.question)[:s.max_question]
    p = tokenizer.wordpieces_with_raw_offsets(record.passage)
    room = s.max_len-len(a)-3; require room>0 and s.stride>0 and len(p)>0
    windows = []
    start = 0
    loop:
        end = min(len(p),start+room)
        w = pack_and_pad([CLS]+a+[SEP], p[start:end]+[SEP], types=(0,1),
                         pad_mask=0, max_len=s.max_len, id=record.id)
        w.start,w.end = start,end; w.max_context_start = all_false(s.max_len)
        w.doc_map = local_position_to_passage_index_and_char_offsets(p, start,end, offset=len(a)+2)
        if training:
            i,j = checked_wordpiece_endpoints(record.gold_char_interval, p)
            w.gold_start,w.gold_end = (i-start+len(a)+2,j-start+len(a)+2) if start<=i<=j<end else (0,0)
        windows.append(w)
        if end==len(p): break
        start += min(end-start,s.stride)
    for each passage index i:
        choose earliest window maximizing min(i-start, end-1-i)+0.01*(end-start) among windows covering i
        mark its local copy of i as max_context_start; mark all other copies false
    return windows

stem(q, w, train):
    H = q.host
    raw = H.words[w.ids] + H.types[w.type_ids] + H.positions[w.positions]
    return dropout(norm(q, embedding_norm, raw), H.hidden_dropout, train)

blocks(q, x, w, lo, hi, train):
    for i in range(lo,hi):
        b = q.host.block[i]
        c = b.multihead_attention(x, key_mask=w.mask, prob_dropout_rate=b.attn_dropout if train else 0)
        z = dropout(b.attention_output_projection(c), b.hidden_dropout, train)
        h = norm(q, (i,attention_norm), x + adapt(q,i,attention_out,z))
        v = dropout(b.ffn_down(b.ffn_activation(b.ffn_up(h))), b.hidden_dropout, train)
        x = norm(q, (i,ffn_norm), h + adapt(q,i,ffn_out,v))
    return x

read(q, x, train):
    if q.spec.kind == span: return q.head(x)                # [B,T,2], start and end
    pooled = tanh(q.host.pooler.linear(x[:,0,:]))
    z = q.head(dropout(pooled, 0.1, train))
    return z[:,0] if q.spec.kind==regression else z        # [B] or [B,K]

forward(q, w, train):
    return read(q, blocks(q, stem(q,w,train), w, 0,q.host.depth,train), train)
```

Each encoder sublayer consumes a row of the tensor produced above it. With one token, $x=(1,0,0)$, $z=(0,2,0)$ and an adapter that adds $(0,0,1)$, the first norm receives $(1,2,1)$. A mistaken adapter that returns only the update sends $(1,0,1)$ into the norm and reverses which channel is largest. This difference reaches the next feed-forward input even if that branch's own adapter is zero. A position after the first separator in a sentence pair uses type 1; a padded key is excluded from attention at every block. [Released feature packing](https://github.com/google-research/adapter-bert/blob/1a31fc6e92b1b89a6530f48eb0f9e1f04cc4b750/run_classifier.py#L331-L403) · [Original classifier readout](https://github.com/google-research/adapter-bert/blob/1a31fc6e92b1b89a6530f48eb0f9e1f04cc4b750/run_classifier.py#L527-L570)

### Learn, select and evaluate through the same output path

Inputs are training records with labels, fixed validation records, a candidate task and its optimizer schedule. Standard cross-entropy takes raw logits. The regression and span paths are reconstructions since the released adapter demo trains only CoLA, matched MNLI and MRPC classification. A span window with a known answer outside it has target (0,0) in the upstream runner. SQuAD v1.1 decoding selects a valid passage span across windows. The release-style classifier consumes fixed full training batches from a repeating shuffled stream. Collation stacks each field under its existing name, producing one label, numeric score, or pair of endpoint indices per feature row. The portable loop defines selection per task in advance.

```text
fit(q, train_records, cfg, seed):
    F = concatenate(features(q,r,true) for r in train_records)
    T = floor(len(F)*cfg.epochs/cfg.batch); require T>0
    W = floor(0.1*T)
    batches = repeating_shuffled_full_batches(F, cfg.batch, seed)
    P = unique_parameter_references(q.update); require P is disjoint from all shared immutable tensors
    require all_finite(P) and all_finite(q.host.parameters)
    first,second = per_parameter_zeros(P),per_parameter_zeros(P)
    for t in range(T):
        rows = next(batches)
        w = stack_by_name(rows, fields=[ids,type_ids,positions,mask])
        targets = {class:[raw_label],regression:[numeric_target],span:[gold_start,gold_end]}[q.spec.kind]
        for field in targets: w[field] = stack(row[field] for row in rows)
        z = forward(q,w,true)
        if q.spec.kind==class: loss = mean(CE(z, q.spec.label_ids(w.raw_label)))
        if q.spec.kind==regression: loss = mean((z-w.numeric_target)**2)
        if q.spec.kind==span: loss = (mean(CE(z[:,:,0],w.gold_start))+mean(CE(z[:,:,1],w.gold_end)))/2
        if any_nonfinite(z,loss): return failed
        grad = autodiff(loss, P); require every selected parameter used by this task has a gradient
        if any_nonfinite(grad): return failed
        grad = clip_global_norm(grad, 1)
        lr = cfg.peak*(t/W if t<W else 1-t/T)    # W=0 always takes the second branch
        for p in P:
            first[p] = 0.9*first[p]+0.1*grad[p]
            second[p] = 0.999*second[p]+0.001*grad[p]**2
            decay = 0 if p.is_bias or p.is_normalization else 0.01
            p -= lr*(first[p]/(sqrt(second[p])+1e-6) + decay*p)
        if any_nonfinite(P): return failed
    return q

decode(q, raw, ws, outputs):
    if not all_finite(outputs): return invalid
    if q.spec.kind==class: return q.spec.labels[argmax(outputs[0])]
    if q.spec.kind==regression: return scalar(outputs[0])
    candidates = []
    for w,z in zip(ws,outputs):                       # z is [T,2] for one window
        for i in top_indices(z[:,0], q.spec.n_best):
            for j in top_indices(z[:,1], q.spec.n_best):
                if i,j in w.doc_map and w.max_context_start[i] and i<=j and j-i+1<=q.spec.max_answer:
                    text = raw.passage[w.doc_map[i].char_start : w.doc_map[j].char_end]
                    candidates.append((z[i,0]+z[j,1],text))
    return text_of_first_max(candidates) if candidates else "empty"

predict_raw(q, raw):
    ws = features(q,raw,false)
    outputs = [forward(q,batch_of_one(w),false)[0] for w in ws]
    pred = decode(q,raw,ws,outputs)
    return invalid if pred is invalid else named_pair(outputs=outputs, prediction=pred)

evaluate(q, records, metric):
    pairs = []
    for r in records:                     # one scorable row per unique original ID, excluding dummy padding
        answer = predict_raw(q,r)
        if answer is invalid: return invalid
        gold = r.label if q.spec.kind==class else (r.score if q.spec.kind==regression else r.answer_strings)
        pairs.append((answer.prediction,gold))
    return score_pairs(pairs,metric,q.spec)

score_pairs(pairs,metric,spec):
    require pairs nonempty
    if metric==accuracy: return mean(pred==gold for pred,gold in pairs)
    if metric==binary_F1:
        count TP,FP,FN on spec.positive_label over all rows
        return safe_div(2*TP,2*TP+FP+FN,zero=0)
    if metric==Matthews: return binary_Matthews_correlation(pairs,zero_denominator=0)
    if metric==Spearman:
        x,y = average_tie_ranks(first_column(pairs)),average_tie_ranks(second_column(pairs))
        return Pearson(x,y) if both variances are positive else invalid
    if metric==span_F1:
        for pred, alternatives in pairs:
            normalize each string by lowercasing, stripping punctuation/articles, collapsing spaces
            for each alternative compute overlap from token multiset intersection
            score each by 2*overlap/(num_pred_tokens+num_gold_tokens), zero for no overlap
            retain maximum reference score for this example
        return mean(retained_scores)
    # Report metrics on the declared scale (multiply unit scores by 100 for paper tables).

select(base, spec, recipes, seeds, train, dev):
    trials = []
    for cfg in recipes:
        for seed in seeds:
            q = new_task(base,spec,cfg.method,cfg.width,cfg.scale,seed,cfg.top_count)
            q = fit(q,train,cfg,seed)
            if q==failed: record_failed(cfg,seed); continue
            s = evaluate(q,dev,spec.dev_metric)         # nonfinite output/undefined metric invalidates trial
            if s is valid and finite(s): trials.append((s,cfg,seed,q))
    require trials nonempty
    return first_argmax(trials, by=dev_score)            # retain exact fitted state
```

For the span head compare an end logit of 10 on a question token with an end logit of 3 on the passage. The question token can enter the top candidates but fails passage membership. Two overlapping windows with large scores for the same start compete only through that start's maximum-context window. Predictions use the original text and score once per question against the best matching annotated answer. Here exact stored offsets implement the extraction. Google's upstream runner instead maps WordPieces to original tokens and realigns text, limits both top lists to 20 by default, the answer to 30 tokens, query to 64 and stride to 128. It uses a two-logit head directly on sequence states. The paper swept full-tuning rates $\{3\cdot10^{-5},5\cdot10^{-5},10^{-4}\}$ and 2, 3, 5 epochs, and adapter rates $\{3\cdot10^{-5},10^{-4},3\cdot10^{-4},10^{-3}\}$ and 3, 10, 20 epochs. Figure 5 gives standard errors for three seeds. [§3.5](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf) · [Upstream feature and decoding code](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_squad.py)

The default training loop above follows the release's uncorrected Adam moments, global-norm clipping and decoupled decay. It sets the first 10% of steps to a linear warmup and switches to the absolute full-run linear decay function. Four Cloud tensor processing units and batch 32 are the paper's general settings. The public demo uses a five-epoch MRPC example, reports development **accuracy**, and its processor and loss cannot produce all the paper's metrics. Specify a validation target independently of the final report metric. The authors describe validation accuracy for classification; the exact historical STS-B selection rule was not recovered. For a new regression task use validation Spearman, declare constant-rank cases undefined, and record failed candidates. For a new uncertainty estimate select configurations by mean validation performance on predeclared seeds, then evaluate fresh seeds with the chosen recipe; the paper's GLUE selection of the best validation run instead measures a selected checkpoint. As a protocol detail for the pseudocode, invalid prediction status propagates through evaluation as an invalid trial. The engineering scorer assigns zero to binary F1 or Matthews when its denominator vanishes; the historical evaluator’s degenerate cases were not specified. [Optimizer](https://github.com/google-research/adapter-bert/blob/1a31fc6e92b1b89a6530f48eb0f9e1f04cc4b750/optimization.py#L25-L84) · [Classifier demo](https://github.com/google-research/adapter-bert/blob/1a31fc6e92b1b89a6530f48eb0f9e1f04cc4b750/README.md)

### Save a task, switch requests and check retention

State is an immutable base registry and an immutable collection of task versions. A serving request pins both versions once. The exporter stores every trained tensor, with the two indices and site name for every adapter, exact parameter layouts, normalization names, task head, tokenizer/version, ordered labels, readout and evaluation policy. Full and top-block baselines must store the changed host tensors. Neither optimizer moments nor the data are necessary to serve. Both moments, training step and data/random-generator states are required to resume the same trajectory.

```text
pack(q):
    M = (base_hash=q.source_hash, spec=q.spec, method=q.method, ordered_site_shapes=shapes(q.adapters),
         private_norm_names=keys(q.norms), head_shape=shape(q.head), host_layout=q.host.layout)
    changed_host = named_host_tensors_differing_from_base(q.host) if q.method in {full,top} else {}
    return immutable_bundle(M, copy(q.adapters),copy(q.norms),copy(q.head),copy(changed_host))

open_task(base, bundle):
    require hash(base)==bundle.M.base_hash and base.layout==bundle.M.host_layout
    verify_checksums_keys_shapes_and_label_order(bundle)
    q = fresh_inference_record(source_hash=hash(base),spec=bundle.M.spec,method=bundle.M.method, runtime_dtype=base.dtype)
    q.host = read_only_view(base) if bundle.changed_host is empty else read_only_overlay(base, bundle.changed_host)
    q.adapters,q.norms,q.head = read_only_views(bundle.adapters,bundle.norms,bundle.head)
    return q

publish(registry, key, fitted, fixtures):
    require fixtures nonempty and cover all supported input forms for this task
    bundle = pack(fitted); restored = open_task(registry.base(bundle.M.base_hash),bundle)
    for raw in fixtures:
        one,two = predict_raw(fitted,raw),predict_raw(restored,raw); require both valid
        require finite_elementwise_close(one.outputs,two.outputs) and equivalent_decoded(one.prediction,two.prediction,fitted.spec)
    registry.atomic_put_new_version(key,bundle)
    return immutable_version_reference(key,bundle)

serve(registry, version, raw):
    bundle = registry.resolve_exact_version(version)
    q = open_task(registry.base(bundle.M.base_hash),bundle)
    result = predict_raw(q,raw); require result valid
    return result.prediction

verify_task_switch(registry, fitted_A, spec_B, recipes_B, seeds_B, train_B, dev_B, fixtures_A, fixtures_B):
    outputs_A = [predict_raw(fitted_A,r) for r in fixtures_A]
    a = publish(registry,"A",fitted_A,fixtures_A)
    for r,expected in zip(fixtures_A,outputs_A): require serve(registry,a,r) agrees with expected.prediction
    fitted_B = select(registry.base(fitted_A.source_hash),spec_B,recipes_B,seeds_B,train_B,dev_B).q
    b = publish(registry,"B",fitted_B,fixtures_B)
    for r in fixtures_B: require serve(registry,b,r) agrees with predict_raw(fitted_B,r).prediction
    for r,expected in zip(fixtures_A,outputs_A):
        require serve(registry,a,r) agrees with expected.prediction
        reopened = open_task(registry.base(fitted_A.source_hash),registry.resolve_exact_version(a))
        again = predict_raw(reopened,r); require again valid and finite_elementwise_close(again.outputs,expected.outputs)
```

A classification task with labels ordered [neutral, entailed] and a new task ordered [entailed, neutral] can legitimately produce the same logit vector and different predictions. A shared mutable classifier or normalization array would change the first task when the second trains. Persist task A; train and publish B from the immutable base; interleave requests A, B, A for raw fixtures and compare each A's full logits and labels with its original output. No old examples are needed to fit B. This form of retention follows from parameter and input-pipeline isolation. It gives no mechanism for identifying the task from arbitrary text or for learning from A to improve B. A deployment still needs a valid task identifier. [§§1–2](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf)

## Use and adapt the method

### Convert trained adapters into candidates with a shared lower encoder

The original ablation suggests a way to save repeated work when several tasks must score the **same input**. Simply deleting lower adapters can still leave each task's embedding and block normalizations different. Their hidden states will diverge before the first surviving adapter. A shared prefix must also restore the exact same normalization parameters. This changes fitted functions. Compare three interventions on each positive prefix length $k$: remove the first $k$ pairs only, restore the corresponding norms only, or do both. Keep the original at $k=0$. Retain and score before recovery, then fine-tune each surviving task state with the same recovery budget. This extension targets simultaneous inference. It can hurt tasks that require lower-layer edits or private normalization. [Original ablation, Figure 6](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf) · [AdapterDrop, §§2–3](https://aclanthology.org/2021.emnlp-main.626.pdf)

Inputs are an immutable fitted adapter bundle and base, an approved prefix depth, fixed raw fixtures, a recovery recipe and validation records. Restoring a norm removes the private override, making the real forward caller read the base affine values. The masks change the actual adapter dictionaries consumed by `adapt`. The structural change is deliberate for positive prefix length. Use exact request features and pinned model versions as cache keys. Timings use warmup and repeated representative groups under the deployment runtime. The score and tail-latency limits, predeclared seed, batch size and recovery recipe are inputs. For parity fixtures, include at least two shareable tasks on identical encodings, a deliberate mask or segment mismatch requiring fallback, and overlapping windows for any supported span task. Check the corresponding execution counters as well as the returned tensors. A zero-depth prefix routes every window individually. For the first recovery comparison, reuse the selected task’s learning rate, warmup fraction, epoch count, dropout and weight decay, with fresh optimizer moments for all arms. If optimization is unstable after removing branches, compare a smaller peak rate under the same enlarged grid and step budget for every arm. Report the immediate, unchanged-recipe and retuned scores separately.

```text
candidate(base, trained, k, arm):
    require trained.method==adapter and embedding_norm in trained.norms
    require trained has both sites and all private norms at every block
    require 0<=k<=base.depth and trained.source_hash==hash(base)
    q = independent_writable_task_copy(trained, shared_host=base)
    if k>0:
        if arm in {remove_branches,both}:
            for i in range(k):
                delete q.adapters[i,attention_out], q.adapters[i,ffn_out]
        if arm in {restore_norms,both}:
            delete q.norms[embedding_norm]
            for i in range(k): delete q.norms[i,attention_norm], q.norms[i,ffn_norm]
    q.update = tensors(q.head,q.adapters,q.norms)
    enable_gradients_exactly_on_owned(q.update); keep_shared_host_frozen(q)
    return q

select_conversion(registry, version, ks, train, dev, cfg, seed, fixtures, allowed_score_loss):
    bundle = registry.resolve_exact_version(version); base = registry.base(bundle.M.base_hash)
    trained = open_task(base,bundle)
    require fixtures nonempty and hash(base)==trained.source_hash
    reference = evaluate(trained,dev,trained.spec.dev_metric); require finite(reference)
    candidates = []
    for k,arm in [(0,both)] + [(k,a) for k in ks if k>0 for a in [remove_branches,restore_norms,both]]:
        q = candidate(base,trained,k,arm)
        if k==0: compare_finite_raw_outputs_and_decodings(q,trained,fixtures)
        pre = evaluate(q,dev,q.spec.dev_metric)
        if pre is invalid or not finite(pre): continue
        recovered = fit(q,train,cfg,seed)                    # same seed, data and step budget for all arms
        if recovered==failed: continue
        post = evaluate(recovered,dev,q.spec.dev_metric)
        record(k,arm,pre,post)
        if post is valid and finite(post) and post>=reference-allowed_score_loss: candidates.append((k,arm,recovered))
    return candidates                                       # eligibility, before service benchmarking

score_same_features(base, task_window_pairs, k):
    # Caller groups only identical token IDs, types, positions, valid-key mask, precision and base revision.
    require k>0 and all pairs match those key fields
    w = task_window_pairs[0][1]
    for q,wq in task_window_pairs:
        require q.source_hash==hash(base) and q.method==adapter and q.host.reads_exact_immutable_base_without_overrides(base)
        require embedding_norm not in q.norms
        for i in range(k): require neither adapter nor either private norm at block i
    q0 = task_window_pairs[0][0]
    h = blocks(q0,stem(q0,w,false),w,0,k,false)               # one evaluated prefix
    return [read(q,blocks(q,h,wq,k,base.depth,false),false) for q,wq in task_window_pairs]

serve_group(base, tasks, same_raw_record, k, audit=None):
    # Each task has an immutable, unique spec.id; one record provides fields required by those tasks.
    windows = {q:features(q,same_raw_record,false) for q in tasks}
    results = allocate_per_task_window_slots(windows)
    buckets = empty_map_of_lists()
    for q in tasks:
        for n,w in enumerate(windows[q]):
            eligible = k>0 and q.method==adapter and q.host.reads_exact_immutable_base_without_overrides(base)
            eligible &= embedding_norm absent from q.norms
            eligible &= no private block norm or adapter for any block in range(k)
            key = (hash(base),k,w.ids,w.type_ids,w.mask,w.positions,q.runtime_dtype) if eligible else unique(q,n)
            buckets[key].append((q,n,w,eligible))
    for group in buckets.values():
        if group[0][3] and len(set(q.spec.id for q,n,w,e in group))>=2:
            if audit exists: audit.shared_groups += 1
            zs = score_same_features(base, [(q,batch_of_one(w)) for q,n,w,e in group],k)
        else:
            if audit exists: audit.individual_windows += len(group)
            zs = [forward(q,batch_of_one(w),false) for q,n,w,e in group]
        for (q,n,w,e),z in zip(group,zs): results[q][n] = z[0]
    return {q:named_pair(outputs=results[q],prediction=decode(q,same_raw_record,windows[q],results[q])) for q in tasks}

choose_service(registry, base, portfolios, validation_groups, allowed_per_task, p95_limit_ms, load, fallback, fixtures_by_task):
    # Each portfolio is a tuple (one separately selected candidate per task, k).
    # Validation groups carry arrival offsets in seconds from the first group, raw inputs and golds per task.
    # load fixes concurrent worker count, warmup passes and measured replay count across all portfolios.
    feasible = []
    for task_versions,k in portfolios:
        published = [publish(registry,t.spec.id,t,fixtures_by_task[t.spec.id]) for t in task_versions]
        bundles = [registry.resolve_exact_version(v) for v in published]
        tasks = [open_task(registry.base(b.M.base_hash),b) for b in bundles]
        require every q.source_hash==hash(base) for q in tasks
        require validation_groups nonempty
        audit = fresh_zero_counters(shared_groups,individual_windows)
        pairs = {q:[] for q in tasks}
        replay = []
        for offset_seconds, raw, gold_by_task in validation_groups:
            active = [q for q in tasks if q.spec.id in gold_by_task]
            require active nonempty
            replay.append((offset_seconds,active,raw))
            grouped = serve_group(base,active,raw,k,audit)
            for q in active:
                one = predict_raw(q,raw)
                require one valid and grouped[q].prediction valid
                require finite_elementwise_close(one.outputs,grouped[q].outputs)
                require equivalent_decoded(one.prediction,grouped[q].prediction,q.spec)
                pairs[q].append((grouped[q].prediction,gold_by_task[q.spec.id]))
        require nonempty(pairs[q]) for every task q
        if k>0 and audit.shared_groups==0: continue    # no reusable prefix in this workload
        record(audit.shared_groups,audit.individual_windows)
        scores = {q:score_pairs(pairs[q],q.spec.dev_metric,q.spec) for q in tasks}
        if every score is finite and at least allowed_per_task[q.spec.id]:
            one_group = lambda active,raw: serve_group(base,active,raw,k)
            median_ms,p95_ms,groups_per_s = time_service(one_group,replay,load)
            if all_finite(median_ms,p95_ms,groups_per_s) and p95_ms<=p95_limit_ms:
                feasible.append((median_ms,-groups_per_s,published,k))
    if feasible empty: return fallback
    return version_refs_and_depth(first_min(feasible,keys=[median_ms,negative_groups_per_s]))

time_service(one_group, replay, load):
    require nonempty(replay) and load.workers>=1 and load.warmup_passes>=1 and load.measured_passes>=1
    require first arrival offset is zero and offsets are nondecreasing
    pool = fixed_concurrency_worker_pool(load.workers)
    samples_ms = []; total_wall_s = 0; total_groups = 0
    for run in range(load.warmup_passes + load.measured_passes):
        # Start each pass with a drained pool. Use a monotonic wall clock in seconds.
        origin = clock(); pending = []
        for offset,active,raw in replay:
            arrival = origin+offset; wait_until(arrival)
            def run_one(active=active,raw=raw):
                result = one_group(active,raw)
                wait_for_this_request_device_work_and_decoded_output(result)
                return clock()
            pending.append((arrival,pool.enqueue(run_one)))  # enqueue promptly even when workers are busy
        ends = [(arrival,future.join()) for arrival,future in pending]
        if run >= load.warmup_passes:
            samples_ms.extend(1000*(end-arrival) for arrival,end in ends)
            total_wall_s += max(end for arrival,end in ends)-origin
            total_groups += len(ends)
    require total_wall_s>0 and all_finite(samples_ms)
    times = sorted(samples_ms); N = len(times)
    return median(times), times[ceil(0.95*N)-1], total_groups/total_wall_s
```

A task whose embedding normalization shifts channel 0 by one will give a different attention input even when both early adapter projections are removed. The branch-only arm must take the individual path. Once both branches and private early norms are absent, the lower encoder is the same deterministic function of identical packed features. For two eligible tasks, compute it once, fan out into the two upper stacks and compare both raw window outputs and final predictions with individual calls, including distinct label orderings, lengths and overlap windows. No shared work follows from equal original strings alone. Different tokenization, segment packing or truncation can create different keys.

Rücklé et al. measured Houlsby-style training step rates of 1.33–1.53 times full tuning and inference rates of 0.94–0.96 times full tuning in four BERT Base batch/length configurations. Their AdapterDrop results include a 39% speedup for eight simultaneous tasks with the first five layers' adapters removed. This later engineering result concerns a different implementation. The private original normalizations make exact sharing conditional here. From the eligible validation candidates, benchmark real request groups at the required batch sizes and concurrency, with warmup, identical dtype and realistic input-length distributions. Compare individual, grouped execution with no reusable prefixes, and shared-prefix execution; record median and tail latency, throughput, private bytes and per-task validation scores. Each sample times one raw request group from scheduled arrival to completion of all its task outputs, including queueing. The selector enforces every task’s score floor and the group p95 latency limit, minimizes median group latency, then breaks ties by completed request groups per second. It retains the original service if no candidate qualifies. Report the sealed version once on held-out examples. Include cold loads and cache accounting separately if task switching dominates. No speedup or recovery quality was measured here. [AdapterDrop, Tables 1–2](https://aclanthology.org/2021.emnlp-main.626.pdf)

### Porting to a different library

The later Adapters library maps `houlsby` to `DoubleSeqBnConfig`. It preserves the two sites and post-residual host norm. The preset chooses swish, reduction factor 16 (width 48 at $d=768$), and inherits the BERT-style untruncated normal initializer with scale 0.02. The optional initializer called `houlsby` separately uses truncated 0.01. The single-site `SeqBnConfig` instead attaches only at the feed-forward output and uses ReLU and different host-normalization settings. Standard adapter training freezes the base and re-enables the named modules; it does not automatically train and store independent copies of the original stem/block norms. For a faithful port choose explicit width, GELU approximation, scale, dropout placement, private affine copies and checkpoint transposition. Compare a fixed token batch layer by layer, then check a raw sentence's output and the gradient to the first adapter. A matching preset name alone leaves several experimental differences. [Later configuration](https://github.com/adapter-hub/adapters/blob/53a1ea164c07498be7d522aed96c9e600aa3b38b/src/adapters/configuration/adapter_config.py#L282-L337) · [Weights and calls](https://github.com/adapter-hub/adapters/blob/53a1ea164c07498be7d522aed96c9e600aa3b38b/src/adapters/methods/modeling.py#L120-L258) · [Training switch](https://github.com/adapter-hub/adapters/blob/53a1ea164c07498be7d522aed96c9e600aa3b38b/src/adapters/model_mixin.py#L579-L617)

## Limits and review status

Early trainable normalization or adapters require gradients through later frozen operations. Parameter isolation saves optimizer storage and many weight-gradient calculations. It does not eliminate the encoder's forward activations, attention cost, or the intermediates needed for input gradients. The nonlinear branch cannot generally be folded into one frozen linear projection. A truly frozen shared prefix can release its training graph, though its boundary state is still needed by a trainable suffix. Measure peak memory and time on the intended sequence length. A new language, domain or checkpoint may have a different width/score tradeoff. Use task-specific evidence from a head-only, norm-only, top-block and full baseline with the same splits, checkpoint and declared search budget.

The public sources do not recover every task's exact selected seed, all preprocessing and epoch/selection decisions for the historical regression and span runs, or a released compact multitask artifact. The port, serialization and shared-prefix conversion above are engineering procedures; their numerical benefits require implementation and data. Independent documentary review is recorded against the complete manuscript hash. Source record
