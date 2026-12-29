# DoRA: learning the magnitude and direction of a pretrained weight

## What to take from the paper

Weight-Decomposed Low-Rank Adaptation (DoRA) is worth considering when a frozen projection needs a different output scale as well as a change of direction. Each output has its own learned scalar. Low-rank factors steer the vector that feeds that output. This can change a weight matrix in ways that an additive update of the same rank cannot. For example, independent rescaling of every row of an identity matrix can produce a full-rank difference from the base even with no change of direction. Dense export still gives one ordinary linear layer. This argument establishes a difference in what the two parameterizations represent. Whether the extra freedom helps a task depends on its data and training budget. [Liu et al., ICML 2024, §§3–5](https://proceedings.mlr.press/v235/liu24bn.html)

The predecessor, Low-Rank Adaptation (LoRA), freezes a pretrained matrix and adds a scaled low-rank product. Weight normalization supplied the earlier idea of a scalar times a unit vector. DoRA starts from the pretrained function, keeps the large direction matrix frozen and learns a factored change *inside* its normalization. Simply adding an output gain after an affine layer would scale its bias as well and give different gradients. [Original LoRA](https://openreview.net/forum?id=nZeVKeeFYf9) · [Weight normalization](https://arxiv.org/abs/1602.07868)

## What the comparisons establish

Figure 1 joins the frozen directional base, learned factors and learned magnitude into one weight at export. Figure 2 plots the mean angular change $1-\cos\theta$ across vectors on the horizontal axis and the mean absolute magnitude change on the vertical axis for query matrices in VL-BART, the vision-language backbone. Colors identify layers, symbols identify checkpoints, and each panel has its own scale. The paper reports correlations of $-0.62$, $0.83$ and $-0.31$ for full tuning, LoRA and DoRA respectively. Figure 6 repeats the comparison for values. Pooled correlations can change with layer or training stage. They motivate a mechanism but cannot tell whether matching a slope causes higher accuracy. [§3, Figures 2 and 6](https://proceedings.mlr.press/v235/liu24bn.html)

Table 1 reports a 3.7 percentage-point mean advantage over LoRA on eight commonsense tests for LLaMA-7B at the compared rank. The Table 1 comparison is 78.4 versus an imported 74.7 baseline. The separate Table 6 granularity and Table 7 memory experiments list 78.1 for their full DoRA row. The mixture, targeted matrices and evaluation matter. The authors adjusted the learning rate and added output scalars. Figure 4 sweeps rank and Table 6 moves directional updates to selected projections while retaining scalar gains elsewhere. Test magnitude-only, direction-only, ordinary LoRA and both together with equal tuning effort and the same targets before attributing a gain to independent radial motion. Table 7 isolates a different choice: detaching the denominator reduced reported LLaMA-7B memory from 37.3 to 28.2 GB while mean accuracy changed from 78.3 to 78.1. The exact-gradient explanation and the memory-saving run describe different backward passes. [Tables 1, 6–8 and 15](https://proceedings.mlr.press/v235/liu24bn.html)

### Recreate the magnitude–direction plot

Inputs: reference and checkpoint **effective** weights in the same canonical layout, with the same ordered output features for each layer. Use the frozen reference for every time point. Read the export defined below for adapters. Never apply this to one factor in isolation.

~~~text
for method in [full_tuning, LoRA, DoRA]:
    points = []
    for t in saved_checkpoints[method]:
        for layer in selected_query_layers:
            R = base[layer]; ck = saved[method,t,layer]
            if method == full_tuning: E = ck.trained_weight
            if method == LoRA: E = R + ck.s * (ck.B @ ck.A)
            if method == DoRA: E = export_copy(ck).weight  # use analysis precision throughout
            a = row_norms(R); b = row_norms(E)
            require same_shape(R, E) and all(a > 0) and all(b > 0)
            angular = 1 - row_sum((R / a[:,none]) * (E / b[:,none]))
            points.append((layer, t, mean(angular), mean(abs(b-a))))
    plot_x_y(points, x=angular_mean, y=magnitude_mean, color=layer, marker=t)
    report Pearson(x_values(points), y_values(points)) if both vary else undefined
~~~

For a row $(1,0)$ changing to $(0,2)$, both plotted coordinates are one. Changing to $(2,0)$ gives angular change zero and magnitude change one. Repeat separately for values and distinguish pooled correlation from the within-layer trajectory.

## Implement a projection and its caller

Use row-major weights $W_0\in\mathbb R^{o\times i}$ and row-vector inputs $X\in\mathbb R^{n\times i}$. The paper writes the same operation with one output per column. Let $A\in\mathbb R^{r\times i}$, $B\in\mathbb R^{o\times r}$, $s=\alpha/r$, and $V=W_0+sBA$. Row $j$ of the export is $m_j V_j/\lVert V_j\rVert_2$. The signed scalar $m_j$ starts at the norm and remains unconstrained in the release. For a magnitude-only projection take $V=W_0$ and omit the factors. Bias stays outside the scaling. The release uses dropout on the *correction* and shares its mask across both correction terms. [Author initialization and linear layer](https://github.com/NVlabs/DoRA/blob/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/peft/src/peft/tuners/dora.py#L226-L249) · [Forward](https://github.com/NVlabs/DoRA/blob/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/peft/src/peft/tuners/dora.py#L411-L450)

Inputs: a canonical floating-point base and optional bias, a list of selected layer names, rank, scaling and dropout. A transposed storage layout is converted once to this orientation and converted back on export. A zero or nonfinite row norm has no unit direction here. Reject that conversion or supply a separately tested zero-row policy. Use widened accumulators for norms.

~~~text
attach(W0, bias, kind, rank, alpha):
    n = sqrt(sum(square(float32(W0)), axis=input))
    require all_finite(n) and all(n > 0)
    m = parameter(copy(n))
    if kind == "magnitude only":
        return (frozen(W0), frozen(bias), m, none, none, 0)
    require rank >= 1
    A = parameter(kaiming_uniform(rank, W0.cols))
    B = parameter(zeros(W0.rows, rank))
    return (frozen(W0), frozen(bias), m, A, B, alpha / rank)

project(X, state, training, dropout_rate, simple):
    W, bias, m, A, B, s = state
    V = W if A is none else W + s * (B @ A)
    n = sqrt(sum(square(float32(V)), axis=input))
    require all_finite(n) and all(n > 0)
    g = m / (stop_gradient(n) if simple else n)
    U = inverted_dropout(X, dropout_rate) if training else X
    correction = (U @ transpose(W)) * (g - 1)
    if A is not none:
        correction += ((U @ transpose(A)) @ transpose(B)) * (s * g)
    return X @ transpose(W) + correction + bias_or_zero(bias)

export_copy(state):
    W, b, m, A, B, s = state
    V = W if A is none else W + s * (B @ A)
    n = sqrt(sum(square(float32(V)), axis=input))
    require all_finite(n) and all(n > 0)
    M = (m / n)[:, none] * V
    require all_finite(M)
    Md = cast_to_deployment_type(M); bd = cast_if_present(b)
    require all_finite(Md) and (bd is none or all_finite(bd))
    return dense_layer(Md, bd)
~~~

Take one row $W_0=(3,4)$, $m=10$, a zero factor product, bias $2$, and $x=(1,0)$. At evaluation the unmerged and exported layer both return $8$. Scaling the bias would return $10$. With $m=5$ at initialization, output equals the original $5$ for every dropout mask. For a scalar loss with upstream **weight** derivative $h$, the full gradient to a row of $V$ is $(m/n)(h-u\langle u,h\rangle)$ where $u=V/n$. The detached version gives $(m/n)h$. When $h=u$, the first is zero and the second is radial. Both give $\partial L/\partial m=\langle h,u\rangle$ in the deterministic weight computation. $B=0$ initially blocks the task gradient to $A$, while $B$ and $m$ can move on the first step. Weight decay may still move $A$. A frozen matrix can carry gradients to inputs. The release defaults to the detached variant and §4.3 uses it in subsequent experiments.

Inputs: a causal language model and a supervised token stream. This portable caller illustrates the complete training and inference path. The eight-task scoring and decoding prompts belong to the experiment. Only eligible answer targets contribute to this example.

~~~text
freeze all existing backbone and head parameters without detaching their hidden states
for each named projection selected in backbone:
    replace projection with attach(original_W, original_bias, chosen_kind, r, alpha)
bind project at every attached layer to its state, dropout_rate and simple flag
opt = AdamW(exactly the newly attached trainable parameters)
for logical_batch in scheduled_batches:
    opt.zero_grad()
    total = count_valid_shifted_answer_targets(logical_batch)
    if total == 0: continue
    for tokens, valid in logical_batch:
        logits = model(tokens, selected_layer_forward=project, training=true)
        L = sum(cross_entropy(logits[:, :-1][valid], tokens[:, 1:][valid])) / total
        backward(L)
    candidate, slots = opt.propose_without_committing()
    good = all_finite(gradients, candidate, slots)
    for selected layer in candidate:
        Vnext = layer.W if layer.A is none else layer.W + layer.s * (layer.B @ layer.A)
        norms = row_norms_in_float32(Vnext)
        good = good and all_finite(norms) and all(norms > 0)
    if good: opt.commit(candidate, slots); schedule.advance()
    else: discard(candidate, slots); keep_previous_parameters_and_schedule()
save(base_id, target_names, modes, A_B_m, alpha, biases_if_trained,
     simple_flag, dropout_rate, orientation, tokenizer, optimizer_slots, schedule_step, data_cursor, random_state)
deploy = copy_model_with_each_selected_projection_replaced_by(export_copy)
for prefix in test_prompts:
    while generated_length < limit:
        t = argmax(deploy(prefix)[last_real_position])
        if t == eos: break
        prefix.append(t)
    emit(decoded_generated_suffix(prefix))
~~~

Here each mask indexes the aligned next-token targets with padding and prompt positions excluded. Normalize by the count across all microbatches and workers. For gradient averaging across workers, multiply each local sum by the worker count before the global mean, or sum gradients directly and divide once. Preserve token counts and the scheduler clock on resume. Before deploying a rounded export, compare its logits and generated tokens to dropout-off unmerged inference. The author layer handles merge on entering evaluation and has restrictions on reversing the transition. An immutable export copy avoids corrupting a training checkpoint or applying a merge twice. [Training/evaluation transition](https://github.com/NVlabs/DoRA/blob/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/peft/src/peft/tuners/dora.py#L381-L410)

The author's commonsense launcher leaves training on prompt tokens enabled and the scorer uses four-beam generation. For an exact comparison with Table 1 keep the benchmark templates, case-sensitive answer extraction and per-task denominators. For each test case, take the response after the instruction delimiter, find the first matching task label (for example, lowercase true or false for BoolQ), or the empty string on no match. Count exact matches separately on each task and take the unweighted mean of eight accuracies. The masked-loss greedy caller above illustrates deployment under a different contract. [Training](https://github.com/NVlabs/DoRA/blob/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/finetune.py) · [Evaluation](https://github.com/NVlabs/DoRA/blob/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/commonsense_reasoning/commonsense_evaluate.py)

### Share the directional basis across layers

DVoRA substitutes Vector-based Random Matrix Adaptation (VeRA) inside the direction. Table 5 compares GPT-4 ratings on 80 multi-turn MT-Bench questions after tuning on 10,000 cleaned Alpaca examples. On LLaMA-7B the reported scores are 4.3 for VeRA and 5.0 for DVoRA, versus 5.1 for LoRA and 5.5 for DoRA. Table 11 uses different ranks and learning rates between the two adapter families. A judge score on generated answers leaves room for format and evaluator effects. The authors identify a release restriction on the original DVoRA code. The following construction gives one implementable, paper-derived interpretation. [Author release note](https://github.com/NVlabs/DoRA/tree/7e2f10abbe8efe212c8fca1d983ae1d04ef13a18/instruction_tuning_dvora) · [VeRA](https://arxiv.org/abs/2310.11454)

Inputs: a shape-compatible group of layers, rank, two saved shared random matrices and per-layer scale vectors. For mixed widths use documented slices of a common maximum-sized pair or independent shape groups and identify that choice. This deterministic variant uses zero dropout as in Table 11.

~~~text
P, Q = frozen_random_matrices_once(out_size, rank, in_size)  # P[out,rank], Q[rank,in]
for layer in group:
    c[layer] = trainable(zeros(out_size))
    d[layer] = trainable(full(rank, 0.1))   # proposed nonzero starting scale
    m[layer] = trainable(row_norms(layer.W))
dvora(layer, X, export):
    delta = (c[layer][:,none] * P) @ (d[layer][:,none] * Q)
    V = layer.W + delta
    n = row_norms_in_float32(V)
    require all_finite(n) and all(n > 0)
    E = (m[layer] / (stop_gradient(n) if simple else n))[:,none] * V
    if export: return dense_layer(E, layer.bias)
    return X @ E.T + bias_or_zero(layer.bias)
~~~

Call this projection in the same host training loop, optimize only the separate $c,d,m$ vectors per layer, and apply the same candidate norm check to the proposed $V$. Save the shared matrices exactly once with their slicing convention. At initialization $c=0$ preserves the base and blocks the first task gradient to $d$ while $c$ and $m$ can learn. For $P=Q=[1]$, base $[2]$, unit input, positive $V$ and magnitude two, the deterministic output remains two even as a positive directional update changes $V$; this one-dimensional case cannot establish an angular benefit. Exact versus detached normalization gives different gradients here too.

## Modify the structure and training together

The language experiments in Table 8 use query, key, value, up and down projections, ranks 16 or 32, $\alpha=2r$, dropout 0.05, AdamW, linear scheduling, 100 warmup steps and three epochs. For LLaMA-7B the listed rates are $2\cdot10^{-4}$ and $10^{-4}$ at ranks 16 and 32. Preserve the token budget and compare unchanged settings first. Then allocate the same search budget to both methods. Use a smaller peak rate or longer warmup if the magnitude ratios spike early. Inspect per-layer relative factor updates, held-out target accuracy and retention alongside training loss. Ratios near one with zero factor gradients suggest a wiring or mask problem. [Appendix A.3](https://proceedings.mlr.press/v235/liu24bn.html)

For a **magnitude-only feed-forward projection** with full DoRA in attention, select the module kind at attachment; only $m$ learns at that feed-forward site. At a fresh conversion its first output equals the old one. Removing existing trained direction factors changes the function unless rows are collinear with the original ones. To preserve a trained checkpoint at the switch, require finite nonzero effective row norms, then take the current effective matrix as a *new frozen base*, start $m$ at its row norms, reset that layer's optimizer slots, and keep the layer on the same input path. This preserves deterministic evaluation. A training mask can remove the old correction while the new base still contributes its full output, so stochastic training and optimizer moments do not carry over. This costs a task-specific dense base. In a shared-base deployment, evaluate the lossy replacement explicitly. Tune the magnitude group relative to attention factors at equal validation cost. Reject the restriction when directional residuals and a matched accuracy loss persist. [Table 6](https://proceedings.mlr.press/v235/liu24bn.html)

For a vision encoder the same rowwise rule applies to a fixed-width linear patch or attention projection. Freeze the base and carry its input preprocessing. For a convolution, a proposed extension flattens each output filter over its incident input channels and spatial coordinates within its own group, applies the formula and reshapes back. An activation-dependent normalization layer or a newly introduced class with no pretrained direction cannot be converted by the same row rule. A quantized base also changes the starting matrix: initialize against its decoded values, budget for the dense norm calculation, and measure error after any requantization. Figure 5 reports quantized experiments, and Figures 8–9 show selected image generations. Neither supplies a dense-export equivalence guarantee for quantized arithmetic. [§6 and Appendix A.8](https://proceedings.mlr.press/v235/liu24bn.html)

## A limit worth addressing

Forming $BA$ for norms can consume a dense output-by-input temporary even though the task checkpoint stores only $r(i+o)+o$ scalars. Denominator detachment in §4.3 still forms the forward norms. A proposed tiled training forward can process disjoint output rows to cap temporary storage. In training keep the same dropout sample and norm-gradient choice across all tiles. Gradient checkpointing can trade recomputation for retention of tile intermediates. This proposal limits forward scratch space; whole-update savings depend on the compiler and autograd.

~~~text
U = inverted_dropout(X, p) if training else X
for J in contiguous_disjoint_output_tiles:
    Vj = W[J] if A is none else W[J] + s * (B[J] @ A)
    nj = sqrt(sum(square(float32(Vj)), axis=input))
    require all_finite(nj) and all(nj > 0)
    gj = m[J] / (stop_gradient(nj) if simple else nj)
    Y[:, J] = X @ W[J].T + (U @ W[J].T) * (gj - 1)
    if A is not none: Y[:, J] += ((U @ A.T) @ B[J].T) * (s * gj)
    if b is not none: Y[:, J] += b[J]
return Y
~~~

Compare outputs and gradients to the full layer with fixed masks, precision and batches, then measure peak memory *through the optimizer step* and elapsed time including validation and export. Thin tiles may increase launch overhead. This study did not train or time a model. The authors' separate vision-language and diffusion recipes require their own data and scorers.

Source and figure record
