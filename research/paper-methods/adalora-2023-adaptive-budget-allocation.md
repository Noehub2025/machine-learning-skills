# AdaLoRA: allocating low-rank adaptation capacity during training

## What decision this changes

Adaptive Low-Rank Adaptation (AdaLoRA) learns where to spend a limited number of rank-one updates. Start with extra candidate directions in each selected projection, use the downstream gradient to rank them across all projections, then train with the final allocation. This is useful when a compact task-specific checkpoint matters and the right distribution across layers is unknown. Plan for the wider starting model during training. A rank count measures storage faithfully only when the retained directions have comparable dimensions. [Zhang et al., ICLR 2023, §§3–4 and Appendix H](https://arxiv.org/pdf/2303.10512v2)

Low-Rank Adaptation (LoRA) trains an additive matrix product at a fixed configured rank. AdaLoRA inserts a trainable signed coefficient between each pair of factor vectors and regularizes the factors toward orthogonality. These are *SVD-like* coordinates: no matrix singular value decomposition runs at each step, and training does not enforce exact orthogonality, sorted coefficients or nonnegative values. The earlier PLATON work estimates sensitivity and uncertainty for individual weights. AdaLoRA aggregates entry scores across a whole triplet so one decision changes a rank budget. The [PiSSA report](pissa-2024-principal-singular-adaptation.md) describes a different use of singular vectors, where the basis comes from the pretrained weight at conversion. [LoRA](https://openreview.net/forum?id=nZeVKeeFYf9) · [PLATON](https://arxiv.org/abs/2206.12562) · [AdaLoRA, Eqs. 3–11](https://arxiv.org/pdf/2303.10512v2)

## Evidence and diagrams

Figure 1 compares selected projection types and layer ranges under the same nominal budget. It motivates unequal allocation without prescribing which modules to favor on a new task. Figure 2 plots development performance against parameter share for natural language inference, span extraction and summarization. Their vertical axes measure different quantities. Figure 3 shows the final rank per projection and layer on one DeBERTaV3-base/MNLI run. Dark cells show the outcome of a particular training history. Figure 4 tracks deviations of the Gram matrices from identity, supporting approximate orthogonality. Neither heatmap nor regularizer plot establishes that every retained direction was necessary. [Figures 1–4, Algorithm 1 and Appendix G](https://arxiv.org/pdf/2303.10512v2)

Table 1 reports 87.36% accuracy on the RTE development set at about 0.3 million nominal adaptation parameters. Table 2 reports span exact match and F1, and Table 3 reports summarization metrics. Tables 4–5 compare pruning ordinary LoRA, sensitivity alone, coefficient magnitude, the SVD-like factorization and removal of the regularizer. These comparisons support the joint recipe on the tested tasks. They do not isolate the value of learned allocation from early overcapacity in every comparison. Give a uniform-rank baseline and a fixed nonuniform baseline the same target modules, optimizer search and token budget. Also compare adaptive search with training from scratch on its selected pattern and report the cost of discovering that pattern. Appendix H describes an 11% overhead on MNLI and a 16% overhead on SQuADv2. Table 15 labels its second block SST-2 and shows roughly 71 versus 60–61 minutes per epoch there. The second task identity is unresolved. Treat the rows as evidence of training overhead on this setup and do not assign that second measurement confidently to either dataset. [§4, Tables 1–5 and 15](https://arxiv.org/pdf/2303.10512v2)

## Build the trainable layer

Inputs: selected base weight $W\in\mathbb R^{o\times i}$, row-input matrix $X$, frozen bias $b$, and starting rank $r_0>0$. The author code calls the factors B, E and A. Here $P\in\mathbb R^{o\times r_0}$, $e\in\mathbb R^{r_0}$ and $Q\in\mathbb R^{r_0\times i}$. The scale is stored at attachment. The pinned author's allocator does not change the layer's rank denominator when it counts surviving slots.

~~~text
attach(W,b,r0,alpha,p):
    require 0 < r0 <= min(W.shape)
    P = parameter(normal(0,0.02,[W.rows,r0]))
    Q = parameter(normal(0,0.02,[r0,W.cols]))
    e = parameter(zeros(r0))
    s = (alpha if alpha > 0 else r0) / (r0 + 1e-5)
    return (frozen(W),frozen(b),P,e,Q,s,p)

project(X,L,training):
    U = inverted_dropout(X,L.p) if training else X
    hidden = (U @ L.Q.T) * L.e
    return X @ L.W.T + bias_or_zero(L.b) + L.s * (hidden @ L.P.T)

orth_penalty(layers, version):
    penalties = []
    for L in layers:
        for G in [L.P.T @ L.P, L.Q @ L.Q.T]:
            penalties.append(frobenius_norm(G - identity(G.rows)))
    if version == "released average": return mean(penalties)
    return sum(square(penalties))  # sum of the paper's Eq. 4 terms over sites
~~~

A zero $e$ initially preserves the frozen function and suppresses the task gradient to $P,Q$. A nonzero $P,Q$ allows the loss to change $e$, and the orthogonal penalty can already change both factors. The released penalty averages unsquared norms across factor tensors. Eq. 4 gives squared Frobenius norms. The same numeric regularization coefficient multiplies different losses in these two cases. [Paper, Eq. 4](https://arxiv.org/pdf/2303.10512v2) · [Author SVDLinear and regularizer](https://github.com/QingruZhang/AdaLoRA/blob/d10f5ebee16c478fa2f41a44a237b38e8c9b0338/loralib/loralib/adalora.py) · [Experiment trainer](https://github.com/QingruZhang/AdaLoRA/blob/d10f5ebee16c478fa2f41a44a237b38e8c9b0338/NLU/src/transformers/trainer.py#L1520-L1546)

## Score, allocate and update

The starting total is the sum of the allocated ranks across selected matrices. A requested average rank times the site count defines a target total. The score uses the gradient of the entire regularized objective after any clipping, so a vector can gain importance from the orthogonal penalty even when its task gradient is zero. A task-only score changes the method.

Use one entry of each moving statistic per factor entry. For each $P$ column and $Q$ row, average scores within that vector independently, then add the scalar coefficient's score. Do not pool scores over a whole layer, sort coefficient magnitudes or replace the updated running mean with the previous one when computing deviations.

~~~text
refresh_scores(layers, theta_for_scoring, gradients, mean_I, variation, beta1, beta2):
    for L in layers:
        for tensor in [L.P,L.e,L.Q]:
            I = abs(theta_for_scoring[tensor] * gradients[tensor])
            mean_I[tensor] = beta1*mean_I[tensor] + (1-beta1)*I
            variation[tensor] = beta2*variation[tensor] + (1-beta2)*abs(I-mean_I[tensor])
            importance[tensor] = mean_I[tensor] * variation[tensor]
        for k in slots(L):
            score[L.id,k] = importance[L.e][k] + mean(importance[L.P][:,k]) + mean(importance[L.Q][k,:])
    return score, mean_I, variation

released_allocation(t, T, warm, final, every, total, target, scores):
    require T > warm + final and every >= 1 and 0 <= target <= total
    if t <= warm: return none
    if t > T-final: K = target
    else:
        K = floor(target + (total-target)*(1-(t-warm)/(T-final-warm))^3)
        if t mod every != 0: return none
    if K == total: return set(all slot IDs)         # guard missing in original kthvalue call
    cutoff = sorted_ascending(scores.values)[total-K-1]
    return set(id for id in scores if scores[id] > cutoff)
~~~

A tied threshold can keep fewer than $K$ slots. For scores $[1,1,2]$ and $K=2$ the release retains just the last. An exact-budget port can sort by descending score then stable (layer name, slot index), and take the first $K$. Record which rule generated a checkpoint. Using a strict causal ordering also matters: with $\beta_1=\beta_2=0.5$, zero running statistics and instantaneous sensitivity $4$, the new mean is $2$, variation is $1$, and scalar score is $2$. Comparing to the previous mean would double that score.

Inputs: labeled examples for a classification task, a pretrained encoder, a trainable task head, trainable factors and AdamW. The classification caller illustrates one task. The paper also uses inherited span heads and autoregressive summarization decoders. Reuse each task's established prediction rule with the adapted projection. Per-step loss uses the effective batch. In distributed training, sum loss numerators and counts or correctly scale local gradients, and share one global mask.

~~~text
freeze encoder; attach selected projections; configure task head for classes
opt = AdamW(trainable_factors + task_head)
t = 0; mean_I = variation = separate_zero_tensors_like(all_factors)
scores = zeros_for_all_slots; last_keep = all_slot_ids
while t < T:
    clear_gradients(); batch = next_logical_batch_or_stop_with_incomplete_status()
    logits = head(encoder(batch.inputs, project=project, training=true).pooled)
    loss = mean(cross_entropy(logits,batch.labels)) + gamma * orth_penalty(layers,"released average")
    g = globally_reduced_unscaled_gradient(loss, opt.parameters)
    g = clip_if_configured(g)
    candidate, slots = opt.propose(g)
    if any_nonfinite(g,candidate,slots): discard_proposal(); continue
    stats = named_copy(mean_I=mean_I, variation=variation, scores=scores)
    if t < T-final:
        stats.scores, stats.mean_I, stats.variation = refresh_scores(
            layers,candidate,g,stats.mean_I,stats.variation,beta1,beta2)
    if any_nonfinite(stats): discard_proposal(); continue  # before sorting scores
    keep = released_allocation(t,T,warm,final,every,total,target,stats.scores)
    if keep is not none:
        for L,k in all_slot_ids:
            if (L,k) not in keep: candidate[L.e][k] = 0
    opt.commit(candidate,slots)
    mean_I = stats.mean_I; variation = stats.variation; scores = stats.scores
    if keep is not none: last_keep = keep
    clear_gradients(); step_lr_schedule(); t += 1
save(unmerged_base_identity, factors, fixed_scales, task_head, target_map,
     opt.slots, t, schedule, mean_I, variation, scores, last_keep,
     rank_schedule_and_mask_policy, dropout, regularizer_mode, label_map, data_and_random_state)
for X,example_ids in evaluation_batches:
    logits = head(encoder(X, project=project, training=false).pooled)
    emit(example_ids, lowest_index_argmax(logits, axis=class))
~~~

A rejected proposal consumes that batch and discards its gradients before the next attempt. The optimizer, allocator and learning-rate state stay at their last accepted values. Stop with a diagnostic if rejections exhaust the data or the configured retry allowance.

Algorithm 1 scores **pre-update** coordinates with their gradients. To implement that version move scoring before parameter proposal and supply the current factors. The released language-understanding trainer clips gradients, updates parameters and the learning-rate schedule, then scores using **post-update** parameters and the still-present gradients. It passes the old zero-based clock, clears gradients and increments the clock afterward. Our finite-step port commits the scheduler only after a valid step. With pre-update coefficient zero, gradient two and proposed coefficient $-0.2$, instantaneous sensitivity is zero before the update and $0.4$ after it. Report the chosen pairing. [Algorithm 1](https://arxiv.org/pdf/2303.10512v2) · [Trainer call order](https://github.com/QingruZhang/AdaLoRA/blob/d10f5ebee16c478fa2f41a44a237b38e8c9b0338/NLU/src/transformers/trainer.py#L1090-L1131)

At $t=T-t_f$ the original stops updating scores but only masks if the periodic condition is met. After that boundary it masks every update using the frozen scores. Before the final phase a zeroed coefficient keeps its optimizer slots, may acquire a nonzero gradient and can reappear between mask events. A coefficient with $P=Q=[1]$, $e=0$ and a nonzero upstream derivative can move even while both vectors receive zero task gradient. Do not remove the vectors or apply a persistent gradient mask during the reduction interval. A later PEFT release forces a mask at the boundary, stores a pattern and reapplies it during the last phase. Its checkpoint and clock must be interpreted with that convention. [Author allocator](https://github.com/QingruZhang/AdaLoRA/blob/d10f5ebee16c478fa2f41a44a237b38e8c9b0338/loralib/loralib/adalora.py) · [Later PEFT finalization](https://github.com/huggingface/peft/blob/de88c703065fdd3a05521da1054c0463d16ea33c/src/peft/tuners/adalora/model.py#L314-L351)

## Export, transfer and limits

Inputs: the actual trained tensors with dropout disabled. The export below is valid even if the training run stops between masks. Preserve all nonzero coefficients then, or apply an explicitly labeled pruning operation and check its loss. Save the original scale when compacting.

~~~text
for L in selected_layers:
    ids = [k for k in slots(L) if L.e[k] != 0]
    P1,e1,Q1 = L.P[:,ids],L.e[ids],L.Q[ids,:]
    update = (P1 * e1[none,:]) @ Q1 if len(ids)>0 else zeros_like(L.W)
    M = cast_deploy(L.W + L.s*update)
    require all_finite(M)
    deployed.replace(L.id, dense(M,L.b))
return classifier(deployed, trained_head)
~~~

For $W=[1]$, $P=[2]$, $Q=[3]$, $e=[1]$ and $s=0.5$, unit input gives $4$ with or without merging. If the coefficient is masked, it gives $1$. Keep the original frozen base separate from the export. Verify dropout-off logits in the serving precision before sharing a compact checkpoint. An adapter-only checkpoint needs the head, selected indices, target paths, scale, dtype, orientation and base revision. Exact training continuation also requires the *uncompacted* tensors, both moments of importance, optimizer slots, scheduler, step, sampling order and random states. A count per layer cannot recover the selected indices.

### Deliver a compact adapter

Inputs: a task head, trained unmerged layers, the frozen base identity and a specified serialization format. A lossless export keeps every actually nonzero coefficient. A budget-enforced release may need one additional selection on the saved finite scores. For $T=6$, one final step and a mask interval of four, the final zero-based index is five. It can miss the periodic mask, and no step satisfies the strict final-phase inequality. This is an observable difference from a library that forces finalization. Use the following explicit policy when a deployment contract requires a fixed count or byte ceiling. Changing the final pattern can reduce accuracy and requires validation.

~~~text
package(mode, max_bytes, requested_K):
    header = encode_fixed_fields(base_revision,target_order,scales,orientation,dtypes,
                                 tokenizer_revision,label_map,trained_head,per_layer_counts_space)
    if mode == "lossless": keep = {(L,k) for L,k in all_slot_ids if L.e[k] != 0}
    else:
        require all_finite(scores)
        if mode == "rank": keep = first(requested_K, stable_descending(scores, tie=layer_then_slot))
        if mode == "bytes":
            remaining = max_bytes - len(header)
            require remaining >= 0
            keep = cost_select(scores, remaining, exact_slot_byte_cost)  # selector below
    blob = copy(header)
    for L in target_order:
        ids = sorted(k for (site,k) in keep if site == L)
        set_reserved_count(blob,L,len(ids))
        append_raw(blob, ids, P[L][:,ids], e[L][ids], Q[L][ids,:])
    if mode == "bytes": require len(blob) <= max_bytes
    return blob

restore(blob, matching_base):
    require digest(matching_base) == blob.base_revision
    restored_backbone = copy(matching_base)
    for L in blob.target_order:
        ids,Pc,ec,Qc = read_counted_arrays(blob,L)
        require unique_in_range(ids) and valid_shapes_and_finite(Pc,ec,Qc)
        # All three arrays use the same saved order, including for an empty layer.
        M = cast_deploy(matching_base[L].W + blob.scale[L] * ((Pc * ec[none,:]) @ Qc))
        b = cast_if_present(matching_base[L].bias)
        require all_finite(M) and (b is none or all_finite(b))
        restored_backbone.replace(L,dense(M,b))
    return classifier(restored_backbone, blob.trained_head)
blob = package(chosen_mode, byte_limit, rank_limit)
model = restore(blob, matching_base)
for ids,X in validation_batches: emit(ids, label_map[argmax_class(model(X))])
~~~

With three old slots, retaining indices zero and two preserves exactly their two outer products provided the middle coefficient is zero. Swapping their input rows without also swapping output columns can change each output. With no retained slots the empty product is zero and the original base and bias survive. Before installing a budget-enforced export, compare its held-out logits, predictions and task score to the unmerged end-of-training model on identical examples. Report the cost and accuracy of this final pruning separately.

For the packed binary format assume a fixed-size header including the head and per-layer counts, fixed-width slot IDs and raw contiguous arrays without per-slot padding. One slot costs one ID plus the byte widths of its output column, coefficient and input row. For example a float32 triplet of widths two and three with a four-byte ID costs 28 bytes. Metadata from a tensor container or alignment changes this accounting. Run its actual serializer when enforcing its limit. A representation sorted and compacted identically across all three arrays needs no slot IDs for dense inference, but omitting them changes both the format and its cost.

Section 4 describes $1.5$ times the target as an initial GLUE budget. Appendix C.1 lists initial/target average ranks of 4/2, 6/4 and 12/8, so the smallest example starts at twice its target. The paper used smoothing coefficients $0.85$ and a search over the regularizer. The RTE and MNLI schedules differ substantially in Table 8, including masking every step versus every hundred. As a starting experiment preserve the optimizer and total updates of a tuned fixed-rank run. Align the learning-rate warmup and peak with the period in which scores mature, then allow enough steps after finalization. Choose peak rate and regularization jointly with the penalty convention. Track allocation turnover, per-site score ties, orthogonality loss, best held-out task score and full-update memory. If slots collapse to ties before task loss improves, postpone pruning or lengthen smoothing history under the same total budget. In a low-data vision classifier with fixed class labels and a trainable head and comparable projection widths, this is a plausible transfer. Inspect held-out performance against uniform-rank tuning. A frozen inference-only service without task gradients cannot learn an allocation from requests alone.

### Start from an existing LoRA adapter

For a trained low-rank branch in evaluation mode, a portable conversion can preserve its initial output while opening new rank slots. Take a thin singular value decomposition of the old **scaled update** once. A thin QR factorization of both old factors followed by an SVD of their small core is equivalent. Copy the retained directions into the larger bank, complete their orthonormal bases, and start the additional coefficients at zero. An uninitialized task head or a moved target layer would break the end-to-end preservation.

~~~text
D = old_scale * (old_up @ old_down)
U, sigma, Vt = compact_svd(D)
k = number_of_retained_positive_values(sigma, declared_tolerance)
require k <= new_r0 <= min(D.shape) and new_scale > 0
P = orthonormal_complete_columns(U[:,:k], new_r0)
Q = orthonormal_complete_columns(Vt[:k,:].T, new_r0).T
e = concat(sigma[:k] / new_scale, zeros(new_r0-k))
install P,e,Q in the same frozen projection with the new scale
reset adapter optimizer moments and importance averages; retain the task head
return host_with_new_projection
~~~

The deterministic discrepancy is the truncated singular tail plus storage rounding. For $D=\operatorname{diag}(2,0)$ and new scale $2$, the coefficient vector $(1,0)$ reconstructs $D$. The old first direction can move immediately. An added coefficient has a gradient only if the task gradient has a component in its rank-one direction. Initialize new vectors independently of each other through basis completion. Warm up the importance estimator before the first mask and compare unchanged-recipe performance with equal-budget retuning. Require dropout-off equality within precision when all directions survive, or measure task-logit error when truncating. When all nonzero directions survive, reusing identical input dropout on the whole branch also preserves its stochastic function in exact arithmetic. If any positive singular tail is dropped, compare masked outputs under common random masks as well as deterministic outputs. Even under exact preservation, the optimizer trajectory changes with parameterization. This transfer has not been benchmarked here.

**Different widths require a different budget.** Keeping one triplet costs $c_\ell=i_\ell+o_\ell+1$ stored scalars, plus metadata. For rectangular attention and feed-forward matrices, counting each retained direction equally may exceed a deployment byte limit. A proposed port replaces global thresholding with a cost-aware selector. It retains the original factors and initialization during search. Save the final slot IDs and fixed scale, and apply the same compact export. This greedy selection is feasible rather than generally optimal.

~~~text
cost_select(scores, byte_budget, cost):  # cost[id] is exact bytes per packed slot
    keep = empty_set; remaining = byte_budget
    for id in stable_sort(all_slot_ids, key=(-scores[id]/cost[id], layer_name, slot)):
        if cost[id] <= remaining:
            keep.add(id); remaining -= cost[id]
    return keep   # the mask caller zeros unselected e; compact only after training
~~~

For two candidate slots costing 6 and 3 with scores 7 and 5 and budget 6, density order takes the cheaper slot and leaves capacity idle. An exact knapsack solver would take the more valuable slot, at greater selection cost. Compare greedy, exact selection on small instances and fixed rank at equal **serialized** size, including the head, index arrays and precision. During training the score arrays, factor moments and early extra slots remain allocated; they can dominate savings under a strict training-memory ceiling. The cost-aware change is unmeasured. [Appendices A, C and H](https://arxiv.org/pdf/2303.10512v2)

Source and figure record
