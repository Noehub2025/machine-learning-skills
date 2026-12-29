# RHO-LOSS for choosing which labelled examples to train on

## When extra scoring can pay for itself

A classifier confidently gets a product photo wrong. The seller may have supplied a bad label, or the classifier may still need to learn the difference between two kinds of jacket. **Would a separate classifier trained on other photos give the recorded label a much higher probability?** Reducible Holdout Loss Selection (RHO-LOSS) gives such examples priority. It uses the second model to rank training examples. Only the main classifier serves predictions.

Try it when labelled examples are plentiful, many are noisy or repetitive, and screening a large batch is affordable. First measure how many ordinary training updates one round of screening costs. A reported **18-fold reduction in steps** on Clothing-1M measures progress to a particular accuracy across five architectures. [Figure 1](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=1) gives no elapsed-time ratio. For imbalanced data, choose an acceptable error rate for rare classes before starting. This rule can exclude just the examples that need most attention.

## Where the score comes from

[Kawaguchi and Lu's ordered stochastic gradient descent, Algorithm 1](https://proceedings.mlr.press/v108/kawaguchi20a/kawaguchi20a.pdf#page=2) draws a random candidate batch, keeps the examples with the largest current losses and differentiates their mean loss with regularization. Mindermann and colleagues keep the competition within a batch but subtract an estimate of each example's difficulty. Unlike [reweighting by a temporary step on trusted labels](learning-to-reweight-2018-robust-training.md), this needs no gradient through a trial update. The distinctive engineering choice is to **cache only the difficulty estimate**. Today's mistakes must be scored again as the classifier learns.

Let $D_t$ be the history of examples used in training before update $t$ and $H=(X_H,Y_H)$ a labelled sample from the intended distribution. For one candidate $(x,y)$, [Equations 1–2](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=2) ask which observation would most increase the predictive probability of all the holdout labels. Write $\ell_D(x,y)=-\log p(y\mid x,D)$. Under a coherent Bayesian model with positive probabilities, assume the other side's unlabelled inputs alone convey no further information about the labels on either side, given the corresponding inputs and history. Factor the joint probability of $Y_H,y$ in the two orders. Then

$$
\log p(Y_H\mid X_H,D_t,x,y)-\log p(Y_H\mid X_H,D_t)
=\log\frac{p(y\mid x,D_t,H)}{p(y\mid x,D_t)}
=\ell_{D_t}(x,y)-\ell_{D_t,H}(x,y).
$$

The subtracted holdout term on the left is common to all candidates. For a fixed parameter value and conditionally independent examples, dividing the negative joint log likelihood by the holdout size gives the mean cross-entropy. Integrating shared uncertain parameters can couple examples. The identity concerns probabilistic conditioning. It gives no exact forecast of what one optimizer step will do. A fixed point mass on parameters would not move under ordinary conditioning on a positive-likelihood label.

[Section 3, Algorithm 1 and Appendix E](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=3) make several moves to obtain a cheap rule.

1. Replace posterior predictions with fitted models. Use incremental training instead of refitting to convergence after each acquisition.
2. Drop $D_t$ from the second model's training history. Fit this auxiliary classifier on $H$ and keep it fixed. Its loss on candidate $i$ is the paper's **irreducible loss**, $a_i$. A weak classifier, a distribution shift or an incomplete holdout can all raise this number. A better model may beat this estimate.
3. Use a smaller auxiliary if adequate. For an identical input view, the signed score is $s_i=\ell_t(i)-a_i=\log[p_H(y_i\mid x_i)/p_t(y_i\mid x_i)]$. With a canonical image in the cache and an augmented view in the current loss, the two probabilities condition on different views. This is another approximation.
4. Rank all candidates once and take the highest $k$. This treats interactions between selected examples as small. Two near-duplicates can consume both slots even if a second copy would add little after the first.

A low current loss caps the score since $a_i\geq0$. A bad label can suppress priority when both models struggle. A systematic bad label can still rank first if the auxiliary has learned it. Low prevalence in $H$ can also suppress correct, rare examples. None of these properties is a classifier for label errors. Ordinary top selection changes the distribution of gradients. It uses neither inverse probabilities nor the random omission and reweighting of [InfoBatch](infobatch-2024-dynamic-data-pruning.md).

## What the evidence can distinguish

### The reference is approximate too

On QMNIST with 10% uniform label noise, [Table 1](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=5) compares ranks within candidate batches during the first epoch against two five-member ensembles. Each member has two hidden layers of width 512. The expensive comparison allows up to five epochs of fitting at an acquisition, and includes the holdout in the auxiliary fit. The reported mean Spearman correlations over three seeds are 0.75 for single models, 0.76 after switching to incremental steps, 0.63 after freezing the auxiliary and 0.51 after also reducing its width to 256. These are cumulative variants relative to the reference. They do not give the overlap of the actual top sets. [Appendix E](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=19) uses batches of 1,000, selects 10% and duplicates data fivefold for the later variants to align update counts. Different histories and redundancy complicate attribution. To isolate ranking error, score identical candidate views at a shared target checkpoint with two references, measure selected-set overlap, then separately allow the runs to diverge.

Freezing can change the training trajectory in useful ways. If both losses on a mistaken selection decline together, the priority can stay high. A fixed second term avoids that particular feedback. In [Figure 7 and Appendix D](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=18), on CIFAR-10 with 20% corruption, updating the auxiliary at one hundredth of the target rate eventually raises the selected corruption fraction and lowers auxiliary accuracy. Target final accuracy is 88.6% fixed versus 86.1% updated. This comparison also changes how a biased stream affects the auxiliary. It does not identify repeated selection as the sole cause. [Table 4](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=17) even favors updating for the earlier 60% CIFAR-10 threshold, 13 epochs versus 18. The fixed model reaches 90% in 102 epochs while the updated model misses it.

### Compare like thresholds

In [Table 2](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=8), each entry below gives epochs to a test accuracy and the final accuracy in parentheses. These are means over two to four seeds. The comparison uses the authors' protocols. It does not include a timing measurement.

| Dataset and threshold | Uniform | RHO-LOSS | What matters |
| --- | --- | --- | --- |
| Clothing-1M, 69% | 30 (70%) | 2 (72%) | Longer ResNet-50 comparison. Gradient norm with importance sampling takes 9 (70%). Ranking by current loss alone misses and ends at 65%, negative auxiliary loss alone at 48%. |
| Half CIFAR-10 with 10% label noise, 85% | Missed (85% rounded) | 49 (91%) | The table explicitly marks a miss. Current loss alone finishes at 28%. |
| Half CIFAR-100, 52.5% | 133 (54%) | 77 (61%) | Selection improves the reported threshold count by much less than the headline. |
| CINIC-10, 77.5% | 97 (80%) | 38 (83%) | A separate validation split supplies auxiliary training examples. |
| Half Stanford Sentiment Treebank (SST-2), 90% | 6 (90%) | 3 (92%) | At 82.5%, both take one epoch. |
| Half Corpus of Linguistic Acceptability (CoLA), 75% | 34 (76%) | 3 (80%) | The higher 80% target takes 39 epochs with selection. Uniform misses. |

The orange star in Figure 1 marks the highest uniform mean across the five architectures. Read horizontally to the earlier blue crossing. The ratio for this curve differs from the $30/2$ for the fixed threshold in Table 2. Section 4.4 separately reports a **uniform-to-RHO-LOSS ratio of 2.7 in floating-point operations** for ResNet-50 to reach the best accuracy uniform selection achieved within 50 epochs. The RHO-LOSS count includes training the auxiliary. The paper does not itemize all scoring and evaluation work or supply elapsed times. The ratio cannot be read from Figure 1. [Figures 4–5](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=14) instead put the accuracy target on the horizontal axis. Read steps vertically. The shaded vision ranges cover three seeds and the text bands show standard deviations over at least four. CoLA's uniform curve varies considerably.

[Figure 3](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=7) tracks which examples are selected. With 10% simulated corruption, both auxiliary sizes select a smaller fraction of corrupted rows than uniform. High loss and gradient norm select more. Under the constructed CIFAR-100 imbalance, all members of 20 classes remain but only 6% from the others. RHO-LOSS slightly undersamples the latter relative to uniform. Label correctness, frequency and utility can come apart. The redundancy panel counts examples already classified correctly, even when confidence can improve. Section 4.3 further limits that comparison to epochs below the weakest method's final accuracy. [Figure 6](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=16) contrasts clean digits with uniform, structured and ambiguous noise. Hard-example selection suffers under noise. The [released corruption generator](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/datamodules/datamodules.py#L64-L195) can reassign the same label during random replacement and uses fixed slices of three classes for structured errors. Appendix C describes probabilistic flips of four frequently confused classes. Count actual changes separately from rows flagged by the generator. [Figure 9](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=20) shows weak transfer of several uncertainty rankings from digits to CIFAR-10. Acquisition without a known label solves a different problem.

## Set up the data and models

Use these roles in the portable implementation. **Any label that influences priority is training information.**

- $D$ supplies labelled candidate rows. $H$ supplies a disjoint auxiliary fit when available. For its checkpoint, reserve a small internal portion $U$ from the original auxiliary allocation before fitting. Below, $H$ means the remaining fit portion. In the two-fold version use only $D$ for the auxiliaries and fix their duration in advance.
- $V$ chooses the target checkpoint and any settings. $E$ estimates final performance once after those choices. Split at the unit that can leak information, such as a product, duplicate cluster or conversation. Keep all its views together. Do this before creating augmentations or fitting any transforms. Use a fixed, shared input convention that needs no fitting across folds. Reject overlapping roles, empty required splits, inconsistent label maps and data unavailable at the decision time.
- Split $D$ into two group-disjoint halves for **cross-fitting**, meaning each row gets a prediction from a model fitted on the opposite half. Both halves still train the target. [Figure 2, row 3](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=6) subdivides an existing reduced pool. [Table 3](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=15) uses the full training pool. At 90% on CIFAR-10 it reports 47 versus 177 epochs, with 92.2% versus 90.8% final accuracy for RHO-LOSS and uniform. Splitting one fit into two half-size fits can preserve total examples per pass. Initialization, checkpointing, incomplete batches and actual time need separate accounting.

The paper uses 50,000 extra QMNIST images, halves of the training sets for CIFAR and the two sentence tasks, and a separate 90,000-image CINIC-10 split. Those baselines do not all have access to the auxiliary labels. In Clothing-1M, Section 4 explicitly reuses roughly 10% of the full training pool for auxiliary fitting. This creates in-sample auxiliary scores. A memorized error could receive a low auxiliary loss. Compare disjoint fitting, cross-fitting and that overlapping protocol explicitly if reproducing this distinction. Below, overlap is excluded.

[Appendix B](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=16) specifies the auxiliary checkpoint of lowest loss on $D$. The [tutorial](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/tutorial.ipynb) agrees. This lets candidate labels affect checkpoint choice. The [main script](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/train_irreducible.py#L88-L127) instead fits on the validation loader and passes the **test loader** to the loss monitor. For CIFAR-10 and CIFAR-100, the loader reaches the original test files. For Clothing-1M it reaches the clean test list. The [target script](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/train.py#L120-L148) can also monitor the test set. Selecting either model using test labels would compromise an independent assessment. Historical run overrides are unavailable, so these code paths cannot establish which checkpoints produced the tables. The $U,V,E$ policy above is an explicit safeguard.

### Starting settings and host models

The paper changes which rows enter a standard classifier. The classifier and its ordinary forward pass are inputs to this technique. For the sentence task, [Bidirectional Encoder Representations from Transformers (BERT)](https://arxiv.org/pdf/1810.04805#page=1) names the family.

| Workload | Published starting point and release differences |
| --- | --- |
| Images | Appendix B uses Adam with decoupled weight decay (AdamW), learning rate $10^{-3}$, moment coefficients $(0.9,0.999)$ and decay $0.01$. Select 32 from 320, or 64 from 640 for CINIC-10. The small-image runs train both models with random crop and horizontal flip. Compute the cache once without augmentation. |
| Small images | The modified 18-layer residual network (ResNet-18) uses a $3\times3$, stride-one stem with 64 channels and no initial max pooling. The [released forward](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/models/modules/resnet_cifar.py#L87-L132) keeps a final $4\times4$ average pool despite Appendix B. The [100-class configuration](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/configs/model/large_model/cifar100_resnet.yaml) uses [a separate constructor](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/models/modules/resnet_cifar.py#L152-L159) that replaces the stem, initial max pool and output layer of a library model. A cheaper [convolutional auxiliary](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/models/modules/models.py#L81-L109) applies three unpadded $3\times3$ convolutions of widths 64, 128 and 256, each followed at zero dropout by stride-two max pooling and rectification. Sides go $32\to15\to6\to2$. Flatten 1,024 units, use rectified dense layers of 128 and 256, then task logits. |
| Clothing-1M | Appendix B specifies a randomly initialized ResNet-18 auxiliary and an ImageNet-pretrained ResNet-50 target. The blanket pretraining statement on page 5 is broader. The [constructors](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/models/modules/resnet_c1m.py#L152-L160) replace their final heads with 14 logits from 512 and 2,048 features respectively. The [data module](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/datamodules/datamodules.py#L1190-L1247) samples 100,000 indices for auxiliary fitting without excluding them from the [mixed training list](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/datamodules/clothing1m.py#L23-L42). The auxiliary experiment names `model/model/c1m_resnet18`, absent in that config group. The target example requires selection and checkpoint overrides. |
| Sentences | The paper uses the pretrained [A Lite BERT (ALBERT) v2](https://arxiv.org/pdf/1909.11942#page=2) encoder with all weights trainable, 32 of 320, rate $2\times10^{-5}$ and decay $0.02$. The [language release](https://github.com/OATML/RHO-Loss/blob/bf791104fc7f74c7eaa55335616e74e89c88479e/configs/model/multi_model_nlp.yaml) sets $0.01$ and its [optimizer](https://github.com/OATML/RHO-Loss/blob/bf791104fc7f74c7eaa55335616e74e89c88479e/src/models/MultiModels_nlp.py#L549-L574) exempts names containing `bias` or `LayerNorm.weight`, with its scheduler commented out. The [loader](https://github.com/OATML/RHO-Loss/blob/bf791104fc7f74c7eaa55335616e74e89c88479e/src/datamodules/nlp_datamodules.py#L445-L615) uses even and odd training positions and routes official validation through the test loader for these tasks. Keep each task's cache separate despite the SST-2 argument under CoLA in the main README. |

## Implement the selection and its callers

This is a portable reconstruction of [Algorithm 1](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=3). The comparator, optional moving auxiliary and optional proxy paths share the same training loop so their differences are visible. The quota and exact-view controls below are unmeasured proposals. Complete training on one device first. A classifier specification provides its architecture, initialization or allowed pretrained snapshot and fixed preprocessing. It accepts all stated batch shapes. The example host for small images is the released residual network. There is no learned module between its logits and the loss.

### One row, one label and one view

```text
# Every training row is (id, group, raw, y). id is unique across roles.
# group identifies linked rows. y is an integer in [0,C), C >= 2.
# A task fixes one of these encodings for all its models.
# Images have red, green and blue channels (RGB). Bilinear resizing maps
# output center j to (j+0.5)*input_size/256-0.5 on each axis, with edge
# clamping, floating-point interpolation and no antialias filter.
# Training views use independent draws keyed by seed, phase, pass and id.
# Each "draw" is an independent key, also including purpose and model role.
view(raw, training):
    if task == "small_image":
        x = raw RGB image [3,32,32], byte values
        if training:
            x = crop(zero_pad(x, 4 per side), 32, 32,
                     top=uniform_integer(0..8), left=uniform_integer(0..8))
            if uniform(0,1) < 0.5: x = reverse_width(x)
        if dataset == "CINIC-10":
            mu = [0.47889522,0.47227842,0.43047404]
            sd = [0.24205776,0.23828046,0.25874835]
            return (float(x)/255 - mu)/sd             # per channel
        return (float(x)/255 - 0.5)/0.5
    if task == "clothing":
        x = center_crop(resize_bilinear(raw RGB image, 256, 256), 224, 224)
        if training and uniform(0,1) < 0.5: x = reverse_width(x)
        return (float(x)/255 - [0.485,0.456,0.406]) / [0.229,0.224,0.225]
               # channel-wise, broadcast over height and width
    require task == "sentence"
    ids = [CLS] + tokenizer(raw string, no special tokens)[0:126] + [SEP]
    return (right_pad(ids, length=128, value=PAD),
            [1]*len(ids) + [0]*(128-len(ids)), zeros(128, integer))
            # tokens, attention mask, segment indices for the same sentence

# X is stacked by row, including every field. C logits per example.
# Host.forward is the ordinary trainable classifier. Text uses the pooled
# classification representation and a C-way head. No label is a feature.
# In train mode use that call's batch statistics, update tracked buffers
# and draw fresh dropout masks. In eval use stored statistics, no dropout.
# Calls with grad=false build no gradient graph. Eval is read-only.
losses(M, X, y, mode, grad):
    Z = M.forward(X, mode, grad)                      # [rows,C]
    return logsumexp(Z, axis=classes) - Z[arange(len(y)), y]

# New model states use independent weights and buffers. A specified
# checkpoint loads compatible encoder weights and normalization state.
# Fresh layers use the host initializer. New heads use independent
# Xavier-uniform weights and zero bias. No head is shared across models.
# reset(M) keeps weights and buffers, clears gradients, sets moments
# m,v and update counter t to zero. New models start reset.
# All configurations specify positive fixed rates and nonnegative decay,
# with rate*decay < 1. Bias and normalization parameters get zero decay.
# All other trainable weights use the configured scalar decay.
# All tensors, shapes, variances, denominators, gradients, resulting
# states and metrics must be valid and finite before use or commit.
# Any failure aborts the staged operation and stops this run.
step(M, X, y, rate, decay):
    clear_gradients(M)
    l = losses(M, X, y, train, true)
    g = gradient(sum(l)/len(y), M.trainable_weights)
    t = M.t + 1
    for each trainable parameter w of M, once even if tied:
        m = 0.9*M.m[w] + 0.1*g[w]
        v = 0.999*M.v[w] + 0.001*square(g[w])
        d = 0 if bias_or_normalization(w) else decay
        delta = (m/(1-0.9^t)) / (sqrt(v/(1-0.999^t)) + 1e-8)
        new[w] = (1-rate*d)*w - rate*delta
        new_m[w], new_v[w] = m, v
    set M.weights, M.m, M.v, M.t to new, new_m, new_v, t
    keep the buffers from this training forward
    return M with gradients cleared

evaluate(M, rows):
    require rows nonempty
    total = 0
    for Q in consecutive chunks of rows of at most eval_size:
        X = stack(view(r.raw, false) for r in Q)
        total += sum(losses(M, X, Q.y, eval, false))
    return total/len(rows)
```

The image recipe uses CIFAR normalization or [CINIC-10's per-channel statistics](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/datamodules/datamodules.py#L807-L830). For Clothing-1M the interpolation convention is a tutorial choice. For all hosts, excluding biases and normalization from weight decay is another portable choice. The released vision [auxiliary](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/models/OneModel.py#L104-L110) and [target](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/models/MultiModels.py#L544-L577) pass entire parameter lists to the configured optimizer.

The normalization choice is consequential. Appendix B estimates statistics separately on the candidate batch and the selected batch. The [default training path](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/models/MultiModels.py#L119-L271) scores in training mode without gradients. With ordinary [PyTorch batch normalization](https://github.com/pytorch/pytorch/blob/v1.9.0/torch/nn/modules/batchnorm.py#L124-L168) that can still change running state, including from discarded rows. This reconstruction scores on a disposable copy of the current scorer’s buffers and commits only the selected forward's writes. It preserves the two populations but changes stored state relative to letting both write. For example, from running mean 0 with momentum 0.1, a candidate mean of 10 and a selected mean of 2 give $1.1$ after both writes, versus $0.2$ after the selected write alone. An evaluation-mode scoring ablation instead changes the very ranking when batch statistics or dropout matter.

### Fit the reference and build the lookup

```text
# D,H,U,V,E are immutable lists. D,V,E are nonempty. H,U are either
# both nonempty for external reference fitting or both absent.
# All present roles are group-disjoint. A split is fixed before fitting.
# h, eval_size, auxiliary_passes are positive integers. h is auxiliary
# batch size. For a training pass every chunk must be legal for the host,
# including the last one. Preflight normalization sizes or reject the plan.
fit_aux(F, monitor, role):
    A = new_model(aux_spec, role)
    best = none
    for e in 1..auxiliary_passes:
        for Q in chunks(uniform_permutation(F, role, e), h):
            X = stack(view(r.raw, true) for r in Q)
            A = step(A, X, Q.y, aux_rate, aux_decay)
        if monitor present:
            value = evaluate(A, monitor)
            if best is none or value < best.loss:
                best = (loss=value, snapshot=deep_copy(A))
        checkpoint complete pass state
    if monitor present: A = best.snapshot
    return read_only_eval_snapshot(A.weights, A.buffers)

prepare(D, H, U, split, mode):
    if split == external:
        require H and U present and nonempty
        jobs = [(H, U, D)]
    else:
        require split == cross and H,U absent and mode != moving
        groups = sorted(unique(D.group))
        require len(groups) >= 2
        order = uniform_permutation(groups, split_seed)
        left = set(order[0:floor(len(order)/2)])
        L = rows from D with group in left
        R = remaining rows from D
        jobs = [(L, absent, R), (R, absent, L)]
    cache, refs = empty maps
    for role, (F, monitor, Q) in enumerate(jobs):
        A = fit_aux(F, monitor, role)
        refs[role] = A
        for W in chunks(Q, eval_size):
            X = stack(view(r.raw, false) for r in W)
            a = losses(A, X, W.y, eval, false)
            for j, r in enumerate(W):
                require r.id absent from cache and r.group absent from F.group
                cache[r.id] = (row=r, role=role, loss=a[j])
    require keys(cache) == set(D.id)
    return cache, refs
```

For the two-fold case, take distinct groups with original identifiers $[0,2,4,6]$. Suppose rows at local positions $[0,3]$ form $L$. Fit on identifiers $[0,6]$ and write scores only to keys $[2,4]$. The other model supplies keys $[0,6]$. Sorting candidates later does not change these owners. The [released split builder](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/datamodules/datamodules.py#L278-L318) balances classes by splitting subset positions. Its [merge](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/train_double_irreducible.py#L135-L193) starts with the first model's full scores and overwrites by those positions. For an even-index CIFAR subset, overwriting $[0,3]$ misses key 6. A row the first model saw can keep that model's low loss. Both released fits also use the validation loader for checkpoint choice. The portable two-fold path uses a fixed duration to avoid requiring additional examples for that decision. This indexing example is a static check on the released configuration. The exact implementation behind Table 3 remains unknown.

Persist the cache together with the raw record and label versions, class order, grouping and split manifest, view and tokenizer versions, the auxiliary fitting and checkpoint policy and the source checkpoint identities. An immutable content reference can replace a full row copy. The stored losses are detached scalars. Reuse only after matching all dependencies. A reordering alone is safe with stable keys. New labels require rescoring and may require refitting if they affected an auxiliary. A random corruption experiment must freeze the realized labels before caching. The [released checks](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/utils/utils.py#L337-L385) compare labels and sometimes control images. They cannot generally detect a swap between two examples with the same label.

### Screen candidates and train on the winners

The modes are mutually exclusive. `rho` uses the fixed canonical loss with the changing target. `easy` uses only the negative auxiliary loss. `hard` uses only current loss. `uniform` draws a random subset. `matched` uses the frozen reference on the exact candidate view. `proxy` substitutes a separate trainable model for the current target **only in ranking**. `moving` starts from the external reference and updates it on the same selected rows as the target. It is an incremental comparison motivated by Appendix D, much cheaper than repeated refits on the full history. A separate optional quota protects one designated class.

```text
# t is local to each model. X[j], rows[j], y[j] have the same order.
# copy_for_scoring copies buffers and uses separate randomness from step.
# cache and refs belong to the calling run and remain read-only.
# No gradients through scores, cache, ordering, or the identity lookup.
# priority_class is an optional class and reserve is a nonnegative integer.
# reserve=0 disables the quota. A positive reserve requires a valid class.
rank(rows, X, k, S, mode):
    y = rows.y
    J = [0 .. len(rows)-1]
    if mode == uniform:
        order = uniform_permutation(J, current_pass, chunk_number, "rank")
    else:
        if mode != easy:
            scorer = S.P if mode == proxy else S.T
            current = losses(copy_for_scoring(scorer), X, y, train, false)
        if mode != hard:
            for j in J:
                c = cache[rows[j].id]
                require c.row == rows[j]                # raw identity and label
                if mode in {matched, moving}:
                    A = S.A if mode == moving else refs[c.role]
                    a[j] = losses(A, X[j:j+1], y[j:j+1], eval, false)[0]
                else:
                    a[j] = c.loss
        if mode == hard: score = current
        else if mode == easy: score = -a
        else: score = current - a
        require all scores finite
        order = sort(J, key = (-score[j], j))
    keep = []                                 # with a membership bitmap
    if reserve > 0:
        eligible = [j for j in order if y[j] == priority_class]
        keep = eligible[0:min(k, reserve, len(eligible))]
    for j in order:
        if len(keep) == k: break
        if j not in keep: append j to keep
    return keep

# B is maximum candidate count, b is selected count for a full batch.
# 1 <= b <= B, both integers. A positive tail uses the actual size.
# passes, max_steps, and check_every are positive integers.
# clock_grid=false checks every check_every target updates plus the cap.
# clock_grid=true checks on the first finished update reaching each
# time interval (period>0), plus the cap. Coalesce missed intervals.
# Use a shared origin at trial start. cost() below is synchronized
# monotonic time minus start, including preparation and validation.
# One common validation policy applies to every trial.
# min_accuracy defaults to 0. limits[c] is a maximum error fraction for
# each monitored class c, with at least one true example in V. All bounds
# lie in [0,1]. Empty limits disables class constraints.
# budget is a positive elapsed-time limit or infinity. Use one continuous
# clock per trial including reference preparation, scoring and validation.
# The time at a completed assessment determines checkpoint eligibility.
# Under fastest=true choose the earliest qualifying assessment, otherwise
# use lowest qualifying loss. Ties within runs keep the earlier update.
# Equal keys across runs favor the earlier trial.
# Fields T, P, A have disjoint trainable storage. No concurrent updates.
# Epoch permutations and all draws are reproducible from saved keys.
run(D, H, U, V, split, mode):
    require mode in {rho, easy, hard, uniform, matched, proxy, moving}
    start = synchronized_monotonic_time()
    require all monitored classes represented in V
    require D,V nonempty and group-disjoint from each other and all present H,U
    history = []
    next_time = period if clock_grid else infinity
    if mode not in {uniform, hard}:
        cache, refs = prepare(D, H, U, split, mode)
    S.T = new_model(target_spec, "target")
    if mode == proxy: S.P = new_model(proxy_spec, "proxy")
    if mode == moving: S.A = reset(trainable_copy(refs[0]))
    best = none
    if cost() >= budget: return best, history, 0, cost()
    for e in 1..passes:
        order = uniform_permutation(D, target_seed, e)
        for q, rows in enumerate(chunks(order, B)):
            k = max(1, floor(len(rows)*b/B))
            X = stack(view(r.raw, true) for r in rows)
            Y = rows.y
            J = rank(rows, X, k, S, mode)            # current_pass=e, chunk_number=q
            Xs, ys, ids = X[J], Y[J], rows.id[J]    # gather every input field
            W = deep_copy(S)                        # staged state, no shared buffers
            if mode == proxy:
                W.P = step(W.P, Xs, ys, proxy_rate, proxy_decay)
            if mode == moving:
                W.A = step(W.A, Xs, ys, target_rate/100, aux_decay)
            W.T = step(W.T, Xs, ys, target_rate, target_decay)
            end = (e == passes and last chunk of order) or W.T.t == max_steps
            candidate = best
            now = cost()
            due = (now >= next_time) if clock_grid else (W.T.t mod check_every == 0)
            record = none
            planned_time = next_time
            if end or due or now >= budget:
                value = evaluate(W.T, V)
                output = predict(W.T, V without labels)
                wrong = [int(output[i].class != V[i].y) for i in 0..len(V)-1]
                accuracy = (len(V) - sum(wrong))/len(V)
                ok = accuracy >= min_accuracy
                errors = empty map
                for c in keys(limits):
                    err = mean([wrong[i] for i in 0..len(V)-1 if V[i].y == c])
                    errors[c] = err
                    ok = ok and err <= limits[c]
                elapsed = cost()
                ok = ok and elapsed <= budget
                record = (step=W.T.t, elapsed=elapsed, loss=value, accuracy=accuracy,
                          errors=errors, ok=ok)
                if clock_grid: planned_time = (floor(now/period)+1)*period
                key = elapsed if fastest else value
                if ok and (best is none or key < best.key):
                    candidate = (key=key, model=deep_copy(W.T))
            validate all staged states before committing
            atomically commit S=W, best=candidate, selected ids, next cursor,
                draw state, next_time=planned_time and history append if record exists
            if end or cost() >= budget or (fastest and best is not none):
                return best, history, S.T.t, cost()

predict(T, queries):
    answers = []
    for Q in consecutive chunks of queries of at most eval_size:
        X = stack(view(r.raw, false) for r in Q)
        Z = T.forward(X, eval, false)
        prob = softmax(Z, axis=classes)
        for j in 0..len(Q)-1:
            append (Q[j].id, prob[j], first_argmax(Z[j])) to answers
    return answers

# trials is nonempty. Each trial fixes its D,H,U assignments and settings.
# All trials share the same nonempty V,E, group-disjoint from one another
# and all training roles. Verify this by manifest without opening E labels.
# predict returns tuples with named fields id, probabilities, class.
# Lock a trial by V before opening E. Failed runs cannot enter the list.
options = []
for trial in trials:
    result, log, steps, spent = run(trial.D, trial.H, trial.U, V,
                                   trial.split, trial.mode) under trial.settings
    save trial, log, steps, spent, first log row with ok or "miss",
         result.key if present, and last log row or "unobserved"
    if result is not none: append result to options
if options empty: return "no eligible checkpoint" without using E
T = first_minimizer(options, key=r -> r.key).model
test_loss = evaluate(T, E)
test_answers = predict(T, E without labels)
test_accuracy = sum(test_answers[i].class == E[i].y for i in 0..len(E)-1)/len(E)
return test_loss, test_accuracy, predict(T, incoming_queries)
```

Here `cache` and `refs` are read-only locals of each run, visible inside its ranking function. Trials form a nonempty predeclared list. Keep $E$ untouched until the choice is locked. Match validation by target updates with enough passes for each trial to reach the common cap. For equal-time comparisons use the same clock intervals, a shared budget duration and nonbinding step and pass caps. Record actual assessment times. The validation cost includes both read-only passes shown above. A first observed crossing may lag the real crossing by an update, the check interval or a longer operation. Earlier class or accuracy violations do not disqualify a later feasible checkpoint. For a time-to-quality comparison set `fastest=true` and set an accuracy threshold before the run. For a loss comparison set `fastest=false`. Set class-specific limits before either comparison. A budget here excludes checkpoints that arrive too late. It is a measurement cutoff, so the last block of work can overrun it. Log the full time spent. Empty queries return an empty list. The test loss and answers use identical evaluation conditions. If the host requires more values per channel than a short batch supplies, change the batch plan in advance or use a compatible model. Do not silently repeat a row to satisfy normalization.

The [released selector](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/curricula/selection_methods.py#L124-L217) computes the signed difference and sorts descending. It clips negatives later for a logged concentration statistic, which can have zero denominator. Mark that statistic unavailable in that case. The [sort helper](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/curricula/utils_selection_methods.py#L4-L23) has no explicit secondary key. Here candidate order breaks ties. The small-batch mean follows the implementation. Section 2 uses the language of summation. A sum scales gradients by $k$ and can change clipping or adaptive updates, especially on short batches.

The proxy path follows [MultiModels](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/models/MultiModels.py#L204-L271). Its independently initialized scorer trains first, then the target trains on the same rows. The frozen auxiliary is a different model. The moving path uses a fresh optimizer for the auxiliary and evaluation-mode scoring on the same view. Neither extension backpropagates a ranking loss. Comparing `moving` with `matched` isolates the additional auxiliary updates better than comparing it directly with cached scores. The release's optional delayed path can use the first selected batch twice or skip the first update and leaves a pending last batch. It is excluded. Any real overlap of scoring and training needs an explicit staleness policy and accounting for the initial and final batches.

For recovery, save the immutable manifest, cache and reference identities, model weights, normalization buffers and counters, optimizer moments, seeds and draw positions, phase, selected-row log, completed step count, permutation or reconstruction key, next chunk, validation history, next timed check, elapsed time and best checkpoint with its selection key. The auxiliary pass boundary also saves the role and best loss. A resumed timed run includes time already spent, failed work and recovery overhead. Restart the timing comparison from the beginning if the clock cannot be reconciled. Verify these and the restored tensors before resuming. Publish only a complete cache. A failed pass of auxiliary fitting restarts from the last complete pass or that role's original initialization. A failed target step, including one after a proxy step or during validation, leaves its prior committed state intact. Abort on mismatched inputs or invalid arithmetic and resume only after resolving the cause. Keep changed data or settings in a separate trial. For memory efficiency, a complete durable checkpoint and deterministic replay can replace the pseudocode's in-memory copies.

### Trace through an update

Consider a shuffled batch with identifiers $[41,8,23,70]$, current losses $[3,1.5,0.75,1]$ and cached losses $[3.5,1.75,1,1.5]$. All priorities are negative. For $b=2,B=4$, keys 8 and 23 win at $-0.25$ despite key 41's much greater current loss. Clipping first would choose 41 and 8. Ranking by auxiliary ease alone would choose 23 and 70. If only key 70 has the protected class and one place is reserved, the winners become 70 and 8. For a later one-row tail, exactly one row enters the update if the host supports it.

After gathering, recompute both outputs. For key 8 with label 1 and new probabilities $(0.8,0.2)$, the selected-mean logit gradient for that row is $(0.4,-0.4)$. This enters the classifier's ordinary backward pass. The auxiliary receives zero updates in the fixed variant. On the next visit, if the current loss drops to 0.5, key 8 scores $-1.25$ against its unchanged reference. With no extra constraints and `fastest=false`, the trial returns the lowest validation-loss model. With a 20% error cap for class 1, a lower-loss checkpoint that misses three of ten validation examples of class 1 loses to one that misses two and satisfies the budget and accuracy bounds. No qualifying checkpoint means no test access. With incoming logits $(0,0)$ that saved model outputs two probabilities of 0.5 and class 0 for the incoming identifier. No cache lookup or label is needed.

## Decide whether to keep the selector

### Count complete work

A pass over $N$ candidates makes $\lceil N/B\rceil$ updates in the portable loop. At $N=25{,}000,B=320,b=32$, 78 full batches and a tail of 40 give 79 updates on 2,500 rows in all. A normal shuffled pass of batches of 32 makes 782 updates on all 25,000 rows. The [Clothing-1M architecture sweep file](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/configs/experiment/c1m_zoo.yaml#L11-L31) even comments that one pass represents a tenth of an epoch in terms of selected examples. The [released uniform selector](https://github.com/OATML/RHO-Loss/blob/4c88851742ce5397153f4fef80abd4682958ac56/src/curricula/selection_methods.py#L40-L77) can instead take a random subset within each large batch. Record both controls. An epoch count without its candidate and update counts is ambiguous. Even identical improvements at update 70 could first be observed at 79 versus 782 under validation at pass boundaries. Checking both every 20 updates would first detect that improvement at 80, provided both runs continue that far.

Let $F_T(B)$ be the cost of scoring $B$ examples with the target and $G_T(b)$ the cost of a **complete** training update on $b$, including its own forward, backward and optimizer. For a first estimate with constant full batches, write $P$ for auxiliary fitting, monitoring and cache construction, $R$ for the number of compatible target runs, $I$ for extra loading, transfer, selection and synchronization per update, and $V_r,V_u$ for total evaluation costs. With $s_r,s_u$ updates to the same predeclared validation target, compare in one unit

$$
P/R + s_r\,[F_T(B)+G_T(b)+I]+V_r
\quad\text{against}\quad
s_u\,G_T(b)+V_u.
$$

Include ordinary minibatch loading in $G_T$ and charge only the difference in $I$. Use actual batch sums for tails. Using the paper's rough compute approximation $G_T(b)\approx3F_T(b)$, linear forward scaling and no other overhead, screening ten times as many rows makes one step cost about $1+10/3=4.33$ uniform steps. The ratio $s_u/s_r$ must exceed this to save operations under those assumptions. A twofold reduction in steps could still cost more. Use measured critical-path times for actual overlapping work and report total device time as well. Extra machines can hide latency while increasing work.

Matched views add an auxiliary forward on the candidates. Updating the auxiliary also adds an auxiliary step. Proxy ranking replaces the large scoring forward with a small one but adds a proxy update. Cache storage is one scalar per row plus provenance, while each active AdamW model needs parameters, two moment arrays, gradients and any normalization state. For cached ranking, auxiliary weights can be offloaded after verification. Scoring still needs the candidate inputs and forward workspace. Sorting costs $O(B\log B)$, with a membership bitmap for constant-time quota checks. Only the winners require training activations. Inference uses just the target. Parallel scorers need one synchronized parameter version, global candidate order and global top selection. Selecting the best row on each of two workers scoring $(8,7)$ and $(2,1)$ returns 8 and 2 instead of 8 and 7. Batch statistics also need the intended population. Independent chunk scoring is equivalent only for row-independent deterministic forwards or matching statistics and stochastic draws.

### Choose the first comparisons

1. **Establish the baseline.** Use the same target initialization, augmentations and selected batch size. Compare ordinary shuffled training (`uniform` with $B=b$), random within-pool selection, high current loss, negative auxiliary loss and the difference. Report steps and time to a prespecified validation threshold, best and final validation scores at the budget, failed runs and variation across seeds. Measure on shared hardware at equal elapsed time as well as matched updates. Let a full-data baseline use the auxiliary allocation for ordinary training when permitted. This checks whether access to more labels explains a gain.
2. **Check the reference.** Use one fixed external model if its data match the target and otherwise try cross-fitting on a representative pool. Reject both if neither source represents the needed population. Begin with an auxiliary of the target family, compare the cheaper convolutional model on small images, and inspect validation loss, per-class retention and ranking agreement. [Figure 2](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=6) and Section 4.2 describe a small model with about one twenty-first of the parameters and one twenty-ninth of the forward operations of the ResNet-18 reference. It transfers across several architectures and settings with exceptions including VGG11 on CIFAR-10. Check whether a cheap model merely suppresses classes it cannot recognize. Reduce its use or revert to uniform when this happens.
3. **Select a fraction.** Use 10% as the paper reference. On a single device with limited scoring capacity, try 20% first by reducing $B$ at fixed $b$. Increase screening only if the gain per update buys back the measured extra time. [Figure 8](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=19) favors 5% on CIFAR-10 but 20% on CIFAR-100. The sweep fixes $b=32$, even though the main CINIC-10 recipe uses 64.
4. **Separate conversion from retuning.** Adding or removing selection at an optimizer boundary requires no conversion of classifier weights, moments or buffers. Before the first new update check identical evaluation logits and normalization state on the same inputs. Keep the fixed target schedule and selected size for the first comparison. To test a live transition, resume the same target state and run the remaining update budget with the new policy from a fresh candidate permutation. Keep the old checkpoint for comparison. A fork is a new trial. The next gradient, drawn rows, running buffers and subsequent moments may all differ. At export discard the auxiliary, proxy and optimizer. Compare saved and exported logits again.
5. **Then give each contender the same tuning budget.** Start from the workload's rate and duration on the uniform control, zero warmup and constant rate in this reconstruction. For transfer from a working host, retain its original warmup and decay timetable in successful updates as a separate baseline. If rare high-loss selections destabilize early steps, compare half the peak rate against a short linear warmup over the first 5% of planned steps before returning to the fixed peak. If validation peaks early, compare stopping there on a new run against halving the rate in the last quarter. If the target is still improving at the cap, compare longer budgets for both methods. These are trial settings. A changed schedule can compensate for selector bias without identifying its cause. Report all tuning, auxiliary and cache costs.

### Transfer or change the rule only when the information is available

**Repeated, labelled support tickets.** A proposed transfer of the paper's sentence classification path uses the text available at routing time and the later adjudicated destination as a training label. Group near-duplicates and whole conversations before splitting. For chronological prediction, use an earlier labelled auxiliary pool only if it represents the deployment period. Random two-way cross-fitting across a time cutoff would let later examples influence earlier priorities. Remove resolution notes from every input. Use the fixed 128-position sentence encoding in `view`, including the attention mask. If truncation often drops the distinction between classes, fix that representation before attributing poor ranking to noise. Keep compatible pretrained encoder weights, replace any incompatible head with a fresh independently initialized linear map and reset optimizer state for this new task. Both the head and encoder can receive gradients on the first selected step because the head weights start nonzero. No auxiliary gradient enters either. Compare with the same newly headed uniform model. The paper establishes sentence classification cases, without establishing ticket performance.

**Important classes rarely win.** The paper's [ethics discussion](https://proceedings.mlr.press/v162/mindermann22a/mindermann22a.pdf#page=13) allows either direction of minority effects. Later [Robust Data Downsampling using Class Priority Reweighting (REDUCR), Algorithm 1 and Tables 1–2](https://papers.nips.cc/paper_files/paper/2024/file/96ddbf813f042e8ff891b4d6f7149bb6-Paper-Conference.pdf#page=6) trains class-emphasized references and adapts class weights using class-specific feedback. On its Clothing1M protocol over five runs, RHO-LOSS averages 71.07% overall versus 69.60% uniform, but its worst-class result is $27.77\pm10.16$% versus $39.23\pm5.41$% for uniform and $53.91\pm2.42$% for REDUCR, with standard deviations. These trials use a pretrained ResNet-18 and random candidate batches. In Section 5 the auxiliary uses validation plus 100,000 training examples. [Appendix A.5](https://papers.nips.cc/paper_files/paper/2024/file/96ddbf813f042e8ff891b4d6f7149bb6-Paper-Conference.pdf#page=15) instead samples 100,000 total from the union of validation, clean training and noisy training for the class-specific models. The precise allocation remains unclear. [Appendix A.6, Table 3](https://papers.nips.cc/paper_files/paper/2024/file/96ddbf813f042e8ff891b4d6f7149bb6-Paper-Conference.pdf#page=17) changes checkpoint choice to worst-class validation performance. The RHO-LOSS mean for the worst class rises to 32.19%. This remains a separate comparison with substantial run variation.

If only one costly class is being missed, test the cheaper `reserve=1` branch against ordinary selection and the same quota under uniform ranking. Count protected-class candidates, winners and held-out errors. It adds a scan and changes the selected distribution immediately without changing the forward architecture. It cannot create missing examples or repair systematically incorrect labels. Reject it if class performance fails to improve at acceptable overall accuracy and cost. For many such classes, first compare stratified sampling or class-sensitive selection. A single quota cannot encode a worst-class objective.

**The expensive view changes the label evidence.** A crop that hides the product can produce high current loss against a low canonical auxiliary loss. Compare `matched` with cached selection on shared candidate views and compare both with milder crops. If the canonical shortcut was harmful, expect fewer obstructed winners and better validation results. Drop matched scoring if it loses on elapsed time or the key group. If the augmentation actually changes the correct label, repair the transform or the labels before either comparison.

**The target forward dominates.** Try the optional proxy only after measuring that bottleneck. Initialize the small classifier independently with the same class order and optimize it on selected rows at the image starting rate for a small-image trial. Compare winner overlap with the original target scores on matched, read-only diagnostics, then time the whole run. A proxy can miss examples already easy for itself but still hard for the target. Reject it on worse time to the target or unacceptable class errors. These controls test changes in information and optimization while preserving the deployed model.

**A token or an unlabelled row is a different unit.** A sentence label supplies one cross-entropy. For language pretraining, [Thirukovalluru and colleagues, Sections 2–3 and 7](https://aclanthology.org/2024.lrec-main.1281.pdf#page=2) instead average token loss differences within a sequence, select whole sequences, then divide the training sum by the total contributing token count. Masking individual losses leaves attention dependencies in place. Their step comparisons also leave elapsed time unresolved. This report implements single-label classification only. Unknown labels at selection time prevent computing either term for a candidate. Replacing them by the target's own predicted class changes the objective. Use an acquisition method designed for that information instead.

## Evidence and review

These are document checks and hand traces. No training, historical reproduction, runtime measurement or validation of the proposed controls was performed here.
