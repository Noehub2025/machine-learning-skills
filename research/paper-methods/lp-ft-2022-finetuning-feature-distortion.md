# Linear probing before fine-tuning under distribution shift

Ananya Kumar, Aditi Raghunathan, Robbie Jones, Tengyu Ma and Percy Liang, *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution*, International Conference on Learning Representations, 2022. Page numbers refer to the supplied 54-page preprint. [Paper](https://arxiv.org/abs/2202.10054v1)

## Conclusion and scope

Fit the new classifier on fixed pretrained features before allowing the training labels to change those features. Carry that classifier, including its bias and class order, into joint training. This two-stage procedure, linear probing followed by fine-tuning (LP-FT), is worth testing when the pretrained features already distinguish the target classes and deployment may include different styles, populations or acquisition conditions.

Across six in-distribution (ID) image evaluations, mean accuracy was 82.9% for linear probing (LP), 85.1% for full fine-tuning from a new head (FT), and 85.7% for LP-FT. Across ten out-of-distribution (OOD) shifts the means were 66.2%, 59.3% and 68.9%. These are averages of benchmark accuracies. LP-FT improved over FT by 9.6 percentage points OOD. LP retained a higher OOD point estimate on Entity-30, 63.2% versus 62.3% for LP-FT. The ID validation score chose the model. Choosing a rate or epoch from the target scores would answer a different question. [Supplied paper, Tables 1–2 and §4](https://arxiv.org/pdf/2202.10054)

## What changes and where the idea came from

A pretrained feature extractor maps each input to a vector. A new task adds one affine score per class. LP learns only the affine map. FT starts with a new head and lets its errors update both the head and the extractor from the first batch. LP-FT changes the head *before the first joint update*. It neither adds an inference branch nor requires target-domain labels. The inherited operations are supervised head fitting and ordinary joint fine-tuning. The distinctive contributions are the analysis of their coupled updates, the conditions for an ID/OOD tradeoff, and experiments testing whether an existing two-stage heuristic mitigates it.

Kanavati and Tsuneki had trained a fully connected classifier until validation loss stopped improving, then trained all weights while keeping batch-normalization statistics fixed. Their question concerned the trainable parts of a medical image classifier. Kumar et al. ask how the same ordering affects predictions outside the fine-tuning distribution. A higher head learning rate allows extractor updates from the outset. A penalty on displacement from pretrained weights continues to constrain the extractor after the head has learned. Side-tuning preserves a separate feature path and adds another network. Each control changes a different part of the procedure. [Earlier procedure, §3](https://proceedings.mlr.press/v143/kanavati21a/kanavati21a.pdf) · [Supplied paper, §§1, 5, B.4](https://arxiv.org/pdf/2202.10054)

## Why feature distortion can matter

The model in the proof predicts $v^\top Bx$. The linear extractor $B$ has $k$ rows and $d$ columns. Its initial rows and the ideal extractor's rows are orthonormal. The $n$ training inputs form the rows of $X$, and $S$ is their $m$-dimensional span. The comparison uses noiseless regression labels $y=v_\star^\top B_\star x$, squared error and continuous-time gradient descent. Good initial features mean small operator-norm error after aligning the two feature coordinate systems by an orthogonal matrix. The target second-moment matrix $\Sigma=\mathbb E[xx^\top]$ is positive definite in the main setting. An arbitrary difference in image appearance does not establish these geometric assumptions.

For $r=XB^\top v-y$ and the **sum** of squared residuals, the derivatives are $\nabla_B L=2v r^\top X$ and $\nabla_v L=2BX^\top r$. For any $u$ perpendicular to $S$, $Xu=0$. Therefore $B(t)u=B(0)u$, even while the prediction $v(t)^\top B(t)u$ can change through the head. The continuous-time dynamics also conserve $vv^\top-BB^\top$. A head that must move far to fit the source can force changes in the extractor along observed directions, while unseen directions still feed their old representation to the changing head. A finite optimizer step illustrates the directions of change. It need not conserve the continuous-time matrix exactly. The signs and transpose above follow Equations A.17 and A.217. In A.28 the printed inequality is reversed. For $\Delta=B^\top v-B_\star^\top v_\star$, the lower bound used here follows from $\Delta^\top\Sigma\Delta\geq\lambda_{\min}(\Sigma)\|\Delta\|_2^2$. [Supplied paper, §§3.1–3.2 and Appendix A.2](https://arxiv.org/pdf/2202.10054)

Theorem 3.3 lower-bounds OOD error along the entire FT trajectory when the initial extractor has sufficient projection on $S^\perp$, the head is sufficiently misaligned, and feature error is small enough to leave a positive bound. The stronger LP comparison assumes $k<m<d-k$, $n\geq m$, a source distribution with density on $S$, and positive cosines of the largest principal angles between the ideal feature row space and each of $S$ and $S^\perp$. As the feature error tends to zero, converged LP risk divided by the smallest FT risk over time tends to zero in probability for the stated Gaussian head initialization. The appendix gives a finite-sample variant for Gaussian source coordinates. Proposition 3.6 gives FT lower ID error when the ideal predictor lies outside the frozen row space, its augmented span projects nondegenerately onto $S$, and FT converges to a local minimum. Proposition 3.7 proves LP-FT stationarity only for **perfect features** and the stated angle conditions. LP then fits the true predictor, both derivatives vanish, and continued joint flow preserves zero OOD loss. Approximate features in a deep classifier have no such guarantee. [Supplied paper, §§3.3–3.4, Appendices A.3–A.7](https://arxiv.org/pdf/2202.10054)

For a concrete check, take training rows $e_1,e_2$ in four dimensions, $B_0=B_\star=(0.6,0,0.8,0)$ and $v_\star=2$. The labels are $(1.2,0)$. At $v=1$ the summed-square gradients are $(-1.2,0,0,0)$ for $B$ and $-0.72$ for $v$. A simultaneous step of size 0.1 gives $B'=(0.72,0,0.8,0)$ and $v'=1.072$. At $e_3$ the feature remains 0.8 and the prediction changes from 0.8 to 0.8576. Exact LP gives $v=2$, prediction 1.6 at $e_3$, and no joint update. This illustrates how an unchanged feature can acquire a different prediction.

## Reading the figures and results

Figure 1 (p. 2) traces the backpropagation arrows. LP stops at the new head. The dotted arrow carries the learned head into a second path with gradients through both components. The colored cells are accuracy summaries, without separate seed estimates. Figure 2 (p. 6) places the training span horizontally. Both learned predictors meet the same dotted vertical line. The FT extractor arrow moves horizontally and its rescaling misses the ideal vertical component by more. This is a two-dimensional illustration. Figure 3 (p. 54) plots OOD against ID accuracy on Living-17 for LP, FT and LP-FT across three pretrained models. Each point averages three seeds. The fitted LP-FT line lies above FT over their common ID range. This comparison is descriptive across checkpoints and architectures, with no interval for the fitted difference. [Supplied paper, Figures 1–3](https://arxiv.org/pdf/2202.10054)

| Source supervision and test shift | Pretrained encoder and schedule | What the comparison shows |
| --- | --- | --- |
| CIFAR-10 to STL or CIFAR-10.1 | Momentum Contrast v2 (MoCo-v2) ResNet-50, 20 epochs. STL excludes its unshared monkey category and uses the shared label mapping. | FT/LP/LP-FT OOD accuracies are 82.4/85.1/90.7 on STL and 92.3/82.7/93.5 on CIFAR-10.1. FT can improve on LP when the change in distribution is small. |
| Living-17 and Entity-30, held-out subclasses of the same parent categories | MoCo-v2 ResNet-50 pretrained on unlabeled ImageNet, 20 epochs. | Living-17 is 77.8/82.2/82.6. On Entity-30 the respective estimates are 60.7/63.2/62.3 with reported 90% half-widths 0.2/1.3/0.9. A ten-for-ten point-estimate win over LP would misread Table 2. |
| DomainNet, train on sketches from 40 categories and test on real photos, paintings and clipart | Contrastive Language–Image Pretraining (CLIP) ResNet-50, 50 epochs. | Mean across three domains is 55.5/79.7/80.7. LP is slightly ahead of LP-FT on photos alone in Table 3. |
| Functional Map of the World, North America to Africa and Europe, 62 land-use labels | MoCo temporal positive-pair satellite checkpoint (MoCo-TP) on ResNet-50, 50 epochs. | OOD is 32.0/36.6/36.8. FT has the highest ID accuracy, 56.5 versus 51.8 for LP-FT. The paper calls the source North America. The original release filters region 3, labeled Americas, and records Africa and Europe separately. Its final weighting of the two regions was not recovered. |
| ImageNet-1K to ImageNetV2, renditions, sketches or adversarially selected natural images | CLIP vision transformer ViT-B/16. One run per setting. | FT/LP/LP-FT are 71.5/69.7/71.6 on V2, 52.4/70.6/72.9 on renditions, 40.5/46.4/48.4 on sketches and 27.8/45.7/49.1 on ImageNet-A. The four shifts share one source task. |

Ordinary runs used batch size 64, cosine learning-rate decay, six joint peak rates, source-validation early stopping and three seeds per configuration. LP selected the L2 penalty of a logistic classifier on frozen penultimate features by source validation. Three-seed 90% intervals characterize replication within a setting. ImageNet instead used batch 128 and no regularization sweep. Standalone LP and FT lasted ten epochs each. LP-FT allocated five epochs to each stage. Its probe and standalone LP swept $0.01,0.03,0.1$, standalone FT swept $0.0001,0.0003,0.001$, and LP-initialized FT swept $0.00001,0.00003,0.0001$. The five-epoch probe was chosen using ImageNet validation. LP and both LP-FT stages used a bicubic resize of the shorter side to 224 and a centered 224-pixel crop. FT used random resized crops and horizontal flips. Removing FT augmentation hurt both ID and OOD in the reported ablation. Equal epoch allocations do not imply identical backward work or search cost. [Supplied paper, §§4.1–4.3 and B.1–B.2](https://arxiv.org/pdf/2202.10054)

The feature diagnostic averages $\|g_{\rm final}(x)-g_{\rm initial}(x)\|_2$ over examples of a particular held-out domain with matched inputs. Tables 5–6 multiply this by 100. On Living-17 the unscaled means for FT were 0.0188 ID and 0.0167 OOD, and for LP-FT 0.0011 and 0.0009. Nine of the ten ID-versus-OOD movement comparisons favored more ID movement. FT on satellite images was the exception. The scale depends on the extractor and feature coordinates. Similar functionally equivalent features can move in Euclidean distance after a rotation. These measurements support the mechanism's predicted pattern, while their association with accuracy leaves room for augmentation, step size, batch-normalization mode and head scale to contribute. [Supplied paper, §§4.3, B.3](https://arxiv.org/pdf/2202.10054)

The target-selected diagnostic in Table 4 raises mean FT OOD accuracy to 61.3% and LP to 67.1%. It shows what selecting from the observed checkpoints using target labels can recover. The ordinary comparison uses none of those labels for selection. On Living-17 a weaker MoCo-v1 checkpoint reverses the OOD ordering of the two baselines (FT about 71%, LP about 66%). On the CLIP ResNet and transformer the probe retains higher OOD accuracy than LP-FT (78.6 versus 77.0 and 87.6 versus 86.1). A matched-ID CIFAR-to-STL comparison at 97.2% ID leaves 90.2% versus 81.8% OOD for LP-FT versus FT. A better ID classifier alone cannot explain this particular gap. In a separate Living-17 comparison (Table 9), conventional FT reached 77.7% OOD, a tenfold head rate 80.4%, a penalty pulling encoder weights toward the checkpoint 80.0%, side-tuning 81.0%, and LP-FT 82.6%. The penalty crossed six rates with five penalty strengths. Side-tuning added a second ResNet-50. These search and model costs differ. No experiment observes the ideal extractor or the theoretical head alignment. [Supplied paper, §§4.3, B.4–B.5](https://arxiv.org/pdf/2202.10054)

## Implement the probe and preserve its predictions

The April paper release exported standardized-probe weights in raw feature coordinates. Its exporter had no missing-class padding or binary expansion. The December release added those paths. The following pseudocode reconstructs the shared cached-feature route and makes the portable binary and sparse-class cases explicit. The authors' release uses a scalar mean and standard deviation over all training rows and feature coordinates. Normalizing every feature independently would fit a different regularized problem. A stable standard logistic solver may implement the inner minimization. Its returned row convention determines the conversion.

Inputs are labeled source training and disjoint validation rows carrying unique example IDs, a fixed encoder with its buffers, declared deployment classes in order, a feature transform fixed for each cached row, and an ordered positive grid of inverse regularization strengths C. Features have width D. A binary solver returns one score t giving probability sigmoid(t) for its second class. A multinomial solver returns one logit per sorted fitted class. Accuracy averages one vote per example. Use the first fitted class on an exact tie. Here the probe's validation decision ranges over fitted classes, as in the released estimator.

~~~text
fit_probe(base, train, valid, classes, C_grid):
    require nonempty train, valid, C_grid and unique declared classes
    for split in [train, valid]:
        view = cached_train_view if split == train else eval_transform
        rows[split] = [(id, y, detach(base.features(view(x), eval_mode=True)))
                       for (id, x, y) in split]             # retain row and feature axes
        require finite features of width D and labels in classes
    A, y = feature_matrix_and_aligned_labels(rows[train])
    S = sorted(unique(y)); require len(S) >= 2
    mu = sum(A) / (number_of_rows(A) * D)
    s = sqrt(mean_over_all_entries((A - mu)^2)); require s > 0 and finite
    Z = (A - mu) / s
    best = none; previous = none
    for C in C_grid:                                        # release sweeps in ascending order
        model = logistic_minimize(Z, y, ordered_labels=S, warm_start=previous,
                   objective=sum_cross_entropy + squared_weight_norm/(2*C),
                   unpenalized_intercept=True, binary_one_logit=(len(S)==2))
        require finite fitted values and acceptable solver convergence
        previous = model
        hits = sum(model.predict_first_max((h-mu)/s) == label for (id,label,h) in rows[valid])
        if best is none or hits > best.hits: best = copy(hits, C, model)
    U, a = best.model.weight, best.model.bias
    W0 = U/s; b0 = a - row_sums(W0)*mu                    # raw, unstandardized features
    if len(S) == 2:
        W0 = stack(-W0[0]/2, W0[0]/2); b0 = [-b0[0]/2,+b0[0]/2]
    W = zeros(len(classes),D); b = zeros(len(classes))
    for j,label in enumerate(S):
        i = index_of(classes,label); W[i] = W0[j]; b[i] = b0[j]
    probe = (deep_copy(base), W, b, classes)
    for (id,label,h) in rows[valid]:
        q = [dot(W[index_of(classes,c)],h)+b[index_of(classes,c)] for c in S]
        expected = best.model.probabilities((h-mu)/s, order=S)
        require close(softmax(q), expected)
        raw_x = valid.raw_input_by_id(id)
        served_label, served_prob = predict(probe, raw_x, eligible=S)
        require close(served_prob, expected) and served_label == S[first_argmax(expected)]
    return probe, S, best.C
~~~

For a historical benchmark, follow its declared evaluation vocabulary. The release restricts ImageNet-A and ImageNet-R logits to their respective ordered class lists and maps the winning local row back to the original ImageNet class. ImageNetV2 remaps folder labels to the original class indices. The STL loader drops monkey examples and maps the other labels into CIFAR-10 coordinates. Its evaluator retains all ten prediction rows. Do not infer eligible predictions from the labels observed in a target file. Dataset and evaluator record With all classes observed, the new logits preserve the old probability vector (up to floating-point error). If training lacked a class, the implementation above creates a zero logit for it. A zero can beat negative scores and absorbs softmax mass. The equality check covers **only** fitted rows. The December exporter pads integer labels up to the largest observed ID, which can miss trailing absent classes. Its default padding asserts that the fitted row count equals the number of classes, so a one-row binary solver needs padding disabled before its loader can expand the head. The portable routine expands first and uses an explicit vocabulary. In a closed-set task that requires recognition of an unseen class, obtaining labels or supplying a justified external class predictor is a substantive modeling decision. [Probe and exporter](https://github.com/AnanyaKumar/transfer_learning/blob/13c3e2bbb8a34bbb781e28cee96ddf20bed5f76f/unlabeled_extrapolation/log_reg_sk.py) · [Head loader](https://github.com/AnanyaKumar/transfer_learning/blob/13c3e2bbb8a34bbb781e28cee96ddf20bed5f76f/unlabeled_extrapolation/baseline_train.py#L225-L264)

For example, let the binary fitted classes be 2 and 7. In one coordinate take $\mu=2,s=2,U=4,a=1,h=4$. The original score is 5. On raw features the binary coefficient and bias are 2 and $-3$. The two logits are $-2.5,+2.5$, so the probability of class 7 on that pair is $\operatorname{sigmoid}(5)$. An import as $(-5,+5)$ keeps the predicted label but makes its probability $\operatorname{sigmoid}(10)$ and changes the first joint gradient. A third class with a zero row also changes the probability denominator. Save the class map and the fitted support along with the head.

## Train, select and serve

Inputs are a raw-input model (encoder, classifier, class order), a fixed deterministic evaluation preprocessing function shared between the cache and serving, seeded training batches, an ordered peak-rate grid, epoch budget E, an ID validation set and a selector of trainable parameter names, resolved separately on every copy. The selector {W,b} matches only the two head tensors; all_parameters matches every parameter of the visual model and head. A model tuple has named fields encoder, W, b and classes. The joint optimizer below implements momentum stochastic gradient descent with no decay or warmup, matching the inspected Living-17 configuration. It uses one cosine step per epoch. Training mode is an independent argument. A read-only encoder uses inference-mode features; an entirely trainable encoder can also run in inference mode with gradients. Save parameters and buffers together. predict accepts ordered eligible class labels under the benchmark's declared rule and chooses the first maximum in that order. All splits and batches used for means are nonempty.

~~~text
predict(model, x, eligible):
    require eligible nonempty and unique and subset of model.classes
    h = model.encoder.features(eval_transform(x), eval_mode=True)
    ids = [index_of(model.classes, c) for c in eligible]
    scores = model.W[ids] @ h + model.b[ids]
    return eligible[first_argmax(scores)], softmax(scores)

fit_stage(start, train, valid, eligible, rates, E, trainable, mode, train_transform, seed):
    require E >= 1, rates nonempty, and every valid label lies in eligible
    winner = none
    for peak in rates:
        M = deep_copy(start)
        P = []
        for name,p in M.named_parameters():
            p.requires_gradient = trainable.matches(name)   # unfreeze selected tensors, even after LP
            if p.requires_gradient: P.append(p)
        velocity = zeros_like(P)
        random_stream = reset(seed)
        for epoch in 0 .. E-1:
            eta = peak * (1 + cos(pi*epoch/E))/2
            for X,y in shuffled_batches(train, random_stream):
                ix = [index_of(M.classes,c) for c in y]
                # Keep candidate normalization buffers private to this update.
                H, buffers = M.encoder.features(train_transform(X, random_stream), mode,
                                                return_candidate_buffers=True)
                if encoder_is_frozen(trainable): H = detach(H)
                logits = H @ transpose(M.W) + M.b
                loss = mean_rows(logsumexp_over_classes(logits) - logits[row, ix[row]])
                g = gradients(loss, P)
                next_v = 0.9*velocity + g
                candidate = values(P) - eta * next_v
                if any_nonfinite(loss, g, next_v, candidate, buffers): abort_this_trial
                commit(M, P, candidate, buffers); velocity = next_v
            hits = sum(predict(M,x,eligible).label == y for (id,x,y) in valid)
            if winner is none or hits > winner.hits: winner = copy(hits, M, peak, epoch)
    require at least one finite validated snapshot
    return winner.M, winner.peak, winner.epoch

transfer(route, seed, protocol):
    train, valid, classes = protocol.source_train, protocol.source_valid, protocol.ordered_classes
    C_grid, probe_rates, probe_epochs = protocol.C_grid, protocol.probe_rates, protocol.probe_epochs
    joint_rates, joint_epochs = protocol.joint_rates, protocol.joint_epochs
    base = load_pretrained_encoder_with_buffers(protocol.checkpoint)
    W, b = seeded_random_affine(len(classes), base.feature_width, seed)
    start = (base, W, b, classes)
    if route contains a probe:
        if protocol.cached:
            probed, observed, selected_C = fit_probe(base, train, valid, classes, C_grid)
        else:                                               # ImageNet: train the affine head by minibatch
            probed, _, _ = fit_stage(start, train, valid, classes, probe_rates,
                        probe_epochs, {W,b}, eval_mode, center_crop, seed)
        if route == LP: return probed
        start = probed                                      # keep the head AND the encoder state
    selected, _, _ = fit_stage(start, train, valid, classes, joint_rates, joint_epochs,
                              all_parameters, protocol.joint_mode, protocol.joint_transform, seed)
    return selected

for route in [LP, FT, LP-FT]:
    for source in six_source_tasks:
        selected[source] = transfer(route, seed, protocol_for(source, route))  # source train/valid only
    for shift in ten_target_shifts:
        M = selected[shift.source]
        for domain in shift.constituent_domains:             # single domain for ordinary shifts
            allowed = domain.ordered_original_class_ids      # declared by evaluation protocol
            preds = [(id, predict(M,x,allowed).label) for (id,x) in domain.unlabeled_rows]
            require preds nonempty and matching unique scored IDs in this domain
            score[domain] = mean(pred == domain.original_class_label[id] for id,pred in preds)
        w = shift.declared_domain_weights                    # nonnegative, sum to 1
        result[route,shift] = sum(w[d]*score[d] for d in shift.constituent_domains)
    average_ood[route] = mean(result[route,shift] for shift in ten_target_shifts)
~~~

Training can cache declared random views. Cache validation with the same deterministic preprocessing and model readout used by predict. Recompute the raw-input check before permitting the first joint update. For DomainNet, assign each of the three domains weight one third. For single-domain shifts use one. For the satellite example, report both region scores and label any trial weighting. Equal region weights are a portable choice where the original reduction is unknown. Run the outer average only when all ten shift scores and their reduction rules are available. With domain hit counts 1/1, 0/9 and 1/1, the equal-domain answer is $2/3$ and the pooled answer is $2/11$. The feature call normally returns raw features. With return_candidate_buffers it also returns the pending encoder state to commit. Prediction returns the named pair (label, probabilities). A stage returns its selected model, peak and epoch. In the pseudocode, a failed update abandons that rate trial and never exports its unvalidated state. Previously validated snapshots remain usable. To resume the same joint trajectory, restore parameters, buffers, velocity, epoch, batch position, rate schedule and sampler/augmentation state together with the best validation snapshot so far. Reopening a selected *probe* to start joint training instead initializes the joint optimizer afresh. Cache fingerprints must include encoder weights/buffers, feature readout, input transform, example identities and view seeds. Discard a cache when any of these changes. A detached cache cannot train the extractor. [Released training and mode switches](https://github.com/AnanyaKumar/transfer_learning/blob/13c3e2bbb8a34bbb781e28cee96ddf20bed5f76f/unlabeled_extrapolation/baseline_train.py) · [Experiment wiring](https://github.com/AnanyaKumar/transfer_learning/blob/13c3e2bbb8a34bbb781e28cee96ddf20bed5f76f/scripts/run_adaptation_experiments.py)

For a batch of size $m_b$, define $R=(\operatorname{softmax}(HW^\top+b)-Y)/m_b$ with one-hot labels $Y$. The joint step sends $R^\top H$ to the head weights, row sums over examples to the bias ($\sum_i R_{i,:}$), and $RW$ to the encoder outputs. A good probe can reduce residuals, but its weight magnitude also multiplies the encoder signal. A zero head makes the very first encoder gradient zero, after which the head can change. Reusing a fitted classifier need not suppress all gradients. The release's README LP-FT example uses evaluation mode even during optimization, fixing running batch-normalization statistics and disabling dropout while affine and encoder parameters still receive gradients. The inherited ordinary FT configuration runs in training mode. A controlled comparison can hold mode fixed across heads. Record the augmentation policy separately. The release chooses per-seed probe weights, can rescale them optionally, and can subsequently restore a whole-model checkpoint. Disable optional rescaling or overwriting when testing an exact handoff. Launcher and inherited configuration

The single-seed procedure above expresses a usable selection policy. The original April 2022 release provides a more exact reconstruction of the ordinary repeated-seed comparison. Retain the best validation epoch for each fixed rate and seed by running fit_stage with a singleton rate list. Average their ID validation accuracies for each rate, select the best mean, then report the target accuracies at that shared rate and the retained seed-specific epochs. Its summarizer computes a 90% half-width as $1.645$ times the sample standard deviation divided by the square root of the seed count. The published results do not include every selected run's manifest. Release summarizers

The April code sweeps 50 logarithmically spaced $C$ values from $10^{-7}$ to $10^2$, warm-starting a solver capped at 200 iterations. Its ordinary FT launcher uses six peaks from $3\cdot10^{-5}$ through $10^{-2}$ in the sequence $3,10,30,100,300,1000$ times $10^{-5}$. Its evaluation-mode LP-FT launcher uses the descending list $10^{-4},3\cdot10^{-5},10^{-5},3\cdot10^{-6},10^{-6},3\cdot10^{-7}$. A later December launcher expanded the default grid to ten. Under the same ResNet optimizer and budget, the two April grids are defensible starting settings. At a grid edge, extend that end of the search. For causal comparison, include overlapping rates, match schedules and mode, report the shared-recipe result, then compare validated optima with equal search budgets. Inspect weakly regularized probes for convergence. [Original launcher](https://github.com/AnanyaKumar/transfer_learning/blob/36fb2ef0d9e3fd3c82682e8c6f9258d73ee59cdc/scripts/run_adaptation_experiments.py)

## Where to transfer it and what to change first

A new camera network with the same labeled species and an encoder trained on varied animal images has the necessary information flow. Reuse the encoder **weights**, preprocessing and readout. Replace the old classifier, fit a new one from source-camera labels, and keep the trained rows when unfreezing. A linear probe that already separates species on independent source sites makes this test plausible. Evaluate on previously unused sites at the end. If deployment labels redefine species groups, change the target mapping and fit the probe again.

A text classifier with one representation per document and exclusive labels can use the same ordering. Keep the checkpoint's tokenizer, attention mask and exact pooled representation fixed between stages. Padding tokens must never enter a mean pool. A sentence-pair classifier whose first-stage features vary from its second-stage pooled states lacks an exact handoff until those readouts match. Tomihari and Sato tested related procedures on RoBERTa-base and found that classifier norm as well as initial predictive accuracy affected feature movement. Their cross-entropy experiments also motivate measuring held-out log loss and calibration alongside accuracy. A text generation task with only document-level labels lacks token targets for a next-token prediction head. An image classifier's rows or its score gains cannot be carried over to that objective. [Later analysis and language experiments, §§4–5](https://arxiv.org/html/2405.16747v2)

**A supported modification for vision transformers.** If the input embedding has unusually large gradients during joint training, keep the pretrained patch embedding fixed after LP while updating the transformer blocks and classifier. This preserves the patch projection at the transition, removes optimizer state for the frozen parameters and changes the set of representations the source labels can reshape. It introduces no new weights. Kumar et al. (2024) directly compared second-stage optimizers on five CLIP ViT-B/16 shifts. Mean OOD accuracy was 75.0% with ordinary momentum stochastic gradient descent (SGD) after LP, 75.7% with AdamW, and 77.5% with SGD and the embedding frozen. On Living-17 ordinary SGD after LP did better than the freezing variant, 86.7% versus 83.1%. Their LP-FT sweeps divided FT peak rates by ten. This provides a tested alternative and a rate trial for similar hosts. It cannot identify which mechanism produced the 2022 differences. [Kumar et al. 2024, Appendices A–B, Tables 7–8](https://proceedings.iclr.cc/paper_files/paper/2024/file/e9cbf616dac568a9cb3342761125db24-Paper-Conference.pdf)

Inputs are the probed CLIP vision transformer with a linear head, a deterministic set of raw sentinel images, named parameter paths of the patch convolution and of the first layer normalization, and the original source splits and transforms. The trainable selector is a predicate on stable parameter names. The host image model includes its class token, positional vectors, transformer, final normalization and projection. Both fit_stage and predict call the original feature function on the copy that they actually use. The following forward expansion identifies which derivatives must survive. The leading dimensions are batch, token and feature; broadcasts apply across examples. The CLIP model uses an input normalization transform before its convolution.

~~~text
clip_features(encoder, preprocessed_images):
    patch_grid = encoder.visual.conv1(encoder.clip_normalize(preprocessed_images))
    patches = flatten_spatial_in_host_order(patch_grid).transpose_to_batch_token_width()
    tokens = concatenate_tokens(repeat_batch(encoder.visual.class_embedding), patches)
    tokens = tokens + encoder.visual.positional_embedding
    tokens = encoder.visual.ln_pre(tokens)                    # derivative w.r.t. tokens remains active
    tokens = encoder.visual.transformer(as_sequence_first(tokens))
    h = encoder.visual.ln_post(as_batch_first(tokens)[:,0,:])
    return h @ encoder.visual.proj if projection_present(encoder) else h

fit_with_frozen_input(probed, train, valid, images, rates, E, seed, sentinel_images):
    M = deep_copy(probed)                                  # keep original bound clip_features
    frozen_names = fully_qualified_names(M.encoder.visual.conv1) union fully_qualified_names(M.encoder.visual.ln_pre)
    tune.matches(name) = name belongs to visual encoder or affine classifier, and name not in frozen_names
    for x in sentinel_images:
        require close(predict(M,x,M.classes).probabilities, predict(probed,x,M.classes).probabilities)
    selected, _, _ = fit_stage(M, train, valid, M.classes, rates, E, tune,
                               eval_mode, joint_transform, seed)
    for name in frozen_names: require identical(selected.parameter(name), probed.parameter(name))
    return [(id,predict(selected,x,selected.classes)) for (id,x) in images]
~~~

Layer normalization here has learned scale and bias and no running batch statistics. Freezing its parameters leaves its derivative with respect to its input available to the class and positional embeddings. Detaching its output would suppress these gradients. On the first step the class/position vectors, blocks, final normalization/projection and head can change if their gradients are nonzero. The patch convolution and input-normalization affine parameters retain their values at handoff and export. Keep shared parameter ownership explicit if porting the mask to another host. Training still needs intermediate states of the downstream network and the normalization's input derivative. Unusual sensor changes may favor tuning the patch projection. Retain full FT in that comparison. Visual forward and exact grouping

Test this modification in two steps. First, at a fixed batch order, transform, optimizer mode, weight decay, peak rate and duration, compare a random head against the carried head with and without input freezing. Record first-step gradient norms and actual parameter steps separately for the embedding, blocks and head. Compare feature displacement on **paired** unaugmented examples at equal ID accuracy. Plot head norm and residual size because a choice of $C$ changes both. Then allocate the same number of ID validation candidates, and report ID and held-out shift results for each selected recipe. A scale-only control multiplies both head weights and biases by a positive constant immediately before FT. This preserves class order but changes confidence and the encoder gradient. A large change in its result would qualify an attribution solely to learning the head's direction. Keep a seed-matched unchanged-handoff control. Lower the peak or try a short warmup only if early updates are unstable, and compare it with the same total update budget. A changed optimizer, batch size, schedule or encoder mode needs a new comparison.

**Compute and limits.** Cached LP needs one encoder forward per example and cached view, storage proportional to the number of examples times feature width, and head fits for each regularization value. A dense multinomial solver pass costs on the order of $N D K$ for $N$ examples and $K$ observed classes, plus solver history and validation. Streaming minibatch LP trades that storage for repeat forwards. Joint training adds the extractor backward pass, parameter gradients and optimizer state, plus evaluation passes at the chosen frequency. LP-FT inference uses one encoder and one affine head, the same shape as FT. A distribution with a different label definition, an encoder that destroys a necessary cue, or a probe trained on a spurious source feature can all defeat transfer. Source-only selection cannot establish performance for an unspecified deployment shift. For a new task retain LP if joint training adds no reliable value at the permitted validation boundary. If freezing underfits both source and shift, test full FT or a better pretrained representation before investing in more head tuning.

## Remaining evidence and review

Absolute run times, per-seed historical artifacts and complete hyperparameter manifests were not recovered for every benchmark. Representation distance cannot identify the mechanism on its own. Neither the original paper nor the later studies give a universal head-norm threshold, a transferable step size, or a guaranteed OOD gain for an unseen task. This report reconstructs the algorithms and source evidence. It includes no model training or independent replication of the benchmark scores.

Instructions read for this paper
