# Concept Bottleneck Models: train a predictor whose intermediate answers can be corrected

Suppose a bird classifier mistakes a yellow throat for a white throat. A concept bottleneck model (CBM) can accept a correction for that photograph and recompute its species prediction without running the image network again. The model has two parts. An encoder $g$ predicts a vector of named measurements from the image. A task head $f$ uses only that vector. To build one, decide what each coordinate means, which numerical values the head learns to read, and how a human answer will be written into those same coordinates.

Koh et al. compared three training schemes against ordinary image models on knee grading and bird identification. The best unaided bird bottleneck in their main comparison made more species errors than the standard model. The model that did best with many corrections was trained differently from the one that did best without them. Measure both endpoints and the number of questions a user can answer. The correction changes a **prediction for a fixed input**. An edit to a stored bone-spur score provides no estimate of how treating the patient would change a future clinical outcome. [Paper, Sections 2–6](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf) · [Appendices A–C](https://proceedings.mlr.press/v119/koh20a/koh20a-supp.pdf)

## What the bottleneck contributes

Earlier direct attribute prediction trained visual classifiers for binary attributes, for example stripes, and matched their outputs to known profiles of *unseen* species. With equal class priors and factorial attribute priors, Lampert et al. scored a candidate class by multiplying its attribute-value probabilities given the image, divided by their priors. Koh et al. kept the attribute interface, learned the second mapping from labeled examples of the target classes, and compared how fitting the two parts affects response to edits. The contribution includes a comparison of editable supervised predictors. Neither the serial architecture nor the use of animal attributes originated here. [Lampert et al., Figure 2 and Equation 2](https://hannes.nickisch.org/papers/conferences/lampert09objclasses.pdf#page=3) · [Koh et al., Sections 1–3](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf#page=2)

Figure 1 directs every image-to-task path through the concept coordinates. A parallel auxiliary concept head can improve shared features during training, but editing its output cannot affect a separate task head. Adding original image features to the task head allows them to carry information about an edited concept even after its named coordinate has changed. A probe fitted after training can decode a concept without identifying an operation that changes only that concept's role. These designs answer different questions. [Figure 1 and Sections 2, 5](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf)

## Construct the supervision before fitting

| | Osteoarthritis Initiative (OAI) | Caltech-UCSD Birds-200-2011 (CUB) |
|---|---|---|
| Unit and split | One knee at one visit. Split patients before processing. The three splits contained 21,340 / 3,709 / 11,320 observations from 2,456 / 421 / 1,295 people. | 11,788 photographs across 200 species. Hold out 20% of the official training set for validation. Appendix B describes refitting on train plus validation after selection. |
| Target | Original radiographic Kellgren–Lawrence grades 0 and 1 are merged. Grades 2, 3 and 4 become 1, 2 and 3. Regress a continuous score and evaluate in these modified grade units. | Predict one of 200 mutually exclusive species. Apply softmax across class logits. Use top-one classification error. |
| Concepts | Instance-level ordinal findings. Some findings were recorded only if a participant ever had grade 2 or higher in either knee. The preprocessing assigns zeros for the protocol-defined unassessed findings. Fractional progression codes are truncated for single-image prediction. Drop concepts whose absence accounts for at least 95% of training observations. Standardize the remaining ten with training means and standard deviations. | Each image has 312 original binary attributes with a certainty code. The study uses species-level labels calculated from the training observations. Keep attributes present in at least ten species after voting, leaving 112. Consecutive attributes of related parts form query groups. |
| What an answer means | A grade for this knee/visit, in original concept units. Most findings have one reader, while joint-space narrowing and the target have multiple-reader procedures. | An answer in the simulation is normally a species template bit, with a per-image visibility rule. Sex, age, occlusion and ambiguous color names can make it a poor description of an individual. |

For an OAI column, compute the mean from observed, preprocessed training grades and the sample standard deviation with divisor $n_j-1$. Store both, reject columns with fewer than two observed values or zero variance, and reuse them for every validation/test prediction and raw human answer.

The ten OAI measurements comprise femoral and tibial osteophytes and sclerosis, medial and lateral, plus medial and lateral joint-space narrowing. Calcification appears in the main paper's general description but the supplement explicitly lists chondrocalcinosis among the discarded findings. Many concepts had never been assessed in low-grade patients, which motivated the target merge. A new dataset with unobserved labels requires its own missingness policy. [Appendix A](https://proceedings.mlr.press/v119/koh20a/koh20a-supp.pdf#page=1)

Inputs for the bird label builder are fitting rows with species ID, ordered binary annotations and certainty. Raw column IDs start at zero here. Species IDs and column IDs are zero-based. Preserve image IDs independently of row order. This pseudocode reproduces the released vote, including its tie convention.

```text
bird_schema(train, raw_names, species_count, minimum_species):
    counts = zeros(species_count, len(raw_names), 2)
    for row in train:
        for j in range(len(raw_names)):
            a = row.bit[j]
            if a == 0 and row.certainty[j] == 1: continue
            counts[row.species, j, a] += 1
    profile = integer(counts[:, :, 1] >= counts[:, :, 0])
    ids = [j in raw order where sum(profile[:, j]) >= minimum_species]
    # Consecutive runs in the complete name list determine release group IDs.
    group = -1
    groups = []
    old = NONE
    for j, name in enumerate(raw_names):
        prefix = name[0:10]
        if prefix != old:
            group += 1
            groups.append([])
        if j in ids: groups[group].append(index_of(ids, j))
        old = prefix
    return ids, profile[:, ids], groups

ids, profile, groups = bird_schema(training_rows, names, 200, 10)
for row in labeled_rows:
    target_by_image[row.id] = (profile[row.species], row.species)
    visible_by_image[row.id] = (row.certainty[ids] != 1)
```

The code sets even a 0–0 tie to one. This is a detail to reproduce or replace explicitly if a new collection has empty species–attribute cells. A tie differs from a strict “more than half” vote. The encoder learns the resulting template on every image of the species, including photos where the part is hidden. Species labels provide offline supervision and simulated answers. A deployed classifier uses neither the unknown species nor its lookup table. For a new schema use explicit part names and verify membership, since the release's ten-character rule depends on ordering and spelling. [Released aggregation](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/CUB/generate_new_data.py#L65-L98) · [Grouping](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/CUB/tti.py#L194-L266)

## Fit the encoder and task head

For OAI, $g$ pools an ImageNet-pretrained residual network (ResNet-18) and applies an affine projection to ten real-valued standardized measurements. Keep this projection signed. The nonlinear $f$ has two rectified hidden layers of width 50 and one linear scalar output. For birds, fine-tune an ImageNet-pretrained Inception-v3 encoder with one logit per attribute. A **logit** $s$ is an unrestricted number whose sigmoid $1/(1+e^{-s})$ gives the predicted probability. The standard bird head is a single affine map from 112 values to 200 class scores. Its coordinates and their order must match throughout training and deployment. [Appendix B.1–B.2](https://proceedings.mlr.press/v119/koh20a/koh20a-supp.pdf#page=2)

| Regime | Inputs to the head while it learns | Unaided inference | Which gradients change the encoder? |
|---|---|---|---|
| Independent | True standardized findings or binary species attributes | Predicted standardized findings, or predicted probabilities in the released independent bird recipe | Concept loss only. The head can be fitted separately. |
| Sequential | Predictions of a previously fitted encoder on training inputs | Same representation as the training predictions, normally raw logits for birds | Concept loss in stage one. No task gradient in stage two. |
| Joint | Outputs of the encoder as it changes, normally raw logits for birds | Same connection as training | Both the task and concept gradients reach the encoder. A sigmoid-connected ablation applies a sigmoid before the task head during both phases. |

The difference between the last two rows lies in which parameters can change, even if a forward pass looks identical. If $z=g(x)$ and the head consumes $h(z)$, a joint update of the encoder receives the task derivative through $f$ and $h$ plus the direct concept derivative. For binary logits the derivative of unweighted binary cross-entropy is $\sigma(z)-c$. In the sigmoid-connected joint model the **task** derivative additionally includes $\sigma(z)(1-\sigma(z))$. A sigmoid can attenuate this route for saturated logits. This is a mechanism to test, not a measured explanation for an accuracy difference. [Section 3 and Section 6.2](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf#page=3)

Inputs for fitting are aligned batches of $(x,c,y)$, a fixed nonempty feature schema, and per-stage update budgets and validation rules. The algorithm below specifies the core single-output-path objective for fully labeled rows. OAI targets arrive in merged grade units and concepts already in train-standardized units. For birds, `mode` is probability for independent, logit for ordinary sequential/joint, or probability for the joint sigmoid ablation. The weight vector is one per attribute with $w_j=n_{0j}/n_{1j}$ in the weighted bird recipe, computed on training rows with both labels represented. Knee concept errors use unit weights in this block. Shapes are $B\times K$ for concepts and $B\times D$ for scores, with $D=1$ or 200. An update means clear prior gradients, differentiate the scalar loss and step only the named trainable parameters. Each loop traverses the training split for its configured budget and restores the selected validation checkpoint, including its running statistics. Use minimum concept error for concept-only fitting, minimum target error for fitting a task head, and target error to select a checkpoint within each joint run. Across the resulting runs at different concept weights, qualify only those selected checkpoints meeting a declared concept-error ceiling, then minimize target error among them. For knees use target RMSE and the average of the separate per-concept RMSEs. For birds use species top-one error (smallest class ID at a tie) and average binary error after thresholding each sigmoid (the tutorial assigns a tie at 0.5 to absence). The paper reports its chosen weights but gives no numerical general-purpose concept ceiling. Supply that ceiling as an application input, or in a first comparison use the validation error of the separate concept encoder plus an explicitly chosen tolerance. Use the earliest tied checkpoint within a run and the earliest declared setting for an across-run tie. The caller returns a failure when no joint run qualifies.

```text
readout(s, mode):
    if mode == probability: return sigmoid(s)
    return s                                # standardized real or raw logit

component_loss(s, c, task, w):
    if task == knee: return (s - c)^2       # elementwise
    return w * (softplus(s) - c*s)          # w[j] scales both labels in released bird code

task_loss(scores, y, task):
    if task == knee: return mean((scores[:,0] - y)^2)
    return mean_i(logsumexp(scores[i,:]) - scores[i,y[i]])

fit(regime, task, mode, batches, g, f, w, lambda):
    if regime in {independent, sequential}:
        for x, c, y in concept_stage(batches):
            s = g(x)
            L = mean_i(sum_j(component_loss(s,c,task,w)[i,j]))
            if task == bird: L = L / width(s)
            update(g, L)
        restore_selected(g)
        freeze_parameters_and_running_statistics(g)
        for x, c, y in head_stage(batches):
            if regime == independent: u = c
            else: u = stop_gradient(readout(g.eval(x), mode))
            update(f, task_loss(f(u), y, task))
        restore_selected(f)
    else:                                   # joint
        for x, c, y in joint_stage(batches):
            s = g(x)
            u = readout(s, mode)
            Lc = mean_i(sum_j(component_loss(s,c,task,w)[i,j]))
            Ly = task_loss(f(u), y, task)
            update({g,f}, (Ly + lambda*Lc)/(1 + lambda*width(s)))
        restore_selected({g,f})              # within this fixed-lambda run
    return eval_mode(g), eval_mode(f), mode

predict(g, f, mode, x, task):
    s = g(x)
    u = readout(s, mode)
    scores = f(u)
    if task == knee: return u, scores[:,0]
    return u, softmax_across_species(scores), first_argmax_across_species(scores)

# Joint setting selection. Each run starts from a fresh copy of the starting state.
for j, lam in enumerate(candidate_weights):
    models[j] = fit(joint, task, mode, batches, copy(g_start), copy(f_start), w, lam)
    gg, ff, mm = models[j]
    S = gg(validation_images)                         # same row order as c_val and y_val
    Z = ff(readout(S, mm))
    if task == knee:
        c_err[j] = mean_cols(sqrt(mean_rows((S-c_val)^2)))
        y_err[j] = sqrt(mean((Z[:,0]-y_val)^2))
    else:
        c_err[j] = mean((sigmoid(S)>0.5) != c_val)
        y_err[j] = mean(first_argmax_across_species(Z) != y_val)
ok = [j in setting order where c_err[j] <= supplied_concept_error_ceiling]
return UNQUALIFIED if len(ok) == 0 else models[min(ok, key=j -> (y_err[j], j))]
```

Here $w_j=n_{0j}/n_{1j}$ for the released weighted bird configuration. Reject or redesign a constant column before estimating a ratio with no positives. The code uses this as a scalar multiplier on **both** binary outcomes for a given attribute. Appendix B.2 motivates balancing rare positive examples. A positive-only multiplier gives a different loss and gradient. For example at zero logit and $w_j=9$, a negative example contributes gradient $+4.5$ with the release's weight and $+0.5$ with positive-only weighting. The block sums coordinates and divides by $K$ on the bird concept-only path, matching the released reduction at unit stage-one concept weight. In a joint model, averaging only the concept sum while keeping $\lambda$ fixed changes its weight relative to the task. The joint denominator in the block matches the normalized recipe and rescales both gradients. The OAI joint implementation masks undefined values, sums weighted squared errors over concepts, averages rows and divides the combined loss by one plus the total concept weight. To extend the formula, sanitize missing targets before subtraction, then set their terms to zero. Do not feed a missing vector into an independent head trained on complete measurements. [CUB trainer](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/CUB/train.py#L82-L160) · [OAI loss](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/OAI/models.py#L529-L584)

For a release-style Inception training step with auxiliary supervision, obtain both main and auxiliary attribute logits from the same backbone. Evaluate the displayed loss separately on each branch, using the **same** task head for both in joint training. Add the main loss and 0.4 times the auxiliary loss before one backward pass and optimizer step. Use only the main branch in evaluation. The sequential CUB implementation can materialize stage-one predictions and train the head from these files. Preserve the same encoder checkpoint through both stages. The independent head receives labels on the same coordinates without needing the images. The sequential head receives detached features from that checkpoint. Store the image ID and the ordered schema with every cached row. The pinned export calls its train-transform function even for validation/test cache generation. Direct inference uses a separate evaluation loader. The tutorial freezes running statistics and uses deterministic evaluation views to make repeated predictions comparable. The OAI sequential release freezes encoder parameters but calls training mode on the full model in training epochs, so freezing the parameters alone does not guarantee fixed batch-normalization statistics. [Joint forward](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/CUB/template_model.py#L22-L50) · [Cache export](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/CUB/generate_new_data.py#L174-L207)

For image input, Appendix A describes resizing knee radiographs to 512 × 512, scaling by the maximum pixel value, then z-scoring. The pinned loader consumes already processed images and replicates their grayscale channel three times. Use the corresponding preprocessed arrays for an existing OAI checkpoint. For a new build, record the maximum and centering convention; one explicit tutorial choice is to scale each nonblank image by its own maximum and then apply one scalar mean and standard deviation fitted over scaled training pixels, with no random translation at evaluation. Reject blank images and zero training variance. Appendix B.2 describes center crop and resize to 299 for bird inference. The pinned direct loader instead center-crops to 299 with its preliminary resize commented out, scales pixel values to [0,1] and applies $(v-0.5)/2$ per channel. Its pretrained Inception constructor enables another internal channel transform by default. For a release-based bird checkpoint, keep that loader and the checkpoint's internal transform together for validation, calibration, cached views and prediction. For a new domain, freeze the input recipe used by its starting encoder before collecting cached features. [OAI inputs](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/OAI/dataset.py#L100-L129) · [CUB loader](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/CUB/dataset.py#L130-L159) · [Inception preprocessing](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/CUB/template_model.py#L164-L173)

The published OAI image training uses batch size 8, random horizontal and vertical translations, and fine-tunes the last 12 convolutional layers. It searches initial Adam rates of 0.00005, 0.0005 and 0.005, halves the rate every ten epochs, and selects within 30 epochs. The separate independent regressor in the code has its own fitter and stopping procedure. The CUB supplement specifies training crops of 299 pixels, color jitter and horizontal flips, batch size 64, stochastic gradient descent with momentum 0.9, candidate rates of 0.001 and 0.01, constant or stepped schedules, and two regularization strengths. The main paper selects $\lambda=1$ on OAI and $0.01$ on CUB. Treat these as task and reduction specific. In the pinned CUB trainer, a normal run selects by held-out validation accuracy. Its refit flag pools train and validation and saves the best training-accuracy checkpoint. Example independent and sequential *head* commands omit that flag. The paper describes the pooled refit as its experimental protocol. The public commands alone cannot identify which stored checkpoint generated a particular figure. [Training details](https://proceedings.mlr.press/v119/koh20a/koh20a-supp.pdf#page=2) · [Independent regressor](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/OAI/models.py#L179-L211)

## Ask a question, write the answer, then recompute the prediction

The score that people see and the coordinate the head reads can have different units. Training the head on binary attributes and passing $\sigma(g(x))$ at test time lets a correction write 0 or 1 directly. A head trained on logits instead needs a logit-valued intervention. Writing a zero logit means probability 0.5. Taking the logit of a hard 0 or 1 yields an infinite value. Koh et al. used a finite per-concept substitute, the 5th or 95th percentile of the predicted logit. A rare attribute can have a nonpositive 95th percentile. Always inspect the two endpoint probabilities: a requested positive value may still encode probability below 0.5. [Section 6.2](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf#page=8)

Inputs for the following portable protocol include an encoder/head pair in evaluation mode, the retained concept order, reference targets indexed by image ID for the offline curve, and an answer source for each image. A single-image call passes a vector of width $K$ to the head (equivalent to adding and removing one batch axis). The caller uses the smallest species ID on a score tie. Use a recorded random permutation generator and seed per image and trial; identical group permutations should be shared by all compared models. Group members use retained column indices. Knee answers arrive in original ordinal units; bird answers are binary. For a real user, “unknown” means skip. To emulate the appendix's bird simulation, give the answer provider the reference species bits and visibility separately and select the invisible-as-absent policy. A skipped member still counts as part of its group's attempted query. Percentiles below use sorted training predictions with linear interpolation between adjacent order statistics at position $(n-1)p$. Empty training sets and nonpositive standard deviations invalidate their respective calibrations.

```text
calibrate_logits(frozen_g, training_images):
    S = stack_rows(frozen_g(image) for image in training_images)
    require nonempty finite S
    return per_column_quantile(S, 0.05), per_column_quantile(S, 0.95)

rank_knee(val_u, val_raw_c, val_y, f, mu, sd):
    # Rows complete for this comparison. Never supply test labels here.
    base = sqrt(mean((f(val_u)[:,0] - val_y)^2))
    for j in columns(val_u):
        v = copy(val_u)
        v[:,j] = (val_raw_c[:,j] - mu[j]) / sd[j]
        gain[j] = base - sqrt(mean((f(v)[:,0] - val_y)^2))
    return sort_indices_by_descending(gain, tie=ascending_column)

correct(u, members, answer, mode, invisible_policy, lo, hi, mu, sd):
    v = copy(u)
    for j in members:
        status, a = answer(j)                # observed, invisible, or unknown
        if status == unknown: continue
        if status == invisible:
            if invisible_policy == keep: continue
            a = 0                            # appendix bird simulation only
        if mode == standardized: v[j] = (a - mu[j])/sd[j]
        if mode == probability:  v[j] = a
        if mode == logit:        v[j] = hi[j] if a == 1 else lo[j]
    return v

curve(images, reference_y, U_by_id, f, mode, task, groups, knee_order, budget, seed, calibration, answers, policy):
    ids = [row.id for row in images]; require nonempty ids with no duplicates
    require set(ids) == keys(reference_y) == keys(U_by_id)
    if budget > 0: require set(ids) == keys(answers)
    for row in images:
        v = copy(U_by_id[row.id])
        order = knee_order if task == knee else seeded_permutation(groups, seed, row.id)
        # knee_order contains column IDs; bird order contains lists of column IDs
        require 0 <= budget <= len(order)
        for q in 0..budget:
            if q > 0:
                members = [order[q-1]] if task == knee else order[q-1]
                v = correct(v, members, answers[row.id], mode, policy,
                            calibration.lo, calibration.hi, calibration.mu, calibration.sd)
            scores = f(v)
            pred[row.id,q] = scalar(scores) if task == knee else first_argmax(scores)
    for q in 0..budget:
        if task == knee: error[q] = sqrt(mean((pred[id,q] - reference_y[id])^2 for id in ids))
        else: error[q] = mean(pred[id,q] != reference_y[id] for id in ids)
    return pred, error

# Offline caller: the schema, quantiles, means and standard deviations come from training.
# For knees construct the fixed order on held-out validation rows before touching test rows.
calibration = record(lo=NONE, hi=NONE, mu=NONE, sd=NONE)
knee_order = NONE
if mode == logit: calibration.lo, calibration.hi = calibrate_logits(g, training_images)
if task == knee:
    calibration.mu, calibration.sd = mu, sd
    val_u = stack_rows(g(row.image) for row in val_rows)
    knee_order = rank_knee(val_u, val_raw_c_aligned, val_y_aligned, f, mu, sd)
U_test = {row.id: readout(g(row.image),mode) for row in test_rows}
pred, test_error = curve(test_rows, test_y, U_test, f, mode, task, groups, knee_order,
                         budget, seed, calibration, test_answers, policy)

# Real single-image use: skip reference_y, curves and oracle lookup.
u = readout(g(image), mode)
before = f(u)
v = correct(u, selected_columns, human_answer, mode, keep,
            calibration.lo, calibration.hi, calibration.mu, calibration.sd)
after = f(v)                                 # knee scalar or bird species scores
return before, after, v
```

For a knee model with $\mu_j=1$, $s_j=0.5$ (training standard deviation), the clinician's raw grade 2 becomes $+2$, while grade 1 becomes zero. Replacing a predicted standardized 0.3 with a raw grade 1 directly would make the head read a different finding. For a two-species example let class scores be $(0, u_1-u_2-1)$, starting with logit coordinates $(0.2,0.7)$. Correcting the first to its high percentile 3 makes the second species' score $1.3$, so it wins. Writing binary 1 instead gives $-0.7$, leaving the first species ahead. No other coordinate, encoder weight or patient/bird state changed. Positive and negative bits within one color group may both need updating. The species head has a single class decision; its attribute logits are separate binary predictions and need not sum to one.

Three experiment choices matter when comparing a new curve to Figure 4.

- **Knee ordering.** Appendix B.3 ranks separate singleton corrections on validation data and applies one fixed order to test cases. The block implements its description using aggregate target root mean squared error (RMSE). It does not re-rank after each edit. The pinned code instead chooses the largest reduction in absolute error for each validation row, then counts how often each concept wins. A large improvement for one row can outweigh many small gains in the aggregate metric and lose the vote. The code's analysis split can be changed, so set it explicitly. Its example evaluation commands pass precomputed orders. [Appendix B.3](https://proceedings.mlr.press/v119/koh20a/koh20a-supp.pdf#page=3) · [Released ordering](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/OAI/intervention_model.py#L161-L207)
- **Bird visibility and calibration.** Section 6.2 describes replacing only visible values and using training-set percentiles. Appendix B.3 instead writes absence for an invisible queried coordinate. The released visibility flag applies that zero *before* converting it to the low percentile on the logit path. The pinned script always reads raw instance bits and visibility from the test metadata file, while its prediction split is selectable. Explicitly align split and image IDs before combining the records; equal array lengths cannot establish alignment. The pinned script computes quantiles from predictions returned for the evaluation split (test by default). This uses the evaluation feature distribution even though it needs no species labels for the quantiles. Define the policy, store training calibrations with the model, and use identical units in every comparison. An unobservable present feature is different from a verified absence. [Section 6.2](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf#page=8) · [Appendix B.3](https://proceedings.mlr.press/v119/koh20a/koh20a-supp.pdf#page=3) · [Pinned script](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/CUB/tti.py)
- **Bird budget and uncertainty.** One random group per question can edit several bits. The released script samples distinct groups afresh per image for each budget; its README uses five trials and the function returns their maximum accuracy, then the script averages across supplied models. Taking the best trial is optimistic relative to expected performance. The portable protocol uses prefixes of a fixed per-image random permutation so adjacent budgets share a trajectory. For several independently seeded permutations, report their mean and dispersion, plus the number of attempted questions and actually observable edits. Neither this change nor using training quantiles can be assumed to reproduce the exact plotted curve. [Released trial loop](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/CUB/tti.py#L23-L47) · [Readout and aggregation](https://github.com/yewsiang/ConceptBottleneck/blob/d6353f270702b92feb5b084a6fd065f891d583f8/CUB/tti.py#L118-L162)

## What the experiments establish

| No corrections, held-out test | OAI target RMSE | CUB species error | OAI mean concept RMSE | CUB mean attribute error |
|---|---:|---:|---:|---:|
| Independent | 0.435 ± 0.024 | 0.240 ± 0.012 | 0.529 | 0.034 |
| Sequential | 0.418 ± 0.004 | 0.243 ± 0.006 | 0.527 | 0.034 |
| Joint | 0.418 ± 0.004 | 0.199 ± 0.006 | 0.543 | 0.031 |
| Standard, matched bottleneck width without concept supervision | 0.441 ± 0.006 | 0.175 ± 0.008 | 0.680 via probe | 0.093 via probe |
| Standard, no bottleneck | 0.443 ± 0.008 | 0.173 ± 0.003 | — | — |
| Multitask auxiliary concepts | 0.425 ± 0.010 | 0.162 ± 0.002 | — | — |

The task entries give the paper's mean ± two standard deviations over seeds. The concept columns give the reported means. The standard model's probe measures how well a separate linear predictor can recover each concept. Similar task errors with and without the unsupervised bottleneck suggest width alone did little in this comparison. CUB's multitask result illustrates the potential value of concept labels when the application only needs class predictions. The independent and sequential models use the same concept-learning scheme; differing fitted seeds or execution details can yield small numerical differences. [Tables 1–2](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf#page=4)

Figure 2 plots per-concept correlations on OAI and F1 scores on CUB. The learning curves indicate that on OAI the sequential model reached roughly the full-data standard model's target RMSE with about a quarter of the examples according to the authors. Each retained example supplied extra supervision. The study subsampled examples and used full-data hyperparameter choices with early stopping. It did not match the time spent annotating concepts. The authors' linear analysis also has narrow conditions. For isotropic Gaussian inputs of dimension $d$, $k$ linearly generated noisy concepts, orthonormal concept directions, unit target coefficient and independent noise, Appendix C fits the two least-squares stages on *separate* samples of size $n$ each. Against a direct regression on $n$ examples, the asymptotic **excess** mean squared error ratio is at most $((k/d)\sigma_Y^2+\sigma_C^2)/(\sigma_Y^2+\sigma_C^2)$. Small $k/d$ and relatively low concept noise improve this bound. It gives neither the nonlinear experiment's sample savings nor a cost-matched data guarantee. [Figure 2](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf#page=5) · [Appendix C](https://proceedings.mlr.press/v119/koh20a/koh20a-supp.pdf#page=4)

Figure 3 illustrates selected successful edits. Figure 4 gives the population comparison. On OAI two oracle concepts lowered target RMSE from above 0.4 to about 0.3 in the main nonlinear bottlenecks. Once all ten have been replaced, only $f$ matters, and the independent model achieved the lowest error. Independent training exposes $f$ to exactly that input type. The under-supervised joint control ($\lambda=0.01$ on OAI) finished slightly worse than its own starting error. Replacing the nonlinear OAI head by a linear one reduced the benefit despite similar starting accuracies. On CUB the ordinary joint-logit model initially benefits, then its errors level off and partly rebound. The sigmoid-connected joint alternative had worse unaided species error (0.224 versus 0.199) but more effective interventions later in the curve. The paper's broad caption calls the joint curve an exception; its plotted endpoint is still below its initial error. Higher downstream flexibility, coordinate alignment, the distribution of corrected inputs, overlapping concept information, and the selected query order can all influence these curves. Comparing two checkpoints with similar average concept accuracy does not isolate any one cause. [Figures 3–4](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf#page=7) · [Section 6.2](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf#page=8)

Figure 5 assigns each training species a Places background category, then shuffles that assignment for testing. On the shifted images, species error was 0.627 for the standard model, 0.482 for joint, 0.496 for sequential and 0.482 for independent. Attributes shared across species can weaken the background shortcut in this construction. Separate concept supervision, bottleneck constraints and optimization change together. Testing new cameras, habitats or readers requires a separate held-out evaluation. A concept that itself tracks the background gives the head an easy shortcut. [Section 7 and Table 3](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf#page=8)

## Adapt a trained model to partially corrected inputs

Consider quality inspection of labeled product photographs. Operators can answer one question about an observable group such as seal color, but defects can occur on a hidden side. Collect instance-level answers with visibility, keep product lots together in splits, and retain the deployment class definitions. A CBM fits this case if the visible measurements carry enough information for the decision. A species template cannot be copied into this application. For a new encoder one can transfer visual backbone weights if the image domains are compatible. Replace its concept projection and head, initialize the new affine weight rows independently with a variance-scaled initialization and zero biases, and fit the three objectives with target-domain labels. This conversion changes predictions immediately. Copying an old species-classification head into different output classes has no defined meaning.

Suppose the team already has an acceptable probability-connected CBM on the **same** task and schema. If it fails mostly after one real correction, a cheaper change is to refit only the head on a training mixture of edited and unedited inputs. This proposal tests a specific distribution mismatch while preserving every input-to-concept measurement. It draws on the later idea of exposing a model to random corrections during training. Espinosa Zarlenga et al. use it with two input-dependent embedding vectors per concept and replace their mixing probability. Even after a full set of probability edits, those vectors can retain input information. Their Section 5.4 and Appendix A.12 also examine random interventions on ordinary bottlenecks. At intervention probability 0.25, Figure A.16 shows possible harm on their concept-incomplete CelebA task and small gains on CUB, which they treat as concept-complete. Those scalar baselines did not see the embedding model’s consistent benefit. Here the encoder stays frozen, and a training row receives at most one group of observable, instance-specific answers. This difference warrants a small matched trial only where a measured partial-correction problem matters. [Concept Embedding Models, Sections 3 and 5.4](https://proceedings.neurips.cc/paper_files/paper/2022/file/867c06823281e506e8059f5c13a57f75-Paper-Conference.pdf#page=4) · [Appendix A.12](https://arxiv.org/html/2209.09056#A1.SS12)

Inputs for the proposed head refit are the current frozen probability encoder, its existing linear head $W,b$, training rows with actual instance labels and visibility, disjoint named attribute groups, and a prespecified probability $p$ that an operator will attempt one random group. The target application here permits zero or one query; use the same group selection and abstention rule at evaluation. To isolate head training, the algorithm uses deterministic images, fresh plain stochastic gradient descent, no momentum or weight decay, and no encoder updates. Use a fixed seed for repeatable row shuffles and draws. The pre-existing checkpoint remains an eligible candidate. The caller takes nonempty precomputed rate and evaluation-seed lists, feature groups, a nonnegative unaided-error tolerance $\tau$, and the expected assisted fraction $p_{\rm use}$ as inputs. The unused calibration record holds empty fields; probability edits never index them. Validation image IDs, labels and answers are disjoint from fitting records.

```text
adapt_head(cache, W_old, b_old, rows, groups, p, rate, steps, batches_per_pass):
    require 0 <= p <= 1 and len(groups) > 0
    W, b = copy(W_old), copy(b_old)
    checkpoints = []
    for step, batch in enumerate(shuffled_training_batches(rows, steps), start=1):
        U = stack_rows(cache[row.id] for row in batch)
        V = copy(U)
        for i, row in enumerate(batch):
            if uniform_random() < p:
                members = uniform_choice(groups)
                for j in members:
                    if row.observed[j]: V[i,j] = row.answer[j]
        S = V @ transpose(W) + b
        R = softmax_rows(S) - one_hot(batch.class_id)
        W = W - rate * transpose(R) @ V / len(batch)
        b = b - rate * column_sum(R) / len(batch)
        if step % batches_per_pass == 0 or step == steps:
            checkpoints.append((copy(W), copy(b)))
    return checkpoints
# Select the operating model using held-out rows only. Both fits start from the same old head.
# p_use is the expected fraction of one-question visits; tau is the tolerable unaided error increase.
# curve uses the SAME validation permutation per image across models for a given trial.
freeze_parameters_and_running_statistics(g0)
train_U = {row.id: sigmoid(g0.eval(row.image)) for row in fitting_rows}
val_U = {row.id: sigmoid(g0.eval(row.image)) for row in val_images}
candidates = [(0, W0, b0)]                            # untouched model wins an exact tie
for train_p in unique([0, p_use]):
    for rate in candidate_rates:
        for W,b in adapt_head(train_U,W0,b0,fitting_rows,groups,train_p,rate,steps,batches_per_pass):
            candidates.append((train_p,W,b))
for h, (train_p, W_h, b_h) in enumerate(candidates):
    f_h = function(u): return W_h @ u + b_h
    for t in evaluation_seeds:                        # require at least one trial
        _, e[t] = curve(val_images, val_y, val_U, f_h, probability, bird,
                        groups, NONE, 1, t, unused_calibration, val_answers, keep)
    E[h,0], E[h,1] = mean_trials(e[t][0]), mean_trials(e[t][1])
eligible = [h where E[h,0] <= E[0,0] + tau and
            (h == 0 or p_use == 0 or E[h,1] < E[0,1])]  # tau >= 0; baseline eligible
winner = min(eligible, key=h -> ((1-p_use)*E[h,0] + p_use*E[h,1], h))
_, W1, b1 = candidates[winner]
u = sigmoid(g0.eval(new_image))
members = uniform_choice(groups) if this_visit_is_assisted else []
for j in members:                                     # same policy as evaluation
    if user_observed[j]: u[j] = user_answer[j]
return softmax(W1 @ u + b1), first_argmax(W1 @ u + b1)
```

At initialization, both the old and the copied head return exactly the same scores for identical inputs, edited or unedited. There is no new residual, normalization state or input bypass. With two classes, zero initial scores, true class ID 1 (the second class) and $v=(1,0.4)$, the first class has residual $+0.5$. Its weight row takes a step $-\eta(0.5,0.2)$ for this single example; the second row takes the opposite step. The bias changes too. In an actual warm start the same rule uses its inherited probabilities. The encoder and calibration stay fixed, but the first head update can already change *unaided* class scores. This example is analytical, not a training result.

For a modest trial, first compare the untouched checkpoint and an unedited-only head refit ($p=0$). Pair the latter with an edited refit using the expected assisted fraction, identical rows and the same update budget. If the operating rate is unknown, show both zero-query and one-query errors rather than choosing a convenient mixture. As a proposed search for this fixed-feature head, try two constant learning rates. Derive the first from a reference fitting batch so the first weight update has norm about $10^{-3}$ of the copied weight norm, using $\eta=10^{-3}\lVert W\rVert_F/\lVert\nabla_W L\rVert_F$ when both are nonzero. Try one tenth of that rate as the second. For a zero weight norm use a small fixed probe such as 0.001; if the reference gradient vanishes choose a nondegenerate batch before setting the scale. Limit each trial to five passes with no warmup or decay; include the starting checkpoint during selection. These are proposed *equal* budgets for two arms, not optimal settings. If neither arm moves, inspect gradient and feature scales before spending more. For any positive assisted fraction, retain a refit only if its one-question error improves on the untouched model and its unaided error remains within tolerance. If no visits use a correction, select on unaided error alone. Freeze the selected recipe before comparing on unseen lots and with actual operator answers.

Training and validation caches together cost $O((N_{\rm train}+N_{\rm val})K)$ numbers plus IDs, labels and visibility. Each stored head checkpoint adds $D(K+1)$ numbers. For dimension $K$ and $D$ classes, each updated row requires a head forward and gradient of order $KD$. The encoder costs one evaluation per training and validation image up front, independent of how many fits, checkpoints or query seeds share these fixed views. For $H$ candidate heads, $T$ query seeds and zero- and one-question validation, the shown loop costs $2HTN_{\rm val}$ head evaluations. Count validation, hyperparameter trials and human time. At deployment cache one $K$-vector per active example and rerun a head per query. A joint encoder refit would invalidate that feature cache, change the meaning of stored logit percentiles and require new calibration. Keep image preprocessing, feature order, prediction units, calibration and the selected head together. For an interrupted training trial also store its optimizer/schedule state, data position, random-generator state and selected epoch. Changing any of the encoder, transform or schema invalidates a cached feature matrix.

Two limits can change the design choice. First, a soft score can conceal task information within the range decoded as a single concept label. Mahinpei et al. demonstrated this on controlled concept-learning tasks. Compare the soft head, a separately refitted head on hard bits, and a ground-truth-concept-only head. Stratify by attribute combinations and visibility. A drop after discretization can reflect lost useful uncertainty as well as information unrelated to the intended concepts. Second, if a critical hidden defect is absent from both the photo and the human's possible answers, editing an image-derived bottleneck cannot recover that measurement. Requesting a second view changes the available evidence. A direct image bypass may raise accuracy when annotations are incomplete, but it also changes what a complete coordinate edit controls. A model-output change under a genuine expert correction supports a claim about the predictor's response for that case. A causal effect of changing the actual object requires a different design and outcome. [Mahinpei et al., Section 3](https://arxiv.org/html/2106.13314) · [Koh et al., Sections 2 and 8](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf#page=9)

## Evidence and review

The pseudocode and numerical traces were checked as documentation. No model was trained or evaluated for this report.
