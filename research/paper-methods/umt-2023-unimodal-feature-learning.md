# Uni-Modal Teacher and Uni-Modal Ensemble: retain useful unimodal representations before judging fusion

## Conclusion and scope

**Uni-Modal Teacher (UMT) adds a training target for each encoder: match the features of a separately trained, fixed unimodal teacher while also learning the joint classification task.** It does not replace the joint classifier, multiply gradients after backpropagation, or initialize the student from its teachers. Uni-Modal Ensemble (UME), the companion baseline, keeps independently trained classifiers and combines their predictions. These are useful alternatives when each modality carries meaningful information about the same label. A good joint score can conceal poor individual representations; conversely, strong individual representations do not guarantee the best joint score.

The supplied study is Chenzhuang Du et al., *On Uni-Modal Feature Learning in Supervised Multi-Modal Learning*, ICML 2023, PMLR 202:8632–8656. This report uses the complete supplied 25-page version, including Appendices A–B, and the [official proceedings record](https://proceedings.mlr.press/v202/du23e.html). The primary practical reconstruction is supervised late fusion with complete, aligned modalities and a shared class vocabulary. The paper's semantic-segmentation transfer is described separately because it distills intermediate maps through a different graph.

**The useful decision is whether feature supervision improves the intended prediction under an explicit total budget.** The paper's comparison between a learned linear fusion head and averaged unimodal predictions is a candidate-selection heuristic, not a measurement of how many cross-modal features exist. A linear head on concatenated, separately computed features is still additive in its logits. The paper's feature-count theory also contains inconsistent printed conditions; it should not be presented as a convergence or generalization guarantee for the neural training recipe.

The authors say their code is in supplementary material (§4.5), but this extraction could not access that artifact or verify an official UMT repository. The linked OpenReview page presented a browser-verification challenge. Consequently, the report distinguishes the published method from explicit portable choices, especially loss reduction, averaging space, teacher mode, and preprocessing. It does not claim an executable reproduction or measured benefit.

## Method coverage

| Component | What changes | Coverage and boundary |
|---|---|---|
| Frozen-encoder linear evaluation | Fit a new classifier without changing the encoder | Implemented below as a diagnostic; use the same readout capacity and training budget across encoders |
| UMT | Add one feature-matching loss per modality to joint supervised learning | Complete teacher training, student initialization, updates, checkpoint selection, and label-free inference |
| UME | Independently train unimodal predictors, then average predictions | Complete probability-averaging route; original averaging space remains unverified |
| Empirical chooser | Compare frozen-feature linear fusion against UME | Both the paper-inspired heuristic and a budgeted candidate comparison are explicit; neither identifies latent feature types |
| Feature-count analysis | Order abstract features by predicting probability until a training criterion is met | Assumptions and printed inconsistencies explained; no neural-optimizer guarantee inferred |
| Transfer to unequal feature widths or more modalities | Add training-only projectors or another teacher–student pair | Concrete proposed recipes, gradients, initialization, and callers below |
| Scale-normalized distillation | Change the target geometry and schedule the matching weight | Concrete proposal, not a result from this paper |
| Intermediate fusion and segmentation | Match depth maps directly; predict RGB-teacher maps from fused RGB maps | Published direction; exact predictor and layer recipe remain incomplete without the supplementary code |

The synthetic datasets in Appendix A.10 explain the distinction between unimodal and relational signals; they are evidence about constructed distributions, not an additional deployed UMT component. Standard backbones, cross-entropy, optimizers, and image/audio transforms are inherited operations. Their interfaces are specified rather than reimplementing convolution or automatic differentiation.

## Construction and development

In ordinary late fusion, encoders produce features $z_m=E_m(x_m)$ and a head predicts from their concatenation. The cross-entropy gradient reaches an encoder only through its contribution to the joint prediction. Once other branches make a training example easy, the joint loss need not strongly reward further improvement of that encoder. This is a plausible mechanism for the measured probe gaps, rather than proof that every weak branch follows the same optimization path.

UMT first trains a separate supervised model $T_m$ on each modality and the same training labels. A new joint student receives both its task loss and a discrepancy between $E_m(x_m)$ and the fixed teacher feature $T_m^{\mathrm{feat}}(x_m)$. The 2021 same-author precursor, *Improving Multi-Modal Learning with Uni-Modal Teachers*, already gives this two-stage construction and a per-example squared feature distance in Eq. (3). The 2023 paper expands the feature abstraction, UME comparison, chooser, datasets, and theory; its Appendix A.2 calls the feature loss mean squared error. These formulations do not settle which feature axes the released implementation averages. [Precursor, §2 and Eq. (3)](https://arxiv.org/pdf/2106.11059)

Feature supervision itself is inherited from representation distillation. FitNets trains a student hidden layer and a regressor to match a teacher hint, then performs a further training stage. UMT instead uses one same-task unimodal teacher per branch alongside the joint task objective. FitNets is a useful precedent for adding a width-matching regressor, but it does not establish that a proposed UMT projector will improve this task. [FitNets, §2.2–2.3](https://arxiv.org/pdf/1412.6550)

Compared with [Gradient Blending](gradient-blending-2020-multimodal-training.md), UMT adds a target representation rather than selecting weights from held-out overfitting estimates. Compared with [On-the-fly Gradient Modulation with Generalization Enhancement](ogm-ge-2022-multimodal-gradient-modulation.md), it adds an objective with its own direction instead of editing the current encoder gradient and adding noise. UMT pays for teacher training and teacher forward passes. UME pays for separate training and retains all unimodal predictors at inference. These differences matter more than counting the number of exposed hyperparameters.

A later same-author study, *Improving Discriminative Multi-Modal Learning with Large-Scale Pre-Trained Models*, studies a different starting point: fine-tuned large unimodal models. Its Multi-Modal Low-Rank Adaptation method freezes those weights, inserts trainable low-rank changes, and jointly trains through averaged predictions (§3.2). It is a reason to include a small-update baseline when strong pretrained encoders already exist, not evidence that UMT requires low-rank adaptation or that its original results transfer unchanged. [MMLoRA, §3.1–3.2](https://arxiv.org/pdf/2310.05193)

## What the diagrams establish

The original PDF was rendered and visually inspected, not inferred from extracted text alone.

| Original location | Visual structure and reading | What it supports; what it does not |
|---|---|---|
| Figure 1, p.2 | Conceptual learned and unlearned feature groups | The authors' vocabulary; the areas are not measured feature counts |
| Figure 2 and Table 1, p.3 | Separate RGB and optical-flow probe curves across 20 epochs; dashed unimodal references; each method has its own curve | Persistent gaps for these branches under these runs; not an uncertainty interval or all-optimizer impossibility result |
| Algorithm 1, p.4 | Teacher features and student features feed distinct losses; the update belongs to the multimodal model | The two-stage dependency and student-only update; no teacher optimizer is specified in this stage |
| Figure 3, p.6 | A schematic path reaches a zero-training-error region before the far corner representing independently learned features | An explanatory model; the shaded triangle and trajectories are not measured neural loss geometry |
| Figure 4 and Table 13, p.14 | Two teacher encoders sit beside two student encoders; each teacher connects to its own feature loss before fusion | Matching is branch-specific; the caption explicitly says the student encoders are randomly initialized |
| Figure 5 and Table 19, p.17 | A predictor sits between fused RGB maps and the RGB-teacher loss; depth maps match directly | The segmentation transfer changes the distillation graph; it is not direct matching of every fused tensor to a unimodal teacher |

The theory displays on pp.6 and 21 were also viewed. Their disagreement is present in the printed PDF, not just a text-extraction artifact. Figure/table images remain in the scratch evidence paths listed in the inspection record.

## Evidence and possible causes

The strongest evidence is the combination of joint-task results and frozen-encoder probes, rather than either alone. All numbers below are reported results, not reruns.

| Comparison | Result | Decision supported and qualification |
|---|---|---|
| VGG-Sound frozen RGB probe, Table 1 | Linear fusion 15.56%; unimodal training 23.17% | A joint-trained encoder can be a worse standalone representation under this linear-probe protocol |
| UCF101 frozen optical-flow probe, Table 1 | Linear fusion 48.08%; unimodal training 74.99% | The gap is substantial here; it is task-, branch-, and training-recipe-specific |
| VGG-Sound joint top-1, Tables 5 and 13 | Baseline 49.46%; UMT 53.46% at weight 50 | Matching teacher features helps this reported recipe; extra training compute and teacher selection must be charged in a new comparison |
| Kinetics-400 joint top-1, Table 13 | Baseline 74.25%; UMT 76.77% | A second dataset supports the recipe; video availability and preprocessing affect historical reproducibility |
| UCF101 top-1, Table 9 | UME 86.8%; linear fusion 82.3%; OGM-GE 84.0% | Independent models plus averaging are a serious baseline, not a fallback presumed inferior to fusion |
| ModelNet40, Table 10 | UME 91.92 ± 0.14; vanilla 90.09 ± 0.58 | A second UME-favorable case; preserve the printed uncertainty and comparison conditions rather than assuming a common rerun protocol |
| VGG-Sound controls, Tables 8 and 14 | Label self-distillation 49.7; feature self-distillation 49.9; modality dropout 51.37; UMT 53.46 | The chosen unimodal teachers matter in these comparisons; this does not isolate every contribution of teacher quality, regularization, and total compute |
| VGG-Sound independently distilled branches, Table 18 | Branch probes 25.99/46.00 and joint 52.98; UMT probes 24.43/45.89 and joint 53.46 | Improving each probe more does not necessarily maximize the joint objective |

There is a source discrepancy worth preserving: Table 7 prints 18.3 for the VGG-Sound audio probe of the multimodal baseline, whereas Table 1 prints 43.44 for linear fusion. The report does not silently replace either number or use their difference as a method effect. Table 7's Kinetics audio UMT probe is also 21.6 versus unimodal 23.5, so the evidence does not say UMT universally reaches teacher-level probe accuracy.

The paper selects some classes to illustrate fusion benefits (Tables 2, 16, and 17). Such subsets explain possible failure patterns; they are not unbiased estimates of aggregate improvement. Table 4 reuses frozen unimodal encoders but evaluates pieces of a newly fitted joint head. A drop there is about that head's standalone use, not evidence that frozen encoder weights forgot their features.

**The chooser has a causal limitation.** For a concatenated affine head,

$$
W[z_1;z_2]+b=W_1z_1+W_2z_2+b.
$$

It can change class-specific weights and scales relative to fixed averaging, while remaining additive in the input branches. Thus a gain can come from readout fitting or calibration. For example, let each branch expose one binary value and let the label be their exclusive-or. An affine concatenation head cannot separate all four pairs; a nonlinear head can represent that relationship. Training separate nonlinear encoders followed by an additive head does not remove this limitation on the four-point problem. The paper's relational synthetic dataset uses a nonlinear joint classifier, so it should not be used to prove equivalent expressivity of the real-task linear head.

Hessel and Lee explicitly distinguish additive logits from conditional interactions and evaluate a fixed model after removing its interaction component. Their empirical multimodally-additive projection is a more direct diagnostic for that narrower question; it still depends on predictions for recombined inputs that may be unlike natural pairs. The optional implementation below keeps this diagnostic separate from model selection. [Hessel and Lee, §3–4 and Algorithm 1](https://aclanthology.org/2020.emnlp-main.62.pdf)

### Read the theory as a conditional abstraction

Definitions 3.1–3.3 describe abstract features that vote correctly with probability $p$, incorrectly with probability $\epsilon=p/c$, and otherwise abstain, for $c>1$. The imagined learner takes features in decreasing priority until its training criterion is met. This is not a derivation of which neural features stochastic gradient descent will learn. The loss used in the proof counts wrong votes minus correct votes; it is not zero-one classification error.

Writing $b_1,b_2$ for separately learned feature counts and $k_1,k_2,k_p$ for the joint learner's two unimodal counts and paired-feature count, Theorem 3.4(a) states $k_1+k_2+k_p\le\min(b_1,b_2)$; part (b) states worse isolated-modality performance. Those are claims within the priority-and-stopping abstraction, not measured neural feature counts or an optimizer-independent result. The replacement-feature proof also has cases with unchanged voting probability, so its language about strictly increasing prediction probability requires care.

Theorem 3.4(c) prints a condition with a **plus** $\Delta(\delta)$ on the extra-unimodal side. That condition gets easier as $\delta$ approaches zero even though the claimed confidence increases. The upper proof on p.21 does not justify its exponential-tail conclusion from the preceding upper bound, and its concluding sentence names the opposite winner. The lower paragraph on the same page instead gives the recoverable direction: extra unimodal predicting mass must exceed paired predicting mass by a sufficiently large positive gap. The proof also sets the expected signed vote to $p/2$, which requires $c=2$; the definition allows general $c>1$.

A limited independent deduction clarifies the scope. Let $X$ be the sum of the extra unimodal signed votes minus the extra paired signed votes, with $n>0$ terms, and let $D$ be the corresponding difference in sums of $p$. **If these signed terms are independent**, then $\mathbb E[X]=(1-1/c)D$. Each term lies in $[-1,1]$. For $0<\delta<1$ and $D>0$, a sufficient Hoeffding condition is

$$
D\ge\frac{\sqrt{2n\log(1/\delta)}}{1-1/c}
\quad\Longrightarrow\quad
\Pr(X\le0)\le\delta.
$$

For $c=2$ this recovers the lower paragraph's $\sqrt{8n\log(1/\delta)}$ gap. The marginal feature definitions alone do not establish the independence needed here. Even under those added assumptions, this compares a signed-vote surrogate at a random point; a larger correct margin need not change the predicted class. Theorem 3.5 further assumes that distillation raises feature-learning priority by a positive amount. It supplies no map from the implemented mean squared error or weight 50 to that priority change. These restrictions leave a useful hypothesis, not a guarantee that a particular student retains every teacher feature.

## Implement the method

### Inputs, contracts, and deliberate choices

The reference path handles single-label classification with $M\ge2$ complete modalities and $C\ge2$ classes. A training batch has aligned rows $X_m$ and integer targets $y\in\{0,\ldots,C-1\}^B$, with the same object identifier and semantic time interval across modalities. Every encoder returns a pooled feature matrix $Z_m\in\mathbb R^{B\times d_m}$. Each unimodal teacher has its own classifier; the student has a classifier over the concatenation. Parameters and mutable normalization buffers are separate objects across teachers and students.

`BACKBONE(spec, seed)` is a declared standard network constructor, not an unspecified learned helper. For a fresh convolutional/linear layer it draws independent Kaiming weights for a rectified-linear backbone; normalization scale/offset start at one/zero, running mean/variance at zero/one, and biases at zero. A supplied pretrained backbone instead loads a named, hashed checkpoint including buffers. `AFFINE(d, C, seed)` draws Xavier-uniform weights and zero bias. The published UMT reference student uses fresh backbones, even after its teachers have been trained. Backbone geometry, pooling, preprocessing, and seed are recorded in the recipe; an arbitrary pretrained backbone is a proposed starting condition, not a replacement for this source distinction.

`OPTIMIZER(parameters, spec)` and its `STEP` are standard primitives: the exact optimizer, momentum or Adam coefficients, weight decay, parameter groups, and numerical precision are in `spec`; state starts empty/zero and is local to that fit. `RATE(spec, epoch, step)` is a predetermined finite nonnegative learning-rate schedule, not a hidden validation-dependent operation. The portable route uses full precision, one batch per update, no gradient clipping, and no accumulation or distributed execution. Standard automatic differentiation, stable log-softmax/softmax, concatenation, serialization, and arithmetic need no method-specific implementation.

Each fit receives a serializable `prediction_contract`: version `probability_mean_v1`, class count, ordered class names, and a modality-indexed map of input shapes, preprocessing, and deterministic evaluation-view choices. Shared view timing/order is also recorded. Every teacher/head/student fit in one experiment uses that same contract. `FIT` binds it before initial evaluation; export copies it into the predictor, and `PREDICT` reads it after loading. Training transforms have a corresponding `modalities` map and shared alignment policy. A one-modality probe remaps both the data and these maps to key zero. Class ordering and view processing therefore survive export instead of relying on ambient experiment variables.

`TRAIN_VIEWS` produces one augmented view per object. The same realized tensor for a modality goes to its teacher and student; shared spatial or temporal choices across modalities preserve the task's alignment. `EVAL_VIEWS(object, prediction_contract)` applies the stored input rules and returns a nonempty, fixed ordered list of synchronized views for one object, each with batch dimension one. It never consumes labels. These interfaces must be implemented for the dataset before use; resampling teacher views independently changes the target. All splits use disjoint object/group identifiers, with training set `Tr`, development set `V`, and final held-out set `Q`. No labels from `Q` enter teacher training, chooser decisions, hyperparameter tuning, or checkpoint selection.

The chosen feature loss averages over examples **and coordinates**, separately for each modality, then sums modalities. For the unprojected path,

$$
L=\frac1B\sum_{i=1}^B-\log p_{i,y_i}
 +\sum_{m=1}^M\lambda_m\frac1{B d_m}
 \sum_{i=1}^B\sum_{j=1}^{d_m}(Z_{m,ij}-\operatorname{stopgrad}(T_{m,ij}))^2.
$$

This is an explicit portable interpretation of mean squared error. A per-example squared norm without division by $d_m$ produces a gradient $d_m$ times larger at the same weight. Published weight 50 therefore cannot be transferred without checking reduction, width, feature scale, and the number of matched layers. In the base two-modality path, both weights are 50 and task weight is one; all feature normalizers and projectors below are disabled.

All `REQUIRE` checks abort the enclosing experiment with a failed result and an explanation. A failed fit does not return a deployable partially trained model. Its earlier explicitly saved selection checkpoint remains a separate artifact; this report does not promise exact training resume. `SNAPSHOT` deep-copies parameters **and buffers**. `FIT` returns its selected snapshot, not a mutable alias to the final training model. Inputs and state must be finite before dependent computation; overflow is an error, not an implicit dropped batch.

```text
ROW_CE(logits[B,C], y[B]):
    REQUIRE B > 0 and C >= 2 and y has valid integer class indices
    REQUIRE every logit is finite
    return [-LOG_SOFTMAX(logits[i,:])[y[i]] for i in 0..B-1]

NORMALIZE_ROWS(Z[B,d], geometry, epsilon):
    REQUIRE d > 0 and all Z finite
    if geometry == "raw": return Z
    REQUIRE geometry == "unit" and epsilon > 0 and finite(epsilon)
    floor_squared = epsilon * epsilon
    REQUIRE finite(floor_squared) and floor_squared > 0 in the computation dtype
    squared = SUM(Z * Z, axis=coordinates, keepdim=true)
    REQUIRE all squared finite
    bounded = WHERE(squared > floor_squared, squared, floor_squared)
    # WHERE differentiates only its selected value; equality takes the constant floor.
    return Z / SQRT(bounded)

FORWARD(job, X):
    if job.kind == "uni":
        Z = job.encoders[0](X[job.modality])
        return job.head(Z), [Z]
    Z = [encoder(X[m]) for m,encoder in ENUMERATE(job.encoders)]
    return job.head(CONCAT(Z, axis=coordinates)), Z

BATCH_LOSS(job, X, y, epoch):
    logits, Z = FORWARD(job, X)
    task = MEAN(ROW_CE(logits, y))
    if job.kind != "umt": return task, {task: task, feature: []}
    feature = []; total = task
    for m in 0..len(job.encoders)-1:
        # Teachers stay frozen and in evaluation mode, including their buffers.
        with NO_GRADIENT:
            T = job.teachers[m].encoders[0](X[m])
        P = Z[m] if job.projectors[m] is IDENTITY else job.projectors[m](Z[m])
        REQUIRE shape(P) == shape(T) and shape(P)[0] == len(y)
        Pn = NORMALIZE_ROWS(P, job.geometry, job.epsilon)
        Tn = STOP_GRADIENT(NORMALIZE_ROWS(T, job.geometry, job.epsilon))
        e = MEAN((Pn - Tn) * (Pn - Tn), axes=(rows, coordinates))
        factor = 1 if job.ramp_epochs == 0 else MIN(1, (epoch + 1) / job.ramp_epochs)
        total = total + job.lambdas[m] * factor * e
        feature.append(e)
    REQUIRE finite(total)
    return total, {task: task, feature: feature}

FIT(job, Tr, V, fit_spec):
    REQUIRE Tr and V nonempty; fit_spec.epochs is a positive integer
    REQUIRE job trainable parameters are disjoint from every frozen parameter
    REQUIRE fit_spec.prediction_contract.C == job.C
    job.prediction_contract = COPY(fit_spec.prediction_contract)
    optimizer = OPTIMIZER(job.trainable_parameters, fit_spec.optimizer)
    best = SNAPSHOT(job); best_score = EVALUATE(best, V).accuracy; best_epoch = -1
    REQUIRE finite(best_score)
    history = []; update = 0
    for epoch in 0..fit_spec.epochs-1:
        SET_TRAIN(job.head, job.projectors, job.trainable_encoders)
        SET_EVAL_AND_FREEZE(job.frozen_encoders, job.teachers)
        for objects in SHUFFLED_BATCHES(Tr, fit_spec.batch_size, fit_spec.seed, epoch):
            X, y = TRAIN_VIEWS(objects, fit_spec.transforms)
            optimizer.ZERO_GRADIENTS()
            loss, parts = BATCH_LOSS(job, X, y, epoch)
            BACKWARD(loss)
            REQUIRE loss and every trainable gradient are finite
            optimizer.STEP(RATE(fit_spec, epoch, update))
            REQUIRE parameters and buffers of job are finite
            history.append({epoch, update, parts}); update = update + 1
        score = EVALUATE(job, V).accuracy
        REQUIRE finite(score)
        if score > best_score:
            best = SNAPSHOT(job); best_score = score; best_epoch = epoch
    SET_EVAL_AND_FREEZE(best)
    SAVE_SELECTION_ARTIFACT(best, fit_spec, history, best_epoch, best_score)
    return best, {accuracy: best_score, epoch: best_epoch, history: history}
```

Here `SET_EVAL_AND_FREEZE` disables parameter gradients, running-statistic updates, and training-only stochastic layers. Merely putting teacher calls under no-gradient does not freeze batch-normalization buffers or dropout. Student normalization buffers may still change during training; checkpoint selection restores their selected values. Evaluation freezes a detached prediction snapshot, leaving the fitted job's gradient flags unchanged. `FIT` explicitly sets its trainable modules to training mode at every epoch. There is one backward call for the summed objective. The teacher classifier does not participate in student distillation; the joint head receives only the task gradient. An encoder receives the task gradient plus its matching gradient, and a training-only projector receives the matching gradient only.

### Build the branches, select a route, and consume the result

`ENCODER_JOB` below creates the standard supervised model or frozen-feature readout. It expands the consequential distinction between reusing weights and matching a fixed target. `MAKE_STUDENT` is also the entry point for the concrete adaptations later: all changed fields reach the same loss and inference functions.

```text
ENCODER_JOB(kind, encoder_specs, class_count, seed, frozen_models=[]):
    job.kind = kind; job.C = class_count; job.projectors = []; job.teachers = []
    if kind == "uni":
        job.modality = encoder_specs[0].modality
        job.encoders = [BACKBONE(encoder_specs[0], seed)]
        head_width = encoder_specs[0].feature_width
        job.trainable_encoders = job.encoders; job.frozen_encoders = []
    else:
        REQUIRE kind in {"frozen_fusion", "probe"}
        job.encoders = [DEEP_COPY(t.encoders[0]) for t in frozen_models]
        SET_EVAL_AND_FREEZE(job.encoders)
        head_width = SUM(encoder.output_width for encoder in job.encoders)
        job.trainable_encoders = []; job.frozen_encoders = job.encoders
        # A probe uses a one-element modality list and the same concat forward.
    job.head = AFFINE(head_width, class_count, seed + 1)
    job.trainable_parameters = PARAMETERS(job.head, job.trainable_encoders)
    return job

MAKE_STUDENT(recipe, teachers, seed):
    REQUIRE len(teachers) == len(recipe.encoder_specs) >= 2
    M = len(teachers)
    REQUIRE recipe.lambdas has length M, every lambda finite and nonnegative
    REQUIRE recipe.project has length M and recipe.geometry in {"raw", "unit"}
    REQUIRE finite(recipe.epsilon) and recipe.epsilon > 0
    REQUIRE recipe.ramp_epochs is a nonnegative integer
    job.kind = "umt"; job.C = recipe.C; job.encoders = []; job.projectors = []
    for m in 0..M-1:
        E = BACKBONE(recipe.encoder_specs[m], seed + 2*m)
        # Base recipe requires fresh specs, not the teacher checkpoints.
        ds = E.output_width; dt = teachers[m].encoders[0].output_width
        if recipe.project[m]:
            P = AFFINE(ds, dt, seed + 2*m + 1)
        else:
            REQUIRE ds == dt
            P = IDENTITY
        job.encoders.append(E); job.projectors.append(P)
    job.head = AFFINE(SUM(E.output_width for E in job.encoders), recipe.C, seed + 2*M)
    job.teachers = [DEEP_COPY(t) for t in teachers]
    SET_EVAL_AND_FREEZE(job.teachers)
    job.trainable_encoders = job.encoders; job.frozen_encoders = []
    job.trainable_parameters = PARAMETERS(job.encoders, job.head, nonidentity projectors)
    job.lambdas = COPY(recipe.lambdas); job.geometry = recipe.geometry
    job.epsilon = recipe.epsilon; job.ramp_epochs = recipe.ramp_epochs
    job.recipe = COPY(recipe)
    return job

RUN_STUDY(Tr, V, Q, teacher_specs, recipe, policy, tolerance, seed):
    M = len(teacher_specs); C = recipe.C
    REQUIRE M == len(recipe.encoder_specs) >= 2 and C >= 2
    REQUIRE recipe.prediction_contract.C == C
    REQUIRE each fit specification uses recipe.prediction_contract
    REQUIRE teacher_specs[m].encoder.modality == m for every m
    REQUIRE disjoint object/group IDs in Tr, V, and Q when Q is supplied
    REQUIRE every supplied split uses the same class vocabulary
    REQUIRE policy in {"heuristic", "budgeted_compare"}
    REQUIRE finite(tolerance) and tolerance >= 0
    teachers = []; records = {}
    for m in 0..M-1:
        job = ENCODER_JOB("uni", [teacher_specs[m].encoder], C, seed + 100*m)
        t, rec = FIT(job, Tr, V, teacher_specs[m].fit)
        teachers.append(t); records["teacher", m] = rec
    ume = {kind: "ume", teachers: DEEP_COPY(teachers), weights: [1/M]*M,
           prediction_contract: COPY(recipe.prediction_contract)}
    records["ume"] = EVALUATE(ume, V)
    frozen = ENCODER_JOB("frozen_fusion", [], C, seed + 100*M, teachers)
    frozen, records["frozen_fusion"] = FIT(frozen, Tr, V, recipe.head_fit)
    recommend_umt = records["frozen_fusion"].accuracy > records["ume"].accuracy + tolerance
    if policy == "heuristic" and not recommend_umt:
        chosen = ume; name = "ume"
    else:
        student = MAKE_STUDENT(recipe, teachers, seed + 100*M + 1)
        student, records["umt"] = FIT(student, Tr, V, recipe.student_fit)
        if policy == "heuristic":
            chosen = student; name = "umt"
        else:
            naive_recipe = COPY(recipe)
            naive_recipe.lambdas = [0]*M
            naive = MAKE_STUDENT(naive_recipe, teachers, seed + 100*M + 1)
            naive, records["naive"] = FIT(naive, Tr, V, recipe.student_fit)
            candidates = [("ume", ume), ("frozen_fusion", frozen),
                          ("naive", naive), ("umt", student)]
            # Strict improvement; earlier item wins ties, independent of test labels.
            name, chosen = candidates[0]
            for candidate_name, candidate in candidates[1:]:
                if records[candidate_name].accuracy > records[name].accuracy:
                    name = candidate_name; chosen = candidate
    deploy = EXPORT_PREDICTOR(chosen)
    SAVE(deploy, {name, policy, tolerance, recommend_umt, records, recipe})
    final = NONE if Q is NONE else EVALUATE(deploy, Q)
    # Q=None allows a development-only candidate call; no test labels are then read.
    return deploy, records, final
```

`M` and `C` are fixed within an experiment from the validated modality list and class vocabulary; jobs store their class count, and exported predictors carry the full prediction contract. Every job keeps its own ordered modality list. A `probe` job has one encoder and uses inputs remapped to that one modality. The paper-inspired heuristic chooses UME on a tie and UMT only after a strict margin. It can miss useful UMT candidates or select a worse one; the comparison policy evaluates all four candidates under a preregistered budget. The extra baseline uses the same student seed and architecture. Setting matching weights to zero removes the matching gradient, but this literal route still performs teacher forwards; an optimized baseline may skip those calls and should report its lower cost. The source's empirical chooser is not evidence for using final-test labels to make this choice.

`EXPORT_PREDICTOR` is expanded in the next block. It removes teacher targets and training-only projectors from UMT; the raw student features have always fed its joint head. For UME it preserves the trained teachers' classifiers. No label, teacher target, or probe head is requested from the inference caller.

```text
EXPORT_PREDICTOR(job):
    if job.kind == "ume":
        result = {kind: "ume", teachers: SNAPSHOT(job.teachers), weights: COPY(job.weights)}
    else if job.kind == "uni":
        result = {kind: "uni", modality: job.modality,
                  encoders: SNAPSHOT(job.encoders), head: SNAPSHOT(job.head)}
    else:
        result = {kind: "joint", encoders: SNAPSHOT(job.encoders), head: SNAPSHOT(job.head)}
    result.prediction_contract = COPY(job.prediction_contract)
    return result

PREDICT(model, objects):
    C = model.prediction_contract.C
    REQUIRE C >= 2 and len(model.prediction_contract.class_names) == C
    REQUIRE model.prediction_contract.version == "probability_mean_v1"
    REQUIRE unique object IDs; SET_EVAL_AND_FREEZE(model)
    if model.kind == "ume":
        REQUIRE len(model.weights) == len(model.teachers) >= 2
        REQUIRE all model.weights finite and nonnegative; MAX(model.weights) > 0
        scaled = model.weights / MAX(model.weights)
        total = SUM(scaled); REQUIRE finite(total) and total > 0
        weights = scaled / total
    output = {}
    for object in objects:
        views = EVAL_VIEWS(object, model.prediction_contract)  # Each X map has batch size one.
        REQUIRE len(views) > 0
        accumulated = ZERO_VECTOR(C)
        for X in views:
            with NO_GRADIENT:
                if model.kind == "ume":
                    p = ZERO_VECTOR(C)
                    for m in 0..len(model.teachers)-1:
                        logits = model.teachers[m].head(model.teachers[m].encoders[0](X[m]))
                        REQUIRE shape(logits) == (1,C) and all logits finite
                        p = p + weights[m] * SOFTMAX(logits[0,:])
                else:
                    if model.kind == "uni":
                        Z = model.encoders[0](X[model.modality])
                    else:
                        Z = CONCAT([E(X[m]) for m,E in ENUMERATE(model.encoders)], coordinates)
                    logits = model.head(Z)
                    REQUIRE shape(logits) == (1,C) and all logits finite
                    p = SOFTMAX(logits[0,:])
            accumulated = accumulated + p / len(views)
        REQUIRE accumulated finite and a probability vector within numerical tolerance
        output[object.id] = {probabilities: accumulated,
                             label: FIRST_ARGMAX(accumulated)}
    return output

EVALUATE(model, data):
    REQUIRE data nonempty and unique IDs with valid class targets
    model = EXPORT_PREDICTOR(model)  # A detached snapshot; evaluation cannot freeze the fitted job.
    predictions = PREDICT(model, data.without_labels())
    correct = 0; nll = 0
    for object in data:
        p = predictions[object.id].probabilities
        correct = correct + INT(predictions[object.id].label == object.y)
        nll = nll - LOG(MAX(p[object.y], 1e-12))
    return {accuracy: correct / len(data), nll: nll / len(data), predictions: predictions}

PROBE(selected_encoder, modality, Tr, V, Q, probe_fit, seed):
    local_fit = DEEP_COPY(probe_fit); C = local_fit.prediction_contract.C
    local_fit.prediction_contract.modalities = {0: COPY(probe_fit.prediction_contract.modalities[modality])}
    local_fit.transforms.modalities = {0: COPY(probe_fit.transforms.modalities[modality])}
    frozen = {encoders: [SNAPSHOT(selected_encoder)]}
    probe = ENCODER_JOB("probe", [], C, seed, [frozen])
    # SELECT_MODALITY preserves object IDs/targets and maps this modality to key 0.
    tr = SELECT_MODALITY(Tr, modality); val = SELECT_MODALITY(V, modality)
    probe, selection = FIT(probe, tr, val, local_fit)
    report = EVALUATE(EXPORT_PREDICTOR(probe), SELECT_MODALITY(Q, modality))
    return report, selection
```

This reference averages **probabilities** across modalities and then views, with equal modality weights. Averaging logits and then applying softmax is a different method. For two binary predictions with class-one probabilities 0.9 and 0.2, probability averaging gives 0.55, whereas averaging the corresponding log-odds gives approximately 0.60. Both choose class one here but produce different likelihoods and can differ in multiclass decisions. The exact UME release convention was not recovered; this example distinguishes the choices rather than attributing either to unavailable code. The probability floor in evaluation is a reporting convention for finite log loss, not part of training cross-entropy or prediction.

### Trace the loss through its caller

For a one-row, two-coordinate student feature $(1,3)$ and fixed teacher $(0,1)$, the chosen mean squared error is $2.5$ and its derivative with respect to the student feature is $(1,2)$. Weight 50 makes that contribution $(50,100)$ before the encoder Jacobian and optimizer. A sum over coordinates would double it. `BATCH_LOSS` adds the task gradient, `FIT` applies one optimizer step to student-owned parameters, and the teacher remains fixed. A teacher forward in training mode could change its buffers even with no gradient; that would change the next target and violate this trace.

For the proposed unit-feature route, a zero student row and teacher $(1,0)$ give loss $0.5$ and unweighted gradient $(-10^6,0)$ at epsilon $10^{-6}$. A student row $(0.5\times10^{-6},0)$ and teacher $(0,1)$ give gradient $(500000,-1000000)$ because the denominator remains constant. For student $(3,4)$ and teacher $(0,5)$, differentiating through the ordinary norm gives $(0.096,-0.072)$. `BATCH_LOSS` multiplies each by its scheduled weight and adds the task gradient; `FIT` checks the resulting gradient before updating. With zero matching weight these contributions are zero, including at a zero row, because the revised graph contains no square-root derivative at zero. These are analytical derivatives, not executed training tests.

At the experiment level, suppose development accuracies are UME 0.80 and frozen fusion 0.81, with tolerance 0.02. The heuristic returns UME without training a student. With tolerance zero it trains UMT and returns its selected snapshot even if it scores 0.79; this is why the heuristic is not a guarantee. Under the comparison policy, candidates scored 0.80, 0.81, 0.78, and 0.79 select frozen fusion. `EXPORT_PREDICTOR` then stores that head and its frozen encoders, and final prediction uses only each object's inputs. No test score is used to revise the choice.

### Published settings and reproduction boundary

Appendix A.2 uses task cross-entropy weight one and each distillation MSE weight 50. For VGG-Sound it lists 20 epochs, batch size 24, Adam, learning rate $10^{-3}$, and a ten-epoch step decay by 0.1. For UCF101 it lists 20 epochs, batch size 64, stochastic gradient descent, learning rate $10^{-2}$, and ReduceLROnPlateau patience one. The latter is validation-dependent and is **not** the predetermined `RATE` primitive above; implementing that published variant requires recording the monitored metric, direction, factor, threshold, and update timing, which are not all supplied. The pseudocode therefore does not claim exact Table 11 optimizer reproduction.

The paper uses a 1024-to-class linear head for its two 512-wide features, a two-layer multilayer-perceptron comparison, and an attention comparison. The main portable head computes its input width from actual branch widths. VGG-Sound uses 32 sampled video frames and ten-second audio, with a 16 kHz waveform and spectrogram preprocessing; UCF101 uses one RGB image and a 20-channel flow input. Kinetics uses its specified video/audio recipe and multiple test clips. Data availability changed: Appendix A.11 reports lower reproduced unimodal Kinetics results than the historical reference. Exact media inventory, splits, frame sampling, flow transforms, spectrogram scaling, optimizer defaults, and test-view aggregation are necessary reproduction inputs, not quantities established by the portable averaging policy.

## Use and adapt the method

The base method needs useful supervised teachers for the same task. It is a good candidate when joint accuracy is acceptable but matched frozen-encoder probes fall behind separately trained branches, or when a teacher's representation is needed after joint training. A question-conditioned task can violate this mapping: the same image can have different labels for different questions, so an image-only teacher may have no meaningful target predictor. The paper itself uses visual question answering as such a warning. Poor probe accuracy alone does not justify forcing the image branch to solve an ill-defined standalone task.

### Unequal widths, a third modality, and feature scale

The following recipes are proposals. They call the same driver, so their training and final-output linkage is explicit. A projector maps student features to teacher coordinates solely for the matching loss. The joint head still consumes the original student features. Xavier rather than all-zero projector weights permits a matching gradient into the encoder on the first step; with a zero matrix, the projector could learn while that encoder initially receives no matching gradient. A nonzero randomly initialized projector does not preserve teacher predictions or any previously trained student's function.

Adding a modality here means constructing and training a new model for a new complete-modality task, not surgically expanding an already deployed model. It adds an encoder, teacher, and head columns; there is no claim of immediate preservation of the old predictor. Keeping each matching weight at 50 would increase total matching pressure when adding branches. The proposed $2\lambda/M$ convention holds the sum at its two-modality value, but it does not equalize gradients across different teachers or feature distributions.

```text
ADAPTED_STUDY(Tr, V, Q, teacher_specs, base_recipe, proposal, seed):
    recipe = DEEP_COPY(base_recipe)
    M = len(teacher_specs)
    REQUIRE M == len(recipe.encoder_specs) >= 2
    if proposal == "width_projectors":
        recipe.project = [student.feature_width != teacher.encoder.feature_width
                          for student,teacher in ZIP(recipe.encoder_specs, teacher_specs)]
        # MAKE_STUDENT allocates these projectors before the optimizer is constructed.
    else if proposal == "more_modalities":
        REQUIRE M > 2 and every object in Tr, V, Q contains all M modalities
        recipe.project = [false]*M
        REQUIRE each student width equals its corresponding teacher width
        recipe.lambdas = [2 * base_recipe.reference_lambda / M]*M
    else if proposal == "unit_features_with_ramp":
        recipe.geometry = "unit"; recipe.epsilon = 1e-6
        recipe.ramp_epochs = MAX(1, CEIL(recipe.student_fit.epochs / 10))
        REQUIRE base_recipe.lambda_grid is nonempty, finite, nonnegative, and fixed in advance
        best_accuracy = -INFINITY; best_deploy = NONE; search = []
        for lam in base_recipe.lambda_grid:  # Fixed order resolves equal-score ties.
            candidate_recipe = COPY(recipe); candidate_recipe.lambdas = [lam]*M
            deploy, records, unused = RUN_STUDY(Tr, V, NONE, teacher_specs, candidate_recipe,
                                              "budgeted_compare", 0, seed)
            accuracy = EVALUATE(deploy, V).accuracy
            search.append({lam, records, accuracy})
            if accuracy > best_accuracy:
                best_accuracy = accuracy; best_deploy = SNAPSHOT(deploy)
        SAVE(best_deploy, {proposal, search, recipe})
        return best_deploy, search, EVALUATE(best_deploy, Q)
    else:
        FAIL("Unknown proposal")
    return RUN_STUDY(Tr, V, Q, teacher_specs, recipe,
                     policy="budgeted_compare", tolerance=0, seed=seed)
```

For unit features, both sides are divided by their row norm with a floor before the same coordinate-mean loss. The teacher stays detached; differentiation through the student norm changes the gradient direction and discards scale information. The squared norm is floored before the square root, with a positive floor representable in the computation type. Below or exactly at the floor, the denominator is constant, so both the value and backward path are finite at zero. Flooring only after a square root can leave an undefined zero-input derivative in the graph. This does not prevent overflow of enormous squared values; nonfinite squared norms or losses fail the fit. The ramp starts at $1/R$ in epoch zero and reaches one in epoch $R-1$, not after an unspecified warmup. This is a distinct objective and schedule; the finite grid in `ADAPTED_STUDY` selects on development accuracy and evaluates the chosen predictor once on the final set. Its literal implementation repeats teacher and baseline fits for each grid value, so charge that work; deterministic, identically seeded teacher checkpoints can be reused only if their training inputs and recipes are identical. This is not a claim that 50 is invariant.

For instance, student $(3,4)$ and teacher $(6,8)$ have positive raw matching loss but zero unit-feature loss. If magnitude encodes useful confidence or intensity, the normalized proposal can remove a useful training signal. Compare raw matching, normalized matching at fixed weight, and normalized matching after a fixed-size retuning budget. Report both the task score and branch probes; a lower normalized loss alone is not success. Projector variants similarly need a no-distillation model with the same inference architecture and a raw-feature baseline where widths permit it. More-modality experiments need the old-modality task on the same retained examples to distinguish information gain from sample-selection change.

Use separate parameter groups only when a declared recipe needs them, such as a pretrained encoder with a new head/projector. The optimizer specification must bind each parameter to exactly one group before `FIT`; rates and decay for each group follow that group's schedule. Start by preserving the backbone's established fine-tuning rate and searching the new head/projector rate on development data. Copying teacher weights into the student is an additional initialization intervention, not the published random-student method: compare copied initialization without matching, copied initialization with matching, and random initialization with matching under the same total budget. Appendix A.6 already shows that changing encoder rates after copying weights changes forgetting and joint performance; it does not identify a universal best ratio.

### Intermediate fusion is a different graph

Appendix A.9 reports RGB-depth segmentation on NYU-DepthV2 with ESANet. It matches multiple depth feature maps directly. RGB maps already contain depth information, so a two-layer convolutional predictor maps each selected fused RGB representation toward the corresponding unimodal RGB-teacher map before matching. Table 19 reports 38.59 to 40.45 from scratch and 48.48 to 49.39 with ImageNet initialization; the 2021 predecessor explicitly identifies the segmentation metric as mean intersection over union.

This transfer is direction-only here. The exact selected layer identities, predictor kernels/widths/activations, spatial alignment, per-level reduction and weights, teacher decoder training, and segmentation masking recipe are not recoverable from the inspected 2023 description alone. Without those dependencies, simply applying the pooled-feature code above would change the method. A concrete implementation would first specify those maps and masks, then add the predictors to the optimizer and sum only aligned valid-pixel discrepancies. The missing choices affect which encoder paths receive gradients and how strongly; the figure is not a license to match arbitrary intermediate tensors.

## Specific limits and candidate improvements

**Teacher quality and target geometry.** UMT inherits teacher mistakes and feature coordinates, including nuisance information. Two representations can support equivalent class predictions while differing by a rotation or scale, so feature distance is not a direct measure of task-information preservation. The projector and normalization proposals relax different restrictions but add capacity or discard magnitude. A teacher trained on leaked groups or different label semantics creates a more serious invalid target, not a hyperparameter problem.

**Selection can confuse improved readout with interaction.** The empirical chooser is inexpensive relative to training many joint students, but it compares different readouts. Keep it as a candidate-prioritization rule. If the scientific claim is interaction benefit, inspect a fixed trained predictor with an additive projection instead of interpreting the chooser's accuracy gap as a feature count.

The diagnostic below is an original streaming reconstruction of empirical multimodally-additive projection. The inspected author function `emap(idx2logits)` at revision `b14bed3dbb4b2bba417fa4974f113506e596483c` takes a complete square of class logits, computes row and column means, and subtracts the grand mean. This related diagnostic code is **not** a UMT release. Its row indices must correspond to the same original objects on both axes. [Pinned `emap.py`](https://github.com/jmhessel/EMAP_EMNLP2020/blob/b14bed3dbb4b2bba417fa4974f113506e596483c/emap.py)

```text
ADDITIVE_DIAGNOSTIC(joint_predictor, heldout_pairs):
    # An already trained model with two separate encoders and a deterministic head.
    # The head may be nonlinear; it must accept every recombined feature pair.
    N = len(heldout_pairs); C = joint_predictor.prediction_contract.C
    REQUIRE exactly two modalities and N >= 2 and C >= 2
    REQUIRE unique object IDs; SET_EVAL_AND_FREEZE(joint_predictor)
    row = ZEROS(N,C); column = ZEROS(N,C); grand = ZERO_VECTOR(C)
    original = ZEROS(N,C)
    # One fixed view per object; all encoders and the head are frozen.
    X = [EVAL_VIEWS(object, joint_predictor.prediction_contract)[0] for object in heldout_pairs]
    with NO_GRADIENT:
        for i in 0..N-1:
            for j in 0..N-1:
                z1 = joint_predictor.encoders[0](X[i][0])
                z2 = joint_predictor.encoders[1](X[j][1])
                s = joint_predictor.head(CONCAT([z1,z2], coordinates))[0,:]
                REQUIRE shape(s) == (C,) and all s finite
                row[i] = row[i] + s / N
                column[j] = column[j] + s / N
                grand = grand + s / (N*N)
                if i == j: original[i] = s
    projected = row + column - grand
    REQUIRE projected finite
    before = 0; after = 0; outputs = {}
    for i,object in ENUMERATE(heldout_pairs):
        before += INT(FIRST_ARGMAX(original[i]) == object.y)
        after += INT(FIRST_ARGMAX(projected[i]) == object.y)
        outputs[object.id] = {original: original[i], additive: projected[i]}
    return {original_accuracy: before/N, additive_accuracy: after/N, outputs: outputs}
```

This caller accepts an already trained model with two separate encoders and a deterministic head that can process every recombined pair. That head may be nonlinear and externally supplied; no nonlinear-head training procedure is claimed here. All joint heads produced by `RUN_STUDY` are affine, so for them the diagnostic is a consistency check, not a test capable of finding a non-additive interaction. The caller consumes projected logits for the same diagonal objects; it does not fit or replace the deployed model. A fixed additive joint head should reproduce its original logits up to rounding, so a large residual there diagnoses implementation or stochastic-mode errors. For an externally supplied non-additive predictor, a two-object scalar score matrix $\left[\begin{smallmatrix}2&0\\0&2\end{smallmatrix}\right]$, both diagonal projected scores become one: row mean plus column mean minus grand mean. This matrix cannot arise from the base affine concatenation head. The analytical example checks subtraction and indexing for the broader accepted diagnostic input, not predictive quality. The routine uses $N^2$ pair evaluations and $O(NC)$ storage; cached deterministic branch features can reduce encoder forwards to $2N$, though the fusion head still sees all pairs. Recombined inputs and the chosen output space bound the interpretation. A separately held-out, predeclared diagnostic subset prevents selecting the most favorable projection result after looking at all test outcomes.

**Training expense and memory.** Let $F_m$ and $B_m$ be one branch's forward and backward costs. UMT's student stage adds approximately $\sum_m F_m$ teacher work per batch to the student forward/backward work, plus feature-loss operations and any projectors. Frozen teachers need parameters and buffers but not optimizer moments or a backward activation graph. Their target features still occupy batch-sized memory. Before this stage, training all unimodal teachers costs their complete optimization runs. The comparison driver additionally trains a frozen head and a naive student, evaluates checkpoints each epoch, and stores candidate snapshots; teacher training can be shared across those candidates, but must still be counted in the overall budget. UME avoids joint-student training, not its own teacher training.

At inference UMT uses only the student encoders and head. UME uses the separately trained encoders and their classifiers, not both teachers and student. Multiple views multiply inference forwards. Online feature matching costs more than a fixed cache, but a cache keyed only by object ID is invalid when training augmentations change the teacher input. Caching would require a fixed view policy or keys that include the actual preprocessing/augmentation realization and teacher checkpoint. That changes storage and often the training distribution; it is not implemented here as a free optimization.

**Operational boundaries.** Missing modalities, multi-label targets, independently sampled teacher views, mixed-precision overflow handling, accumulated gradients, distributed loss reductions, and exact training resume are outside this executable pseudocode contract. Missing-input inference is not obtained by inserting zeros without training for that distribution. Multi-label adaptation would require a shared label vocabulary, binary cross-entropy reduction, sigmoid outputs, and development-selected thresholds instead of this softmax/argmax route; it is not claimed by these blocks. If distributed or accumulated training is added, each branch's feature denominator must be the number of actually included scalar elements, and teacher modes must remain fixed on every worker. Retaining a full continuation checkpoint would additionally require optimizer/scheduler state, random streams, data order, and the recipe; the saved selected predictor here supports evaluation and deployment only.

## Remaining gaps and sources

The complete supplied paper supports the core teacher–student graph, random student initialization, task/feature losses, experiments, and stated transfers. Exact author implementation behavior remains partial: no verified UMT code artifact was accessible, so no UMT function or commit is fabricated. The supplementary-code gap prevents confirmation of feature reduction, teacher evaluation behavior, averaging logits versus probabilities, exact checkpoint selection, and augmentation coupling. Those are explicit tutorial choices where needed for the complete bounded route.

Primary sources inspected beyond abstracts include the supplied ICML paper and appendices; the 2021 precursor's method and segmentation sections; FitNets' hint loss/regressor/training stages; Hessel and Lee's additive model definition, projection algorithm, and diagnostic limits; its pinned official projection implementation; and MMLoRA's fine-tuning and joint-adaptation method. Earlier accepted reports are reused only for their recorded Gradient Blending and OGM-GE mechanisms.

No model was trained, no paper implementation or related projection code was executed, and no numerical result above is newly measured. Worked traces are analytical checks. Rendering validates notation and source reading, not effectiveness. The concrete next experiment is a matched comparison of UME, a frozen-feature joint head, naive joint training, and UMT, with teacher cost included and branch probes interpreted alongside the intended task metric.

## Review status

Their scope is document correctness, source fidelity, and implementability; they do not certify an executed implementation or measured benefit.
