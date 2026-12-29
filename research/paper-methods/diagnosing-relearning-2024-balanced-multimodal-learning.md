# Diagnosing and Re-learning for Balanced Multimodal Learning

## Conclusion and scope

Diagnosing and Re-learning (DR) periodically moves each modality encoder toward its own saved initialization, then continues ordinary joint training. Its controller compares the purity of independently clustered training and validation features. This offers a way to intervene without adding unimodal prediction heads or decomposing fusion logits. It is useful when separate modality representations remain accessible and repeated feature extraction is affordable. The purity difference is a heuristic for choosing the intervention strength; it does not identify a modality's intrinsic information content or prove that it is overtrained.

The strongest practical lesson is to distinguish **a representation diagnostic, a parameter intervention, and the subsequent learning response**. A large diagnostic gap can justify testing a reset, but only recovery and held-out performance establish whether that reset helped. The public release also differs from its baseline in training examples and image augmentation and selects checkpoints on the test set. Those differences must be removed before attributing a reproduced improvement to the controller alone.

This report studies Yake Wei, Siwei Li, Ruoxuan Feng, and Di Hu's **ECCV 2024** paper. The supplied 16-page PDF has a filename containing 2025; Springer gives a 2025 chapter citation/copyright while its publication page says 31 October 2024 and the proceedings are ECCV 2024. These dates are retained rather than treating the filename as the method's venue year. The supplied PDF, arXiv v1, and accessible official implementation were inspected; supplementary material mentioned in the paper was not recovered. This is a document reconstruction, not a reproduction experiment. [ECVA record](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/8072_ECCV_2024_paper.php), [Springer chapter](https://link.springer.com/chapter/10.1007/978-3-031-73039-9_5), [arXiv v1](https://arxiv.org/abs/2407.09705v1).

## Method coverage and development

| Component | Operation and contribution | Coverage |
|---|---|---|
| Joint model | Separate encoders, fusion, and one supervised classification loss | Inherited; the portable route below uses concatenation and an affine head |
| Diagnosis | Extract each encoder's features on two labeled sets; cluster each separately into the number of classes; compare purities | Core contribution; extraction, clustering, counts, and failure cases expanded below |
| Controller | Convert the absolute purity difference into a reset coefficient using a hyperbolic tangent | Core combination; no gradient passes through this diagnostic |
| Re-learning | Interpolate encoder parameters toward initialization, keep training | Core intervention; parameter ownership, optimizer state, buffers, and the next update are explicit |
| Published extensions | Audio/video, RGB/flow, three-modality sentiment, and a Transformer fusion model | Results reported; the public executable example covers CREMA-D, not all these settings |
| Additional unimodal losses | Paper's “Ours†” adds unimodal modules/objectives | Separate combined intervention; not the unused auxiliary heads allocated by the release |

The closest operational predecessor is shrink-and-perturb. Ash and Adams multiply trained parameters by a shrinkage coefficient and add a small random initialization draw when warm-starting on enlarged datasets. DR instead uses a modality-specific, validation-derived coefficient, ties shrinkage and interpolation coefficients to sum to one, and the release repeatedly reuses one original anchor. The mechanisms overlap algebraically for one intervention with a chosen anchor, but their data regimes, controllers, and repeated-reset stochastic processes differ. [Ash and Adams, §4–4.2](https://proceedings.neurips.cc/paper_files/paper/2020/file/288cd2567953f06e460a33951f55daaf-Paper.pdf).

Zaidi and colleagues already studied periodic reinitialization on stationary datasets. Their §2 and Algorithm 1 draw a fresh initialization between stages. Their controlled study found little extra benefit under well-tuned augmentation, decay, and schedules without label noise, but gains under label noise. Their Appendix C separates tuning protocols and matches gradient-step budgets. This motivates a regularization-and-budget explanation to test for DR; it does not refute DR's multimodal results or transfer label-noise findings to corrupted input modalities. [When Does Re-initialization Work?, §§2–5, Appendices C–D](https://proceedings.mlr.press/v187/zaidi23a/zaidi23a.pdf).

Compared with [Gradient Blending](gradient-blending-2020-multimodal-training.md), DR changes parameters intermittently rather than weighting unimodal and joint losses from estimated overfitting/generalization. Compared with [On-the-fly Gradient Modulation](ogm-ge-2022-multimodal-gradient-modulation.md), it uses representation clusters from two datasets rather than the current batch's branch prediction scores and does not rescale encoder gradients after backward. Compared with [Uni-Modal Teacher distillation](umt-2023-unimodal-feature-learning.md), it needs neither separately trained teachers nor a feature matching loss. These are reused, already reviewed comparisons within their recorded scopes; none establishes priority merely from chronology.

A later alternative, Information Acquisition Regulation, adds a parameter-distance penalty to a previous-epoch snapshot during a selected early training window. That is a gradient-based restraint, not DR's discrete move toward original initialization. Its derivation uses an approximate cross-batch gradient orthogonality argument; it is not evidence that DR's purity measures intrinsic information. Its main comparison tables do not provide a direct DR ablation. It suggests testing *when* to intervene, not automatically replacing DR's controller. [Huang et al., CVPR 2025, §3.3, Algorithms and Tables 2–3](https://openaccess.thecvf.com/content/CVPR2025/papers/Huang_Adaptive_Unimodal_Regulation_for_Balanced_Multimodal_Information_Acquisition_CVPR_2025_paper.pdf).

## What the diagrams and results establish

The source figures were actually viewed alongside the equations and captions. Figure 2, p.5, sends separate representations into fusion and a shared classifier. Its upper right panel clusters training and validation features separately; their two purities enter the controller. Its lower panel joins current and initialized encoder parameters with weights $1-\alpha$ and $\alpha$. The diagnostic is outside the supervised backward path. The drawing does not specify optimizer moments or normalization buffers; the code resolves those choices.

Algorithm 1, p.7, trains before diagnosing and resetting. Its literal zero-based condition includes epoch zero and has no reset cap. The release excludes epoch zero and limits the number of resets. Figure 4, p.13, shows a large audio purity gap, a smaller vision gap, and accuracy drops followed by recovery near resets. The audio purity curve also drops and recovers; the visual purity curve improves. This supports a perturbation-and-recovery account on CREMA-D, not a guarantee that every modality improves monotonically.

Figure 1, p.2, plots vision accuracy horizontally, audio accuracy vertically, and joint performance by bubble size. Its unimodal assessment fits a new classifier using the trained encoder; the accessible text does not settle every freezing/tuning detail. Figure 3, p.12, contains four two-dimensional t-distributed stochastic neighbor embedding plots; the text explicitly concedes slightly worse audio separability than joint training. Neither those projections nor bubble size measures intrinsic capacity. Figure 5, p.14, varies $\lambda$ and reset interval $H$ on two datasets, without visible uncertainty intervals. It supports the displayed range only, not tuning-free operation.

The following percentages are the paper's reported values, not measurements made for this report. Table 1 uses accuracy and macro F1; Table 3 also reports weighted F1. Here accuracy is shown to keep comparisons aligned. [Supplied paper, §§4.1–4.9, Tables 1–4](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08072.pdf).

| Setting | Joint training | DR | Difference in percentage points | Interpretation boundary |
|---|---:|---:|---:|---|
| CREMA-D audio/video, ResNet-18 | 67.47 | 75.13 | +7.66 | Main Table 1; release comparison has split/augmentation and selection confounds |
| Kinetics Sounds audio/video | 65.04 | 69.10 | +4.06 | Same table; no complete released dataset route inspected |
| UCF-101 RGB/optical flow | 80.41 | 82.11 | +1.70 | ImageNet-pretrained encoders; not scratch initialization |
| CMU-MOSI, three modalities | 76.96 | 77.99 | +1.03 | Transformer-based setup; classification, not sentiment regression |
| CREMA-D with Multimodal Bottleneck Transformer | 68.55 | 71.64 | +3.09 | Published transfer beyond concatenation; reset ownership still needs implementation mapping |
| CREMA-D with noisy audio | 65.86 | 69.49 | +3.63 | Added white Gaussian audio noise; exact noise strength/protocol not recovered |

Table 2's additional-unimodal-loss variant reaches 79.30% on CREMA-D, versus 75.13% for DR in Table 1. That is evidence for a combined recipe, not a clean estimate of resetting alone. The main paper does not give enough seed variation here to infer reliable differences from small margins between methods. A strong comparison needs identical splits, modalities, augmentation, optimizer, scheduler, checkpoint rule, tuning budget, and total computation. Fixed-coefficient resets, shuffled modality coefficients, and no-reset runs with the same diagnostic passes distinguish the controller from generic perturbation, regularization, and changed random-number consumption.

## Reconcile the paper and official release

The inspected author repository is pinned to commit **025085ea82ed784c6ab6e5fb1b08bfe498dd0fc7**, dated 30 July 2024. The relevant functions are `purity_score`, `reinit_score`, `reinit`, `get_feature`, `train_epoch`, `valid`, and `main` in [ours.py](https://github.com/GeWu-Lab/Diagnosing_Relearning_ECCV2024/blob/025085ea82ed784c6ab6e5fb1b08bfe498dd0fc7/code/ours.py); the baseline is [baseline.py](https://github.com/GeWu-Lab/Diagnosing_Relearning_ECCV2024/blob/025085ea82ed784c6ab6e5fb1b08bfe498dd0fc7/code/baseline.py).

| Decision | Paper / actual release | Portable reconstruction below |
|---|---|---|
| Clustering geometry | Paper: Euclidean k-means, initial centers are sampled feature rows. Release: fit a separate `MinMaxScaler(-1,1)` and a separate `KMeans` on every modality/split table | Separate scaling retained; random-row initial centers, restart count, empty-cluster policy, and ties specified explicitly |
| Randomness | Release specifies `random_state=0` but leaves clustering defaults and library versions unpinned | Ten deterministic, independent restarts per table; select by inertia, never by label purity |
| Reset coefficient | $g_k=|P_{D,k}-P_{V,k}|$, $\alpha_k=\tanh(\lambda g_k)$ | Same default; signed margin and cap are explicitly optional proposals |
| Reset tensors | Paper calls them encoder parameters. Release builds unused convolution-only name lists, then changes **all** encoder `named_parameters` | Explicit, disjoint ownership sets; includes encoder normalization affine parameters, excludes buffers and fusion/head parameters |
| Anchor | One initial `state_dict` saved to global `init_para.pkl`, reused on every event | Immutable per-run parameter anchor stored in the resumable state |
| State | Release keeps Batch Normalization buffers, optimizer moments, and classifier parameters | Same default; alternative velocity policies are separately identified |
| Timing | Algorithm 1 includes epoch 0. Script: 90 epochs, interval 20, three resets after zero-based epochs 20, 40, 60 | Release clock retained, plus no reset after the final epoch; every event is followed by learning |
| Optimization | Paper §4.2 gives initial rate 0.001; release default is 0.002, SGD momentum 0.9 and decay 0.0001. Parsed decay arguments are unused | A complete per-group, per-update rate table is fixed in advance; constant rates reproduce the release's schedule choice |
| Data processing | DR uses `my_train`; baseline uses `train`. Only `train` activates random crop, flip, and random frame choice | Match training IDs and augmentation across comparisons; use separate fixed diagnostic views |
| Model selection | Both release scripts repeatedly evaluate and select the best **test** accuracy | Use selection validation; reserve a final test set for one evaluation after choosing the recipe |
| Recovery / inference | Saved best state lacks anchor, reset count, and random states; no complete inference-only route in `ours.py` | Full epoch-boundary resume and label-free prediction are explicit |

The [dataset implementation](https://github.com/GeWu-Lab/Diagnosing_Relearning_ECCV2024/blob/025085ea82ed784c6ab6e5fb1b08bfe498dd0fc7/code/dataset/av_dataset.py) makes `my_train` take the deterministic resize and middle-frame path. Thus the method's extra feature pass does not invoke the baseline's random visual augmentation. It still traverses a shuffled training loader and can consume shuffle/worker random state. This matters even if no parameters change during extraction. Its feature diagnostic runs in evaluation mode without gradients, and no t-SNE is performed despite a misleading printed message.

The [model](https://github.com/GeWu-Lab/Diagnosing_Relearning_ECCV2024/blob/025085ea82ed784c6ab6e5fb1b08bfe498dd0fc7/code/models/models.py) pools two ResNet-18 encoders to 512 values each and uses a 1024-to-class affine classifier. Allocated `head_audio` and `head_video` layers are unused in its forward and loss. Visual features are averaged across frames and spatial positions; audio features across spatial/time-frequency positions. The [backbone initializer](https://github.com/GeWu-Lab/Diagnosing_Relearning_ECCV2024/blob/025085ea82ed784c6ab6e5fb1b08bfe498dd0fc7/code/models/backbone.py) initializes convolution weights with He normal initialization using fan-out, and normalization scales with a normal distribution of mean 1 and standard deviation 0.02. The released CREMA-D route does not load a pretrained encoder.

`valid` computes an unused cross-entropy on softmax probabilities, rather than logits. That does not turn the controller into a loss-gap method: returned accuracy, not that loss, selects the checkpoint. The reconstruction uses logits for cross-entropy and explicit class-axis softmax. The public example's CUDA assumptions, data paths, and parser options do not constitute implementations for every named dataset.

Current scikit-learn documentation records that the default `n_init` changed to `auto` in version 1.4; its behavior also depends on the initialization strategy. Pinning only the random seed does not pin this release's clustering procedure. The report's explicit implementation is therefore reproducible pseudocode, not a claim of byte-for-byte numerical equivalence to an unspecified environment. [KMeans documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html), [MinMaxScaler documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html).

## Implement the diagnostic and intervention

Let $K$ be the number of modalities, $C\geq2$ the class count, and $F_{S,k}\in\mathbb{R}^{N_S\times d_k}$ the feature table for modality $k$ on split $S$. Every row carries its original object identifier and class label. After assigning each row to cluster $a_i\in\{0,\ldots,C-1\}$, purity is

$$
P_{S,k}=\frac{1}{N_S}\sum_{j=0}^{C-1}\max_{c=0}^{C-1}\sum_{i=1}^{N_S}\mathbf{1}[a_i=j\land y_i=c],\qquad
g_k=|P_{D,k}-P_{V,k}|,\qquad
\theta_k^+=(1-\alpha_k)\theta_k^-+\alpha_k\theta_k^0,\quad \alpha_k=\tanh(\lambda g_k).
$$

Clusters may share the same majority class. Purity is not an optimal one-to-one cluster/class assignment, and validation labels are used to score validation clusters. It is not the accuracy of a clustering classifier trained only on training features. The controller is monotone in the gap, not linearly proportional except approximately near zero. Equal low purities and equal high purities both produce zero reset; a validation purity above training purity still produces a reset.

### Input and primitive definitions

The following definitions are part of the algorithm contract. Arrays use zero-based indexing. `ARGMIN_FIRST` and `ARGMAX_FIRST` break ties by the smallest index. `COPY` is a deep, detached copy. `REQUIRE` raises failure before dependent operations. Every arithmetic result consumed by a later operation must be finite; `CHECK_FINITE` raises on failure. Operations use a suitable working precision; float64 is used for clustering and counts are integer. `MEAN` always divides by the actual number of rows, never by the nominal batch size. Stable `LOGSUMEXP`, class-axis `SOFTMAX`, automatic differentiation, matrix multiplication, deterministic pseudorandom permutation, and network layers are standard primitives. `CLEAR_GRADIENTS` takes live tensors. `BACKWARD(loss,tensors)` returns a gradient list in the supplied live-tensor order; no global key lookup is implicit.

`ENCODE(model,k,X)` returns a batch of $d_k$-dimensional vectors using the host encoder and its declared pooling. The bounded host has independent encoders, concatenation, and a head with weight shape $[C,\sum_k d_k]$ and bias shape $[C]$. Audio/video clip frames are internal to one object's tensor; they are not extra labeled examples. Each split is a list of unique object IDs with paired modality inputs. A labeled object's integer class is `object.y` in $[0,C)$; all modalities must be present. Each object also has an immutable `content_digest` identifying all of its modality payloads. A fixed view is a complete, aligned set of modality inputs for one object. `BATCH_ONE` adds a batch axis. Fixed evaluation views and training augmentations are recorded input contracts, not inferred from tensor dimensions.

Training set `D`, diagnostic validation `Vd`, selection validation `Vs`, and final test `Xtest` have disjoint object IDs. `Ddiag` is either all of `D` with fixed views or a stored subset; it is not an independent generalization set. Each diagnostic table must contain every class and at least $C$ objects; otherwise the event is marked invalid and skipped. This is a portable guard, not a paper requirement. A task without such diagnostic data needs a different estimator. Splitting `Vd` and `Vs` costs data; if reused in a practical experiment, both are adaptive validation and the final test must remain separate.

The initialization primitive `BUILD` constructs the declared encoder architecture in a stable parameter order. For the bounded ResNet host, convolution weights use independent normal draws with variance $2/\mathrm{fan\_out}$; convolution biases, where present, are zero; Batch Normalization affine scales use normal draws with mean 1 and standard deviation 0.02, offsets are zero, running means zero, running variances one, and counters zero. A newly constructed affine head draws weight and bias independently uniformly within $[-1/\sqrt{\sum_k d_k},1/\sqrt{\sum_k d_k}]$. Pretrained conversion instead loads exact matching encoder weights and buffers before taking the anchor; no positional or width conversion is implicit. Unused auxiliary heads are omitted, so identical seed numbers need not reproduce the release's random stream.

The pseudocode uses momentum stochastic gradient descent with no dampening or Nesterov term. A serializable architecture manifest gives every parameter and module a stable logical key. It records each parameter's containing module key and the parameter-key set owned by each integer modality index. Configuration stores these keys, never live tensor or module objects. `P` is the ordered set of trainable parameter keys; `owner[p]` is an integer in $[0,K)$ or `FUSION`. `S.param[p]` resolves that key to the current tensor used by `S.model.forward`; a deep copy or checkpoint load reconstructs the same manifest and rebinds this map to the copied model. Shared tensors must resolve to one parameter key, and overlapping encoder ownership is rejected. Buffers are separate state. `rates[group,step]`, nonnegative decay `wd[group]`, and momentum $0\leq\mu<1$ are fixed before training; rates are finite and positive for every planned update. This complete table can represent constant rates, warmup, or decay; a reset does not implicitly restart it. `KEEP`, `SCALE`, and `ZERO` below concern optimizer velocity only. Training and diagnosis have separate random generators; fixed diagnostic permutations are derived from a stored seed, split, modality, and restart number.

Failure semantics are shared by all blocks: an invalid diagnostic returns `INVALID` and changes no model state. A failed training update, evaluation, reset candidate, or checkpoint validation raises failure; the enclosing driver discards the uncommitted working epoch and returns the last durable checkpoint with a failure reason. A failure before a valid initial checkpoint exists returns `last_durable=NONE`. Atomic checkpoint replacement is a storage primitive: an incomplete write cannot replace the previous complete state. The outer caller catches each recipe's setup failures, records that recipe as ineligible, and continues. Global input-contract failures stop the study before any candidate; if every candidate fails, the caller returns failure records without export or test evaluation. No partial epoch or failed model is exported.

```text
EXTRACT_TABLES(model, objects, fixed_views, K):
    REQUIRE objects nonempty and IDs unique
    save_mode = model.mode; model.mode = EVAL
    tables[k] = empty ordered map for k in 0..K-1
    with NO_GRAD:
        for object in objects sorted by ID:
            REQUIRE object.y in 0..C-1 and fixed_views[object.ID] nonempty
            sums[k] = zeros(d[k]) for all k; count = 0
            for view in fixed_views[object.ID]:
                REQUIRE view contains every modality, paired for this object
                for k in 0..K-1:
                    f = ENCODE(model, k, BATCH_ONE(view.X[k]))[0]
                    REQUIRE shape(f) == [d[k]]; CHECK_FINITE(f)
                    sums[k] += f
                count += 1
            for k in 0..K-1:
                tables[k][object.ID] = (sums[k] / count, object.y)
                CHECK_FINITE(tables[k][object.ID].feature)
    model.mode = save_mode
    return tables                 # Features, labels, and IDs stay together.

SCALE_TABLE(F, eps):
    REQUIRE F is finite [N,d], N >= C, d > 0, eps > 0 and finite
    for coordinate h in 0..d-1:
        lo = MIN(F[:,h]); hi = MAX(F[:,h]); span = hi-lo
        CHECK_FINITE(span)
        if span <= eps: Z[:,h] = 0
        else: Z[:,h] = 2 * ((F[:,h]-lo) / span) - 1
    CHECK_FINITE(Z)
    return Z                     # Fit anew on this table only.

KMEANS_EXPLICIT(Z, C, seed, R=10, I=300):
    REQUIRE finite Z, N >= C >= 2, R >= 1, I >= 1
    best = NONE
    for r in 0..R-1:
        indices = PERMUTATION(0..N-1, RNG(seed,r))[0:C]
        centers = COPY(Z[indices]); previous = NONE
        for iteration in 0..I-1:
            distance[i,j] = SUM_h((Z[i,h]-centers[j,h])^2)
            CHECK_FINITE(distance)
            a[i] = ARGMIN_FIRST(distance[i,:]) for each i
            if previous != NONE and a == previous: break
            next_centers = COPY(centers)
            for j in 0..C-1:
                rows = indices i with a[i] == j
                if rows nonempty: next_centers[j] = MEAN_rows(Z[rows])
                # An empty cluster retains its prior center.
            CHECK_FINITE(next_centers)
            centers = next_centers; previous = COPY(a)
        distance[i,j] = SUM_h((Z[i,h]-centers[j,h])^2)
        CHECK_FINITE(distance)
        a[i] = ARGMIN_FIRST(distance[i,:]) for each i
        inertia = SUM_i distance[i,a[i]]; CHECK_FINITE(inertia)
        if best == NONE or inertia < best.inertia:
            best = COPY({a, centers, inertia, restart:r})
    return best                  # Equal inertia keeps the earlier restart.

PURITY(assignments, labels, C):
    REQUIRE equal nonzero length N; labels and assignments in 0..C-1
    counts = zeros_integer(C,C)
    for i in 0..N-1: counts[assignments[i],labels[i]] += 1
    correct = SUM_j MAX_c counts[j,c]
    return correct / N           # Empty clusters contribute zero.

DIAGNOSE(model, Ddiag, Vdiag, cfg):
    try:
        TD = EXTRACT_TABLES(model,Ddiag,cfg.fixed_views,K)
        TV = EXTRACT_TABLES(model,Vdiag,cfg.fixed_views,K)
        for k in 0..K-1:
            for (tag,T) in [(TRAIN,TD[k]), (VALID,TV[k])]:
                F,y,ids = rows of T in ascending ID order
                REQUIRE length(ids) >= C and SET(y) == SET(0..C-1)
                Z = SCALE_TABLE(F,cfg.scale_eps)
                fit = KMEANS_EXPLICIT(Z,C,SEED(cfg.diag_seed,tag,k),cfg.R,cfg.I)
                purity[tag,k] = PURITY(fit.a,y,C)
                record[tag,k] = {ids, purity[tag,k], fit.inertia, fit.restart,
                                 nonempty_clusters:COUNT_UNIQUE(fit.a)}
            gap = ABS(purity[TRAIN,k]-purity[VALID,k])
            if cfg.controller == SIGNED_MARGIN:
                gap = MAX(0,purity[TRAIN,k]-purity[VALID,k]-cfg.margin)
            alpha[k] = MIN(cfg.alpha_cap, TANH(cfg.lambda * gap))
        REQUIRE alpha finite and every alpha in [0,1]
        return VALID({alpha,record})
    on diagnostic failure:
        restore model's entering mode
        return INVALID(reason)   # No gradients, buffers, parameters, or RNG changed.
```

`scale_eps` is a positive coordinate tolerance, proposed start $10^{-12}$ in float64; a coordinate below it is treated as constant. This changes geometry if its small variation was meaningful. An exactly constant column's chosen zero value does not affect within-table distances. Duplicate feature vectors can leave empty clusters even with $N\geq C$; the algorithm terminates and reports the actual occupied count. Neither increasing the number of clusters nor optimizing seeds for purity is allowed: either can inflate the diagnostic without improving the representation. The default `controller=ABS_GAP` and `alpha_cap=1` use the paper's coefficient formula. Equation 5 specifies $\lambda>1$; accepting $0<\lambda\leq1$ is a deliberate portable relaxation, and all published starts listed here satisfy the paper's domain. Finite-precision saturation to one is accepted and recorded.

For a distinguishing analytical trace, assignments $(0,0,1,1)$ and labels $(0,0,0,1)$ give purity $3/4$: cluster zero contributes two, cluster one contributes one. A one-to-one class assignment would give a different interpretation. If training purity is $0.75$ and validation purity $1$, then $\lambda=3$ gives $\alpha=\tanh(0.75)\approx0.6351$, despite validation being better. `DIAGNOSE` passes that coefficient to the reset below; it does not retrain a probe classifier or use validation labels in supervised backward.

### Forward loss, reset, and the next optimizer step

```text
FORWARD(model, paired_batch):
    for k in 0..K-1:
        f[k] = ENCODE(model,k,paired_batch.X[k])  # [B,d[k]]
    h = CONCAT_FEATURE_AXIS(f[0],...,f[K-1])
    logits = h @ TRANSPOSE(model.W) + model.b     # [B,C]
    CHECK_FINITE(logits)
    return logits

TRAIN_EPOCH(S, D, cfg):
    S.model.mode = TRAIN
    ids = PERMUTATION(D.IDs, S.train_rng)
    for batch_ids in consecutive chunks of ids of size cfg.batch_size:
        batch = ALIGNED_AUGMENTED_BATCH(D,batch_ids,S.train_rng,cfg.train_views)
        REQUIRE nonempty batch, valid labels, all modalities and finite inputs
        live_parameters = [S.param[p] for p in S.P]
        CLEAR_GRADIENTS(live_parameters)
        logits = FORWARD(S.model,batch)
        loss = MEAN_i(LOGSUMEXP_c(logits[i,c])-logits[i,batch.y[i]])
        CHECK_FINITE(loss)
        ordered_gradients = BACKWARD(loss, live_parameters)
        gradients = {p:ordered_gradients[j] for (j,p) in ENUMERATE(S.P)}
        for p in S.P:
            REQUIRE gradients[p] exists; CHECK_FINITE(gradients[p])
            group = S.group[p]
            g[p] = gradients[p] + cfg.wd[group] * S.param[p]
            v_new[p] = cfg.mu * S.velocity[p] + g[p]
            p_new[p] = S.param[p] - cfg.rates[group,S.step] * v_new[p]
        CHECK_FINITE(all p_new, v_new, S.model.buffers)
        for p in S.P:
            COPY_VALUES_INTO(S.param[p],p_new[p])
            S.velocity[p] = v_new[p]
        S.step += 1
    CLEAR_GRADIENTS([S.param[p] for p in S.P])
    return S

RESET_ENCODERS(S, alpha, cfg):
    REQUIRE alpha finite, shape [K], values in [0,1]
    proposed_params = empty map; proposed_velocity = empty map
    for k in 0..K-1:
        for p in S.reset_set[k]:
            REQUIRE S.owner[p] == k and shape(S.anchor[p]) == shape(S.param[p])
            CHECK_FINITE(S.anchor[p],S.param[p],S.velocity[p])
            proposed_params[p] = (1-alpha[k])*S.param[p] + alpha[k]*S.anchor[p]
            proposed_velocity[p] = COPY(S.velocity[p])
            if alpha[k] > 0 and cfg.velocity_policy == SCALE:
                proposed_velocity[p] *= (1-alpha[k])
            if alpha[k] > 0 and cfg.velocity_policy == ZERO:
                proposed_velocity[p] = zeros_like(S.velocity[p])
    CHECK_FINITE(all proposed_params,proposed_velocity)
    for p in proposed_params:
        COPY_VALUES_INTO(S.param[p],proposed_params[p])
        S.velocity[p] = proposed_velocity[p]
    CLEAR_GRADIENTS([S.param[p] for p in S.P])
    return S                     # Head, other parameters, buffers, rates, step retained.
```

Joint cross-entropy sends gradients to the classifier and every trainable encoder path. The diagnostic is detached and runs with frozen normalization buffers and disabled stochastic training layers. Resetting is an assignment between updates, not another loss and not a step through the clustering computation. The default reset set contains all trainable encoder parameters. Frozen parameters are excluded explicitly; there are no unused trainable heads in this host.

Consider one encoder scalar with current value 2, anchor 0, velocity 3, and reset coefficient 0.5. The default `KEEP` reset produces parameter 1 and velocity 3. With subsequent data gradient 1, zero decay, momentum 0.9, and learning rate 0.1, the next update gives velocity 3.7 and parameter 0.63. Clearing velocity would instead give 0.9. These are distinct algorithms. Weight decay is evaluated at the *post-reset* parameter on the next training step; a smaller learning rate cannot reproduce the same state transition. The head and normalization running statistics remain at their pre-reset values, so the output function is generally not preserved even when most weights are retained.

For two resets with no learning in between, the retained coefficient on the starting parameter is $(1-\alpha_1)(1-\alpha_2)$, and all remaining weight goes to the same original anchor. Replacing that anchor with a newly sampled tensor changes this recurrence. No resetting event is needed when all coefficients are zero; the default state remains identical, including velocity. A coefficient of one restores the chosen parameters exactly to the anchor but still does not restore a complete initialized model, because the head, buffers, and optimizer state survive.

### Training caller, checkpoint choice, resume, and final prediction

`MODEL_SCHEMA_CHECK` checks parameter keys, shapes and dtypes against the declared architecture, finite parameters/floating buffers, nonnegative integer normalization counters, and prediction-contract dimensions. `GENERATOR_SCHEMA_CHECK` checks a serialized generator against its recorded algorithm and version. These are structural primitives, not evidence of model quality. The method-specific checkpoint checks are expanded below. The initialized pre-epoch state and completed-epoch states are the supported recovery points; a crash during an epoch replays that whole epoch from the last durable state.

```text
PREDICT(model, objects, prediction_contract):
    REQUIRE unique object IDs; model dimensions match prediction_contract
    model.mode = EVAL; result = empty ordered map
    with NO_GRAD:
        for object in objects in requested order:
            views = FIXED_VIEWS(object,prediction_contract)
            REQUIRE views nonempty and each view has all K modalities
            sum_logits = zeros(C)
            for view in views:
                sum_logits += FORWARD(model,BATCH_ONE(view))[0]
            mean_logits = sum_logits / LENGTH(views); CHECK_FINITE(mean_logits)
            probabilities = SOFTMAX(mean_logits,axis=CLASS)
            result[object.ID] = {probabilities,
                               label:ARGMAX_FIRST(mean_logits)}
    return result                 # No ground-truth labels are read.

EVALUATE(model, labeled_objects, contract):
    REQUIRE labeled_objects nonempty, unique IDs, labels in 0..C-1
    predictions = PREDICT(model,labeled_objects,contract)
    return METRICS_FROM_PREDICTIONS(predictions,labeled_objects,C)

METRICS_FROM_PREDICTIONS(predictions,labeled_objects,C):
    REQUIRE nonempty objects, valid labels, exact one-to-one ID match to predictions
    confusion = zeros_integer(C,C)
    for object in labeled_objects:
        confusion[object.y,predictions[object.ID].label] += 1
    accuracy = TRACE(confusion) / LENGTH(labeled_objects)
    for c in 0..C-1:
        tp = confusion[c,c]
        denominator = SUM(confusion[c,:]) + SUM(confusion[:,c])
        f1[c] = 0 if denominator == 0 else 2*tp/denominator
    return {accuracy, macro_f1:MEAN_c(f1[c]), confusion}

VALIDATE_STATE(S,spec,cfg,data_fingerprints,Ntrain):
    REQUIRE S.spec == spec and S.config == cfg and S.data_fingerprints == data_fingerprints
    REQUIRE S.contract == cfg.prediction_contract
    MODEL_SCHEMA_CHECK(S.model,spec,S.contract)
    P,owner,group,reset_set = REGISTER_PARAMETERS(S.model,cfg)
    REQUIRE (S.P,S.owner,S.group,S.reset_set) == (P,owner,group,reset_set)
    REQUIRE S.param aliases S.model.parameter_map and KEYS(S.velocity) == SET(P)
    REQUIRE KEYS(S.anchor) == UNION(reset_set)
    for p in P:
        REQUIRE shape_dtype(S.velocity[p]) == shape_dtype(S.param[p])
        CHECK_FINITE(S.velocity[p])
    for p in S.anchor:
        REQUIRE shape_dtype(S.anchor[p]) == shape_dtype(S.param[p])
        CHECK_FINITE(S.anchor[p])
    REQUIRE integer S.next_epoch in 0..cfg.T
    REQUIRE S.step == S.next_epoch * CEIL(Ntrain/cfg.batch_size)
    REQUIRE integer S.reset_attempts in 0..cfg.max_resets
    REQUIRE LENGTH(S.history) == S.reset_attempts
    eligible = [e for e in 0..S.next_epoch-1
                if e>0 and e % cfg.H==0 and e<cfg.T-1]
    expected_events = eligible[0:cfg.max_resets]
    REQUIRE [record.epoch for record in S.history] == expected_events
    GENERATOR_SCHEMA_CHECK(S.train_rng)
    if S.best != NONE:
        MODEL_SCHEMA_CHECK(S.best.model,spec,S.best.contract)
        REQUIRE S.best.contract == S.contract and finite S.best.score in [0,1]
        REQUIRE integer S.best.epoch in 0..S.next_epoch-1
    else: REQUIRE S.next_epoch == 0
    return VALID

INITIALIZE(spec, D, cfg, data_fingerprints):
    REQUIRE integer T >= 1, H >= 1, max_resets >= 0, batch_size >= 1 in cfg
    REQUIRE finite cfg.lambda > 0, cfg.margin >= 0, cfg.alpha_cap in [0,1]
    REQUIRE cfg.controller in {ABS_GAP,SIGNED_MARGIN}
    REQUIRE cfg.velocity_policy in {KEEP,SCALE,ZERO}
    REQUIRE finite cfg.mu in [0,1), all wd finite and nonnegative
    REQUIRE rates finite, positive, and covering every group and planned update
    model = BUILD(spec,cfg.init_seed)        # Initialization rule defined above.
    if cfg.pretrained != NONE:
        REQUIRE exact encoder architecture, keys, shapes, preprocessing compatibility
        LOAD_ENCODER_PARAMETERS_AND_BUFFERS(model,cfg.pretrained)
    P,owner,group,reset_set = REGISTER_PARAMETERS(model,cfg)
    # REGISTER uses explicit module membership, never name substring matching.
    REQUIRE each p has one group and one owner, reset sets disjoint subsets of P
    REQUIRE every declared encoder has at least one trainable/resettable parameter
    S = {model,param:model.parameter_map,P,owner,group,reset_set,
         anchor:{p:COPY(model.parameter_map[p]) for p in UNION(reset_set)},
         velocity:{p:zeros_like(model.parameter_map[p]) for p in P}, step:0, next_epoch:0,
         reset_attempts:0, best:NONE, train_rng:RNG(cfg.train_seed),
         config:COPY(cfg), spec:COPY(spec), contract:COPY(cfg.prediction_contract),
         data_fingerprints:COPY(data_fingerprints),
         history:[]}
    VALIDATE_STATE(S,spec,cfg,data_fingerprints,LENGTH(D))
    return S

FIT(spec,D,Vd,Vs,Ddiag,Vdiag,cfg,resume_checkpoint=NONE):
    durable = NONE
    try:
        REQUIRE split disjointness, fixed diagnostic subsets and recorded contracts
        REQUIRE D and Vs nonempty, Ddiag subset of D, Vdiag subset of Vd by ID and label
        data_fingerprints = HASH_DATA_CONTRACT(D,Vd,Vs,Ddiag,Vdiag,cfg)
        if resume_checkpoint == NONE:
            S = INITIALIZE(spec,D,cfg,data_fingerprints)
            ATOMIC_WRITE_CHECKPOINT(cfg.checkpoint_path,S)
        else:
            candidate = READ_COMPLETE_CHECKPOINT(resume_checkpoint)
            VALIDATE_STATE(candidate,spec,cfg,data_fingerprints,LENGTH(D))
            S = COPY(candidate)             # Original anchor, manifest, and generator retained.
        durable = COPY(S)
    on failure:
        return FAILED(reason,last_durable:NONE)
    for e in S.next_epoch..cfg.T-1:
        W = COPY(durable)                   # Working epoch; durable state is untouched.
        try:
            W = TRAIN_EPOCH(W,D,cfg)
            metrics = EVALUATE(W.model,Vs,W.contract)
            if W.best == NONE or metrics.accuracy > W.best.score:
                W.best = {model:COPY(W.model), contract:COPY(W.contract),
                          score:metrics.accuracy, epoch:e, metrics:COPY(metrics)}
            if e > 0 and e % cfg.H == 0 and e < cfg.T-1 and W.reset_attempts < cfg.max_resets:
                W.reset_attempts += 1
                diagnosis = DIAGNOSE(W.model,Ddiag,Vdiag,cfg)
                if diagnosis is VALID:
                    W = RESET_ENCODERS(W,diagnosis.alpha,cfg)
                W.history.append({epoch:e,diagnosis})
            W.next_epoch = e+1
            VALIDATE_STATE(W,spec,cfg,data_fingerprints,LENGTH(D))
            ATOMIC_WRITE_CHECKPOINT(cfg.checkpoint_path,W)
            durable = W
        on failure:
            return FAILED(reason,last_durable:durable)
    REQUIRE durable.best != NONE
    return SUCCESS({best:COPY(durable.best),resume_state:durable})

SELECT_AND_EXPORT(spec,D,Vd,Vs,Xtest,ordered_configs):
    REQUIRE ordered_configs nonempty; D and Vs nonempty
    REQUIRE globally valid object/label/content contracts and split disjointness
    winner = NONE; records = []
    for cfg in ordered_configs:
        try:
            Ddiag,Vdiag = CHOOSE_DIAGNOSTIC_OBJECTS(D,Vd,cfg)
            run = FIT(spec,D,Vd,Vs,Ddiag,Vdiag,cfg)
        on recipe setup failure:
            run = FAILED(reason,last_durable:NONE)
        records.append({config:cfg,outcome:run})
        if run is SUCCESS and (winner == NONE or run.best.score > winner.best.score):
            winner = run                     # Ties keep the earlier recipe.
    if winner == NONE: return FAILED_SELECTION(records,exported:NONE)
    exported = COPY({model:winner.best.model,contract:winner.best.contract})
    final_predictions = PREDICT(exported.model,Xtest,exported.contract)
    if Xtest has evaluation labels:
        final_metrics = METRICS_FROM_PREDICTIONS(final_predictions,Xtest,C)
    else: final_metrics = NONE
    return {exported,final_predictions,final_metrics,records}
```

`REGISTER_PARAMETERS` uses the serializable architecture manifest to return stable parameter keys, numeric modality owners, and rate groups; for the core route each encoder's reset set is its entire trainable parameter set. Restricted sets are implemented below. `ALIGNED_AUGMENTED_BATCH` loads the given IDs once, applies the recorded training transforms using the supplied generator, and returns tensors and labels in that ID order. It is an input pipeline primitive, not a new loss or diagnostic. `HASH_DATA_CONTRACT` hashes ordered split membership and each object's `(ID, y, content_digest)` together with preprocessing, fixed-view, and training-augmentation definitions. Replacing modality payloads under the same ID must change their content digest. Checkpoint paths are unique per recipe/seed; loading a checkpoint does not reinitialize its anchor or reset the scheduler index. Sampling failure after a successful recipe now leaves that winner eligible; sampling failure before it also allows the later successful recipe to run. A rejected resume checkpoint supplies no usable continuation state.

The driver deliberately selects before resetting, as the release does, and may export an earlier model. It does not export a transient post-reset state that has never been evaluated. At a resume boundary immediately after epoch 20, `next_epoch=21` and `reset_attempts=1`; the next call trains epoch 21 without repeating the event. At $T=21$, the no-final-reset guard prevents a reset after epoch 20. This guard changes the literal paper algorithm and that short release run; it leaves the published 90-epoch script's three reset times unchanged.

For label-free prediction, suppose two fixed views of one object produce logits $(2,0)$ and $(0,1)$. The caller averages logits to $(1,0.5)$, then returns class zero and its softmax probabilities under the original object ID. It does not average per-view hard labels or count frames as independent examples. Multiple-view logit averaging is a declared portable extension; one fixed clip view corresponds to the bounded release route, whose visual encoder already pools its two frames.

## Use, adaptation, and learning settings

| Scenario | Mapping and decision | What changes and what does not follow |
|---|---|---|
| Paired audio/video classification | Diagnose pooled encoder features, reset separate branches, keep joint head | Direct release mapping; match splits and augmentations before comparison |
| RGB and optical flow with pretrained encoders | Load both encoders first and save that state as the anchor | Published transfer; anchor means pretrained weights, not fresh random noise |
| Three modalities | Iterate over three independently owned encoder sets; no pairwise score normalization needed | Published sentiment classification transfer; each diagnostic requires paired labeled data |
| Nonlinear or bottleneck fusion | Tap meaningful modality-specific representations before cross-modal mixing; reset their owned parameters | Paper reports a Transformer example; no additive logit decomposition is required |
| Shared backbone or early cross-attention | Specify exclusive reset ownership and a meaningful feature tap | Not a drop-in mapping: one shared tensor cannot be reset twice with different coefficients |
| Regression, multilabel targets, or unpaired/missing sensors | Categorical cluster purity no longer supplies this contract | Binning targets or masking modalities changes the diagnostic and objective; no complete transfer claimed |

For pretrained encoders, resetting everything may damage broadly useful features. A concrete adaptation is to reset only each encoder's last declared block while still training all encoder blocks. This changes **where** the perturbation acts, not the host forward pass. Its anchor is copied after loading pretrained weights; the newly initialized fusion head receives ordinary supervised gradients on the first update, as do all trainable encoders. Exact encoder loading preserves encoder outputs under the same inputs, preprocessing, and evaluation state. Complete predictions depend on the newly initialized head; this route does not load or preserve a previously trained multimodal classifier. Changing only the reset-scope configuration on an otherwise identical constructed host leaves its predictions unchanged before the first reset. At a reset, only the unselected tensors and buffers retain their values; the complete function is not preserved. Gradient flow into earlier blocks can change on the next forward even though those blocks were not reset.

The next block supplies both the core diagnostic-subset caller and this adaptation. `SAMPLE_WITHOUT_REPLACEMENT` uses only its local generator and returns sampled IDs in sorted order. It never modifies the training sampler. `cfg.reset_blocks[k]` contains the expanded set of stable descendant module keys for each selected block. The same keys are resolved in each constructed, copied, or loaded model; no live module objects are stored in configuration. The manifest rejects overlapping ownership or an empty selected block set.

```text
CHOOSE_DIAGNOSTIC_OBJECTS(D,Vd,cfg):
    if cfg.diag_sampling == FULL: return D,Vd
    REQUIRE cfg.diag_sampling == MATCHED_CLASSES and integer cfg.per_class >= 2
    q = MIN(cfg.per_class,
            MIN_c COUNT(D.y==c), MIN_c COUNT(Vd.y==c))
    REQUIRE q >= 2
    selected_D = []; selected_V = []
    for c in 0..C-1:
        selected_D += SAMPLE_WITHOUT_REPLACEMENT(sorted D.IDs with y==c,q,
                                                RNG(cfg.subset_seed,TRAIN,c))
        selected_V += SAMPLE_WITHOUT_REPLACEMENT(sorted Vd.IDs with y==c,q,
                                                RNG(cfg.subset_seed,VALID,c))
    return D.objects_by_ID(sorted selected_D), Vd.objects_by_ID(sorted selected_V)

REGISTER_PARAMETERS(model,cfg):
    M = model.serializable_architecture_manifest
    P = ordered stable keys of trainable parameters used by model.forward
    for p in P:
        owners = [k for k in 0..K-1 if p in M.encoder_parameter_keys[k]]
        REQUIRE LENGTH(owners) <= 1
        owner[p] = owners[0] if owners nonempty else FUSION
        module_key = M.containing_module_key[p]
        group[p] = cfg.rate_group_for_module[module_key]
        REQUIRE group[p] is defined
    for k in 0..K-1:
        if cfg.reset_scope == ALL_ENCODER:
            reset_set[k] = {p in P: owner[p]==k}
        else:
            REQUIRE cfg.reset_scope == DECLARED_BLOCKS
            REQUIRE cfg.reset_blocks[k] subset of M.module_keys
            reset_set[k] = {p in P: owner[p]==k and
                                  M.containing_module_key[p] in cfg.reset_blocks[k]}
        REQUIRE reset_set[k] nonempty
    REQUIRE reset_sets pairwise disjoint
    return P,owner,group,reset_set

COMPARE_ADAPTATIONS(spec, pretrained, D,Vd,Vs,Xtest,base_cfg):
    common = COPY(base_cfg); common.pretrained = pretrained
    # SAME training IDs, augmentation, initialization seed, and update budget.
    candidates = []
    for (scope,policy,controller,sampling) in [
        (ALL_ENCODER,KEEP,ABS_GAP,FULL),
        (DECLARED_BLOCKS,KEEP,ABS_GAP,FULL),
        (DECLARED_BLOCKS,ZERO,ABS_GAP,FULL),
        (ALL_ENCODER,KEEP,SIGNED_MARGIN,MATCHED_CLASSES)]:
        cfg = COPY(common)
        cfg.reset_scope = scope; cfg.velocity_policy = policy
        cfg.controller = controller; cfg.diag_sampling = sampling
        cfg.checkpoint_path = UNIQUE_PATH(scope,policy,controller,sampling,cfg.init_seed)
        candidates.append(cfg)
    control = COPY(common); control.max_resets = 0
    control.checkpoint_path = UNIQUE_PATH(NO_RESET,control.init_seed)
    candidates.insert(0,control)
    return SELECT_AND_EXPORT(spec,D,Vd,Vs,Xtest,candidates)
```

The comparison is a proposed selection procedure, not a claim that these variants improve DR. `base_cfg` must supply a predeclared last-block manifest, margin, cap, sample count, and complete rate table. The first three variants isolate reset location and velocity handling; the last combines two diagnostic changes and must be split into separate ablations before attributing its cause. The no-reset control has the same update count but less diagnostic work; charge the measured diagnostic cost or add matched no-op passes when claiming equal total compute. Selection on `Vs` chooses the actual exported model through the same caller; the final test is not used to pick among variants.

For a scratch CREMA-D starting comparison, use the release's 90 epochs, batch 64, momentum 0.9, decay $10^{-4}$, constant rate 0.002, $H=20$, three resets, and $\lambda=3$. Also include the paper's stated 0.001 rate as a separately identified recipe. The paper uses $\lambda=7$ on Kinetics Sounds and UCF-101 and $\lambda=8$, $H=5$ on MOSI; these are published task settings, not universal constants. A rate group for pretrained encoders may start at one tenth of the head rate as a proposal, with both rates selected on validation under a fixed trial budget. Copy the chosen complete table into `rates`; the main loop and every adaptation consume it unchanged.

If warmup is used, finish the first warmup before the first reset. If a late reset is followed only by tiny decayed rates or too few updates, failure to recover may reflect the schedule rather than bad features. Compare a longer recovery interval, weaker cap, and a predeclared post-reset rate segment with a no-reset control receiving the same segment. Record the peak rate, warmup length, decay shape, and total updates. First establish immediate state preservation, then compare an unchanged recipe, then spend the same retuning budget on both methods. Failed retuning alone does not identify whether features, reset location, or optimizer memory caused the failure.

## Specific limits and candidate improvements

**Purity can confuse geometry, class composition, and learning.** Independent train/validation scaling removes each table's coordinate offsets and ranges; independent clustering lets both tables choose their own centers. Changes in class proportions, number of objects, outliers, feature anisotropy, or occupied clusters can change purity without a corresponding change in generalization. For example, many clusters can all be dominated by one common class. A small gap cannot distinguish two poor representations from two good ones, and the absolute gap treats validation superiority as a reason to reset. This is an operational measurement limit, not merely a missing experiment.

`MATCHED_CLASSES` above controls class counts and sample counts with fixed IDs; `SIGNED_MARGIN` changes the signal to $\max(0,P_D-P_V-\tau)$ and can cap the reset at a proposed value such as 0.5. The margin $\tau\geq0$ is selected on `Vs`, not on the final test; suggested trial values are 0, 0.02, and 0.05, with zero reset as a required control. A proposed subset start is 50 objects per class, limited by the smaller class count. The guard requires at least two per class: one per class gives $N=C$, where distinct singleton clusters can yield purity one regardless of useful generalization. The full diagnostic also permits that mathematical boundary but its result should not be treated as informative. Two per class is only a degeneracy guard, not an adequate sample-size guarantee. The modification prevents a reset solely because validation purity is higher. It does not solve nonlinear geometry, noisy labels, or dependence on the class partition, and stratification changes the population being measured. A weaker validation split can still cause a large signed gap. Reject the change if it suppresses useful resets or loses selected validation accuracy at the allotted cost. Additional seeds can quantify instability; choosing the most favorable purity among seeds would invalidate that check.

**Parameter interpolation does not preserve function or optimizer consistency.** Batch Normalization's running statistics describe pre-reset activations; the classifier expects pre-reset features; momentum can push along an earlier trajectory. `ZERO` and `SCALE` make alternative velocity handling implementable without silently changing the default. Both add only linear work in reset parameters. Zeroing may discard useful momentum and scaling has no general probabilistic justification. Keep the same rate table and compare the immediate loss jump, recovery updates, and held-out accuracy. Recalibrating normalization buffers is a separate possible intervention, but no generic recipe is promised: the correct layer modes, representative calibration distribution, and treatment of dropout/shared normalization depend on the host architecture and require an explicit forward contract before implementation.

**The method has no mechanism for producing absent task information.** Reducing a large-purity-gap branch can redistribute joint gradients, but cannot make a noise-only modality predictive of labels. The paper's corrupted-audio experiment motivates testing this case; it does not establish a general capacity estimator. Use unimodal baselines with matched training budgets, a noise-only sensor control, and modality removal at evaluation to distinguish representation improvement from classifier recalibration or substitution by another modality. These controls should be interpreted under their changed information sets, not called equivalent tasks.

**The validation set participates in training decisions.** Its labels choose reset coefficients repeatedly even without backpropagation. Best-model selection adds another adaptive use. A fresh final test is still necessary; copying the release's repeated test selection cannot produce an unbiased final estimate. Separate `Vd` and `Vs` reduces direct reuse but can increase variance when data are scarce. The report does not claim a statistical guarantee from that split.

**Cost is concentrated at reset events.** Besides ordinary joint forward/backward and optimizer work, the release extracts full training and validation features in evaluation mode. It executes the full model even though the diagnostic only needs pooled encoder outputs; the portable extraction avoids the unused fusion computation. With $R$ restarts and at most $I$ iterations, straightforward clustering costs approximately $O(RIC(N_D+N_V)\sum_k d_k)$ per event; feature storage is $O((N_D+N_V)\sum_k d_k)$. In each continuation state, the anchor adds one copy of reset parameters and momentum adds one copy of trainable parameters. Deep-copying that state also copies its anchor, velocity, and best snapshot. The literal transactional caller therefore holds several model and associated state copies, a deliberate robustness/memory tradeoff. Implementations can use durable serialization instead of simultaneous device copies if they preserve the stated recovery boundary. Inference retains only the selected model and preprocessing/view contract; no clusters, anchor, validation labels, or optimizer state are needed.

For large datasets, the fixed matched subset reduces diagnostic forward and clustering work, but it is an estimator change. Compare full versus subset diagnostics on the same saved model first, then compare completed training runs at matched total budgets; agreement on one checkpoint is not sufficient. Distributed extraction must gather each object exactly once, including removal of sampler padding by ID, before clustering. Per-rank clustering gives a different controller. The current pseudocode is single-process, full-precision, with one optimizer step per batch; accumulation or mixed precision requires defining the logical update, unscaling before finite checks, and a synchronized reset boundary before claiming equivalence.

## Remaining gaps and retained evidence

The complete supplied PDF and accessible arXiv v1 contain 16 pages including references, not the supplementary experiments repeatedly mentioned in the text. Searches of ECVA, Springer, arXiv, and the official repository did not recover that supplement. Exact corruption strength, all non-CREMA preprocessing and split details, alternate controller experiments, and complete classifier-probe tuning remain partial. The release does not pin its Python/dependency environment; no trained weights or author result logs were used here. No paper implementation was executed and no model was trained.

The concrete value of the extraction workflow here is the separation of the published controller from actual reset state, data processing, and selection behavior, plus complete callers for training and proposed adaptations. It does not establish measured benefit from the skill or from the proposed changes.

## Review status

Source gaps remain visible in the inspection record. Structural checks and document acceptance are separate from implementation success or measured model performance.
