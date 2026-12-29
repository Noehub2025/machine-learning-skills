# TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling

Yury Gorishniy, Akim Kotelnikov and Artem Babenko, International Conference on Learning Representations, 2025. Batch-list alias: *TabM: Parameter-Efficient Ensembling for Tabular Deep Learning*. The supplied 37-page paper matches the published conference PDF byte for byte. [Conference paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf)

## What one model predicts

TabM makes several predictions for one table row. Each member uses the same large hidden weight matrices, but can multiply each input coordinate and each output coordinate by its own learned scale. Each member also has its own final prediction head. Differences therefore begin **before** the first feature-mixing layer and survive all the way to the output. Training penalizes each member's error against the label of the row **that member actually saw**. Validation and inference send the *same* row to every member and average their predictions. For classification, those predictions are class probabilities. [Paper §§3.2–3.4, 5.1 and Fig. 1](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=4)

### What changed from earlier ensembles

| Construction | What can differ between members | What is chosen on validation |
| --- | --- | --- |
| Ordinary deep ensemble | All multilayer perceptron (MLP) weights; separately shuffled rows, training and stopping. | In the paper's baseline, tune one MLP and stop each run on its own score. |
| TabM-packed | A disjoint MLP and head for every member, evaluated in parallel. The paper uses a full-width special case of Packed-Ensembles. | Tune and stop on the mean prediction of the whole ensemble. |
| TabM-naive | One shared matrix per hidden layer with member-specific input and output scales and biases. All multiplicative scales start with random signs. | Same ensemble criterion. This applies the existing BatchEnsemble factorization. |
| TabM-mini | One member-specific input scale before the **first** layer, then ordinary shared layers, including shared biases. Heads remain separate. | Same criterion. This tests how much of the ensemble can be shared. |
| TabM | Same architecture as naive. Only the first input scale starts randomly. Every other multiplicative scale starts at one and can subsequently learn. | Same criterion. This makes later layers initially behave like mini when the other parameters match. |

Figure 1 separates the independent heads (blue) from the shared hidden matrices (green). Its lower-left path repeats input scale, shared multiplication, output scale, private bias, rectified linear unit (ReLU) and dropout. In the lower-right path the input scale sits **outside** the repetition. Only the test arrow takes a mean. The figure omits feature encoding and does not specify batching or probability conversion. Wen et al. supplied the rank-one weight modulation; Laurent et al. supplied the packed comparator. The input-only variant, selective initialization and their tabular evaluation are the changes to reproduce. [Fig. 1 and §3.3](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=5) · [BatchEnsemble §3.1](https://arxiv.org/html/2002.06715v2#S3.SS1) · [Packed-Ensembles §3](https://arxiv.org/pdf/2210.09184v3#page=4)

## Build the predictor

The pseudocode uses row vectors and zero-based positions. A feature section contains the consecutive coordinates produced by one raw column. The schema fixes the order of columns, category dictionaries, numeric transforms and section widths. Fit transforms on training rows only. The paper usually uses a quantile-to-normal transform fitted with small noise on the fitting data, then applies the stored transform to unperturbed values. Some datasets use standardization or no transformation. For the released binary-feature path, discard constant training columns and append binary columns coded zero/one to the categorical list; the network one-hot encodes these as well. Regression target mean $\mu$ and population standard deviation $\sigma$ come from training. The runner divides by that deviation directly. A portable fallback for a constant training target returns that constant for each requested ID and skips fitting. For numeric inputs the runner replaces transformed nonfinite values with finite numbers, then drops training-constant columns. The pseudocode requires a declared missing-value policy that produces finite transformed inputs before fitting bin edges. [Appendix D.2](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=18) · [Data transforms](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/lib/data.py#L262-L360) · [Binary columns and bin fitting](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/bin/model.py#L345-L401)

**Inputs to encoding.** Raw mode uses one scalar per numerical column. Embedded mode uses the paper's quantile-based piecewise-linear embedding, with $E$ trainable output coordinates per numerical column. For each such column, compute empirical quantiles on the retained transformed training column at equally spaced probabilities from zero to one, then remove duplicate edges. Drop constant numerical columns; require finite transformed values and at least one retained feature. The pinned library requires at least two training rows and a requested bin count strictly between one and the training row count. Its per-column affine weight $A$ and bias $a$ start independently uniform on $[-1/\sqrt E,1/\sqrt E]$. The coefficient vector $T_j$ for every actual interval starts at zero. The following ragged representation omits padded zero coordinates. [Embedding predecessor §3](https://proceedings.neurips.cc/paper_files/paper/2022/file/9e9f0ffc3d836836ca96cbf8fe14b105-Paper-Conference.pdf#page=3) · [TabM version B wrapper](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/lib/deep.py#L81-L94) · [Embedding implementation 0.0.11](https://github.com/yandex-research/rtdl-num-embeddings/blob/a02af2cf6bdb1e4d0148575b2e06528389cf1d65/package/rtdl_num_embeddings.py#L598-L760)

```text
encode(row, schema, embedding_parameters):
    parts = []
    for each retained numerical column f in schema order:
        x = apply fitted numeric transform for f to row[f]
        if raw mode: append [x] to parts
        else:
            e = edges[f]; m = length(e) - 1
            v = x * A[f] + a[f]
            for j = 0 .. m-1:
                q = (x - e[j]) / (e[j+1] - e[j])
                if j > 0: q = max(0, q)
                if j < m-1: q = min(1, q)
                v = v + q * T[f,j]
            append v to parts
    for each categorical column f in schema order:
        v = zeros(size of f's training dictionary)
        if row[f] occurs in that dictionary: v[dictionary[f][row[f]]] = 1
        append v to parts
    return concatenate(parts)      # numerical, then original categorical, then appended binary
```

Both outer intervals extrapolate. With edges $[0,2,4]$ and $x=6$, the two coefficients are $1,2$. There is no extra activation after the embedding in this configuration. The affine path receives gradients at the start, and the zero coefficients can learn whenever their inputs and upstream derivatives are nonzero. Every member contributes to the same embedding parameters. Unknown categories yield an all-zero section. [Paper Appendix D.8](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=20) · [One-hot encoding](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/lib/deep.py#L96-L130)

**Inputs to the backbone.** $K\geq1$ members, $L\geq1$ layers, $P$ encoded coordinates, $D$ hidden coordinates and $C$ outputs. Use $C=1$ for regression or the class count for classification, including two logits for binary classification in the paper's runner. The first matrix has shape $P\times D$, later ones $D\times D$, and each private head $D\times C$. The three implemented kinds are packed, mini and full. To construct naive, use the full forward path and initialize input and output scales throughout with random signs as in the paper's BatchEnsemble baseline. A draw with fan-in $n$ below is independent uniform on $[-1/\sqrt n,1/\sqrt n]$. Each assignment to a trainable array creates distinct parameter entries unless explicitly shared.

```text
initialize(kind, schema, K, L, D, C):
    require kind in {packed, mini, full}; require positive model dimensions
    initialize the chosen embedding parameters as defined above
    for l = 0 .. L-1:
        n = P if l == 0 else D
        if kind == packed:
            draw a separate W[l,k] of shape [n,D] and bias[l,k] of shape [D]
                with fan-in n for every k
        else:
            draw one shared W[l] of shape [n,D] and a bias vector u with fan-in n
            if kind == mini:
                bias[l] = u
                if l == 0: allocate R[0] with K independent rows of length n
            else:
                for k = 0 .. K-1:
                    bias[l,k] = independent trainable copy of u
                    R[l,k] = ones(n); S[l,k] = ones(D)
    if kind == full or kind == mini:
        for k = 0 .. K-1:
            for each raw feature section f:
                z = standard normal draw if numeric embeddings enabled else random sign
                copy z into every entry of R[0,k] in section f
                # Entries share an initial draw, then learn separately.
    for k = 0 .. K-1: draw separate head H[k], c[k] with fan-in D
    return all parameters

forward(row, k, parameters, training):
    h = encode(row, schema, embedding_parameters)
    for l = 0 .. L-1:
        if kind == packed: h = h @ W[l,k] + bias[l,k]
        if kind == mini:
            if l == 0: h = h * R[0,k]       # elementwise
            h = h @ W[l] + bias[l]
        if kind == full:
            h = ((h * R[l,k]) @ W[l]) * S[l,k] + bias[l,k]
        h = max(h, 0) coordinatewise
        if training: apply independent inverted dropout to h at configured rate
    return h @ H[k] + c[k]                 # one score vector for this row/member
```

With row-vector indexing the effective matrix entry is $W_{pq}R_{kp}S_{kq}$. Its modulation has rank at most one; the effective matrix can have full rank. One hidden layer uses $nD+K(n+2D)$ trainable parameters in full TabM versus $K(nD+D)$ in packed. Both have $K(DC+C)$ output parameters. First-layer input scales distinguish the branches even with dropout off. Equal later scales do not bind the members' future updates. For example, a scalar input of 2, an input scale of 3, a shared weight of 4, an output scale of 2 and a private bias of 1 produce 49 before the ReLU. Moving the bias inside the output scale would produce 50. The stronger model with embeddings can also be compared with a version of the *same* MLP that uses those embeddings. [Initialization and branches](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/bin/model.py#L44-L277) · [Layer initialization and computation](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/lib/deep.py#L159-L275)

## Train on member errors; predict on matched rows

**Inputs to training and prediction.** The table has unique row IDs. The request is an ordered list of IDs and can contain repetitions. $B$ counts row positions per member; $b$ is the actual size of the current slice. The released separate-batch policy gives each member a permutation of all training rows each epoch. Shared batches repeat one permutation across members. Always pair a slot with the label at its stored ID. Cross-entropy uses a stable log-softmax over classes. The receiver operating characteristic (ROC) area requires both classes. For accuracy, compare the label with the class of largest average probability. Record the split, fitted schema, target scale, seed and chosen architecture with the checkpoint.

```text
train_one_epoch(train_ids, theta, optimizer, batch_policy):
    if batch_policy == shared:
        p = random_permutation(train_ids); order[k] = p for every k
    else: order[k] = independent random_permutation(train_ids) for every k
    for each slice of consecutive positions in order, of length b <= B:
        total = 0
        for position t in that slice:
            for k = 0 .. K-1:
                i = order[k][t]
                z = forward(rows[i], k, theta, training=true)
                if regression: term = (z[0] - (label[i]-mu)/sigma)^2
                else: term = -log_softmax(z)[class_index(label[i])]
                total += term
        if total is nonfinite: return failure
        clear gradients; differentiate total/(b*K) through all paths
        if any gradient is nonfinite: return failure
        clip the joint gradient vector to unit Euclidean norm if its norm exceeds one
        take one AdamW step with those gradients and configured rate:
            no decay on biases or the embedding's affine A and a
            configured decay on other matrices and scales, including interval coefficients T
        if any updated weight or optimizer moment is nonfinite: discard failed fit state; return failure
    return updated theta and optimizer

predict(request_ids, theta, member_list):       # nonempty list; multiplicities count
    results = []
    for i in request_ids in original order:
        accum = 0
        for k in member_list:
            z = forward(rows[i], k, theta, training=false)
            if regression: accum += mu + sigma*z[0]
            else: accum += softmax(z, over classes)
        prediction = accum/length(member_list)
        append (i, prediction) to results
    return results                             # [] for an empty request

metric_on_pairs(pairs, ids):
    require nonempty ids and exact agreement between returned ID sequence and ids
    y = corresponding validation labels in ids order
    v = ordered prediction values from pairs; if any value nonfinite: return invalid
    if regression: return -sqrt(mean((v - y)^2))
    if metric is binary ROC area:
        require both classes in y; return area_under_ROC(y, v[:,1])
    if metric is accuracy: return mean(argmax(v, classes, lowest-index ties) == y)
    # These branches cover the paper's default evaluation metrics.

fit(theta, optimizer, train_ids, val_ids, batch_policy, keep_initial):
    all_members = [0, ..., K-1]; best = -infinity; best_theta = absent; stale = 0
    score_of(state) = metric_on_pairs(predict(val_ids, state, all_members), val_ids)
    if keep_initial:
        best = score_of(theta); require finite best
        best_theta = independent snapshot of this ensemble-shaped theta
    for each epoch within the training limit:
        result = train_one_epoch(train_ids, theta, optimizer, batch_policy)
        if result is failure: break
        theta, optimizer = result
        score = score_of(theta)
        if score is invalid or nonfinite: break
        if score > best:
            best = score; best_theta = independent snapshot of theta; stale = 0
        else: stale += 1
        if stale == 16: break
    require best_theta exists
    return best_theta                           # includes fixed schema and target metadata

fit_and_use(kind, train_ids, val_ids, request_ids, batch_policy, selection_policy):
    require nonempty train_ids and valid task labels
    if regression:
        require finite training labels
        mu = mean of training labels
        if all training labels equal the first: return [(i, first training label) for i in request_ids]
        sigma = population_std(training labels); require finite mu and finite sigma > 0
    fit the schema on training features and, in embedded mode, fit its numeric bin edges
    theta = initialize(kind, fitted_schema, K, L, D, C)
    store fitted schema, class order or (mu,sigma) in theta
    fitted = fit(theta, fresh AdamW, train_ids, val_ids, batch_policy, keep_initial=false)
    if selection_policy is supplied: return use_selection(fitted, val_ids, request_ids, selection_policy)
    return predict(request_ids, fitted, [0, ..., K-1])
```

Return probabilities when the caller scores probabilities. For the paper's binary evaluation use the probability at class index one. A caller needing class labels takes the largest entry after averaging, choosing the lowest class index on a tie. For example, positive-class logit differences $0$ and $\log 9$ give probabilities $0.5$ and $0.9$. The binary result is $0.7$; averaging the logit differences first would give $0.75$. With shared regression rows, target zero, member predictions $1,-1$ in standardized units, mean squared error is $1$, and the two output derivatives are $+1,-1$. The squared error of the mean would give zero gradients to both. [Loss and optimizer](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/bin/model.py#L427-L449) · [Prediction conversion](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/bin/model.py#L486-L549) · [Training and checkpointing](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/bin/model.py#L574-L666)

The portable loop rejects a nonfinite update or validation prediction and restores its last valid best snapshot; if none exists, fitting fails. The runner assigns a worst score to invalid predictions, checks all evaluated splits for validity and stops that run. It does not implement the portable pre-update checks or the constant-target fallback. If restarting at an epoch boundary, restore a consistent model, optimizer, step, early-stopping state and both batch and dropout random streams from that boundary. Inference needs only the fixed schema, output metadata and selected weights. [Archived checkpoint fields](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/bin/model.py#L551-L567)

To vectorize the separate-batch path, flatten the ID grid in position-major, member-minor order and gather both features and labels with that same flat index. Orders $[A,B]$ and $[B,A]$ therefore produce IDs $[A,B,B,A]$ and targets $[y_A,y_B,y_B,y_A]$. Training cannot average these two members at a position because they may refer to different rows. At inference, if the requested IDs are $[B,A,B]$, there are three returned pairs in that order. The shared dense matrix receives the sum of all member contributions divided by $bK$; each private head receives contributions only from its own slots, with the same denominator. In shared batches the embedding of one row can be computed once and broadcast with its gradient connected. Flattened hidden activations still have $bK$ rows. [Batch construction and flattening](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/bin/model.py#L574-L605)

Do not split an independently packed flat batch mid-member group. Any microbatch implementation must accumulate sums with the original full-step denominator, then clip and update once. The March 2025 runner fix removed a faulty chunked update for separate batches. The authors state that the archived results were obtained without this bug. [Author's fix](https://github.com/yandex-research/tabm/commit/f9c80198fba70cd9a06b9a2faaed893d04a62683)

The paper uses Adam with decoupled weight decay (AdamW), a constant learning rate, global gradient clipping at one, and validation patience of 16 epochs. Appendix A.3 reports that tuned TabM rates were often higher than MLP rates; its explanation in terms of effective batch size is a hypothesis. The paper's full and mini search varied the number of layers from 1 to 5, width from 64 to 1,024 and rate from $10^{-4}$ to $5\times10^{-3}$ with $K=32$. Biases are exempt from decay. In version B the affine embedding's slope $A$ and bias $a$ also have zero decay, while the interval coefficients $T$ use the default group with backbone matrices, head matrices and scales. Fitting an embedded model requires inspecting the dataset's saved configuration. For example, the Churn search chooses an embedding dimension from 8 to 32 and a bin count from 2 to 128; Table 7 labels 8 to 32 as its bin range. The later package's defaults, including three 512-wide blocks without embeddings, were not enforced in those experiments. [Appendix D.2 and Tables 6–7](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=21) · [Churn search](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/exp/tabm-mini-piecewiselinear/churn/0-tuning.toml) · [Parameter groups](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/lib/deep.py#L387-L437) · [Package defaults](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/tabm.py#L1680-L1710)

## What the evaluation establishes

- Across 46 datasets (28 regression, 18 classification; 37 random and 9 domain-aware splits), Figure 2 reports mean relative improvements over the tuned MLP of 0.96% for 32 independent MLPs, 1.42% for packed, 1.86% for naive, 1.00% when the first scale is removed from naive, 1.96% for mini, and 2.15% for full TabM. Each dot is one dataset; outliers are clipped, and full TabM's across-dataset standard deviation is 2.8 percentage points. The relative score on each dataset is $100(s/s_{\mathrm{MLP}}-1)$ percent, where both scores are measured on the same dataset after validation tuning and usually average 15 test seeds. The ratio is sensitive to a small baseline score. Relative scores use $R^2$ for regression, accuracy or area under the receiver operating characteristic curve for classification. Raw regression evaluations use root mean squared error. Figure 3 gives embedded mini a mean tier rank of 1.7 and full TabM 2.8. Figure 3 compares them with boosted trees, retrieval and attention models. Embedded mini leads on mean tier; individual datasets vary. Appendix D.3 orders models by mean score and assigns the current reference model's tier while its advantage is within its own across-seed standard deviation, then starts a new tier. These are benchmark comparisons after tuning, not accuracy-point gains on a single task. [§3.1 and Fig. 2](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=5)
- Packed can improve over independent training even with no shared matrices. Collective checkpoint choice **and** collective hyperparameter selection change together. Joint gradient clipping in the packed run can also couple otherwise disjoint weights. Match clipping and loss scaling in both arms before attributing the difference to selection. Compare the same disjoint runs with fixed weights and hyperparameters under individual versus ensemble checkpoint selection, then give both the same ensemble-aware tuning budget, to separate these effects. Comparing naive and full isolates the initialization design more closely; independent tuning, compute and optimization trajectories still affect the measured difference. Shared-batch full scored 2.07% and embedded mini 2.92% in the same plot. They change different parts of the method. [§§3.3–3.5](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=6)
- Figure 5 follows four datasets at depth 3 and width 512, without dropout, weight decay or early stopping, and with separately tuned rates. Figure 6's best individual member, chosen by validation, averages $-0.06\%$ relative to MLP. The Figure 5 loss of the averaged prediction drops below the mean individual loss. For squared error on the same row, their difference equals the population variance of the member predictions. This demonstrates differing predictions, but does not by itself show independent errors or calibrated uncertainty. Section 5.4 counts hidden units that never activated on 2,048 fixed training rows at the best validation checkpoint: across 46 datasets the mean fraction was 0.29 for one member and 0.14 for 32. Evaluating each unit on 32 member paths gives it more chances to activate; this statistic alone cannot attribute better validation performance to activation coverage. Figure 7 varies ensemble size on 17 datasets, tuning rate at each size; some narrow networks deteriorate as more members are added. Test a target dataset against a matched-width MLP, a wider compute-matched MLP and packed members under the same validation budget before assigning a gain to weight sharing alone. [Figs. 5–7 and Appendices D.5–D.7](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=9)
- Sharing saves parameter and optimizer-state storage. Dense multiplication, activation storage in training, and the output heads still scale with the number of evaluated members. Figure 4 uses A100 training times on larger datasets and single-thread, batch-one central processing unit throughput; Figure 10 instead shows batched graphics processor throughput. Table 3 reports tuned model sizes of $1.4\pm1.3$ million parameters for TabM and $1.0\pm1.0$ million for MLP. On full Maps Routing, Table 2 reports 0.1582 root mean squared error in 13.5 hours for embedded mini, against 0.1592 in 15 minutes for plain MLP. The compiled, mixed-precision, shared-batch variant took two hours at 0.1583. These costs include multiple changes and depend on hardware and batch size. [Fig. 4 and Table 2](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=8) · [Fig. 10 and Table 3](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=17)

## Reduce inference work after training

Figure 6 reports a mean of 8.8 selected entries out of 32, with a standard deviation of 6.6 and a score of 2.02% above MLP versus 2.15% for all 32. Appendix D.6 describes distinct members and stops when **both** no addition improves the current score and the current score already beats the full ensemble. The pinned runner stops on the first lack of strict improvement and marks only the starting head as used. A later head can thus appear twice. Without the selection logs one cannot identify the number of distinct heads in every reported result from the published count. [§5.2, Fig. 6](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=10) · [Appendix D.6](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=19) · [Selection loop](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/bin/model.py#L717-L788)

**Inputs to selection.** Cache $V_{ik}$ on labeled validation rows using the best checkpoint. Obtain column $k$ from the ordered values of `predict(val_ids, theta, [k])`. Scores below use the task's higher-is-better metric on the ordered rowwise means; require finite scores and a nonempty validation split on which the metric is defined. The unique-member policy below completes the appendix's two-condition description by taking the best remaining candidate even when it does not improve, and stopping once all members are included. The released policy reproduces the control flow of the pinned file.

```text
select(V, val_ids, policy):
    score(I) = metric_on_pairs(zip(val_ids, rowwise_mean(V[:,I], over listed members)), val_ids)
    all = [0, ..., K-1]; full_score = score(all)
    first = smallest index maximizing score([k]); selected = [first]
    while length(selected) < K:
        candidates = all except first if policy == released else all except selected
        j = smallest candidate maximizing score(selected followed by j)
        new = score(selected followed by j); old = score(selected)
        if new <= old and (policy == released or old > full_score): break
        append j to selected
    return selected

use_selection(theta, val_ids, request_ids, policy):
    for k = 0 .. K-1: V[:,k] = ordered prediction values from predict(val_ids, theta, [k])
    indices = select(V, val_ids, policy)
    return predict(request_ids, theta, indices)
```

If all three heads tie by predicting the same validation value, the released path returns $[0]$. The unique-member path returns $[0,1,2]$ because the current score never strictly beats the full score. If their subsequent regression predictions are $[1,2,3]$, the respective callers return $1$ and $2$. A repeated member acts as an integer weight. If physical pruning is required, keep each **unique** selected head and its corresponding adapter rows in matching order, retain shared weights, and weight the head's prediction by its multiplicity divided by the length of the selected list. Check the compact model against the unpruned model evaluated on this very list. A unique strict-gain selector that stops at its first local maximum would be a third policy. Pruning still pays for the original training, full validation prediction and candidate scoring. It pays off when savings on subsequent queries exceed the selection cost. [Released scorer and saved indices](https://github.com/yandex-research/tabm/blob/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper/bin/model.py#L739-L790)

## Transfer and an adaptation for an existing MLP

**Architecture reuse.** A labeled table of transactions with fixed numeric fields, categories and a supervised probability target supplies the same inputs, supervision and output semantics. Fit the encoder on the training period and use a later period for validation if that matches deployment. A table of measurements with a scalar target uses the same backbone with a one-coordinate head and a saved target scale. Each task trains its own parameters unless the column definitions, encoding and output semantics are compatible with an existing checkpoint. A deployment that expects each row to attend to other members of the current request, or needs a calibrated prediction interval, has additional requirements. TabM computes each row independently and the member spread alone supplies neither a cross-row interaction nor a coverage guarantee. [Appendix A.4](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=15)

**Proposal: branch a fitted MLP without a jump in its predictions.** Standard mini starts with random scales and heads, so installing those directly changes the existing function. An existing compatible MLP can instead supply the shared weights and all initial heads. Use this when retaining the deployed starting prediction matters. The original and new model must use the same schema, class order or target scale, activations and deterministic evaluation. This construction covers a plain unnormalized backbone. Mixing running statistics across members or replacing a different feature encoder would require a new preservation argument. MotherNets likewise transfers a trained function before continuing each target network independently. Here the members retain one trainable shared backbone, so updates from one member can change every other member's prediction. [MotherNets, Fig. 2 and §3](https://proceedings.mlsys.org/paper_files/paper/2020/file/4a420924d20bc025ebb37849169e6ebd-Paper.pdf#page=3)

```text
branch_and_fit(host, K, train_ids, val_ids, request_ids):
    require K >= 2 and the same input layout, block operations and output coordinates
    if regression: require the host's stored mean is finite and its scale is finite and positive
    theta = mini model with the host's dimensions and dropout setting
    copy host's fitted schema, target scale and any embedding parameters
    copy all host hidden weights and biases once into theta's shared backbone
    for k = 0 .. K-1:
        R[0,k] = independent trainable vector of ones
        H[k], c[k] = independent trainable copies of host's output weight and bias
    # Compare each converted member in evaluation mode to the host before updating.
    for i in val_ids:
        for k = 0 .. K-1: require forward(rows[i], k, theta, false) matches host's raw scores
    optimizer = fresh AdamW with step count and moments reset for every parameter
    fitted = fit(theta, optimizer, train_ids, val_ids, separate, keep_initial=true)
    return predict(request_ids, fitted, [0, ..., K-1])
```

Before any update, each path has the same function as the host, so its probability or regression mean is preserved. All retained paths and scales are trainable. Distinct permutations can break symmetry immediately even without dropout. Consider one input, unit positive hidden value, unit input scale, shared weight one, zero biases and a head weight one. In a two-member step let the two distinct row IDs have this same input and standardized labels zero and two. Their predictions are one; the two private head-weight gradients are $+1$ and $-1$, as are their first-scale gradients. The two data-gradient contributions to the shared weight cancel; decoupled weight decay could still move a decayed weight. If both copies always see the same rows and dropout masks, deterministic updates keep them tied. Distinct ordering is an opportunity for separation, not a guarantee on identical examples.

Start the conversion and a continued-host control from the same checkpoint, with fresh moments, identical constant learning rate, no warmup and the same clipping/decay rule in both. Use the host's last stable rate for this unchanged-recipe comparison, including the same validation cadence and patience. If reset moments cause a large initial displacement or early validation deterioration, try a lower constant rate first. In a second comparison, give both models the same finite tuning budget; test lower and higher rates around that start, and a short ramp to a candidate peak only if the early updates are unstable. Allow enough complete passes for branch disagreement to develop and select on the ensemble's validation score. Track held-out error, per-member errors and disagreement on the same rows, wall time, peak training memory and serving latency. Compare with ordinary scratch mini, a continued host with the same wall-time allowance, and a tied-branch control under the same row exposure. Reject conversion if it changes epoch-zero predictions, if its served result fails the application's accuracy/latency requirements, or if the continued model is as good within the comparison's uncertainty and cheaper. This proposal has no measured outcome here.

## Scope of the review

The attached paper, its appendix and the archived experiment runner support the algorithm and the benchmark claims above. The official package at the inspected revision reports version 0.0.3; its constructor and tutorial are later interfaces. We inspected the code, traced examples and reviewed the document. No model was trained, timed or deployed. Source inspection
