# Neural Additive Models: build a prediction from one curve per feature

A neural additive model (NAM) predicts by evaluating a small neural network on each input column and adding the results to an intercept. For a binary outcome the sum is a log odds. For ordinary regression it is the prediction itself. A reader with the fitted curves, intercept, input transformations and output rule can reconstruct any prediction. A pair of patients with identical values in one column receive the same contribution from that column. Their final probabilities can respond differently to the same change because the sigmoid acts on the total score.

Agarwal et al. (2021) show how to train these curves jointly, how to make a network responsive to narrow changes in a scalar input, and how to share curves across related tasks. Their tabular comparisons support trying the model alongside a tree-based additive model. A fitted curve explains a particular predictor. Correlated features, sparse data and decisions about how measurements were recorded all affect what can be inferred from it. [Conference paper](https://proceedings.neurips.cc/paper_files/paper/2021/file/251bd0442dfcc53b5a761e050f8022b8-Paper.pdf) · [Appendix](https://proceedings.neurips.cc/paper_files/paper/2021/file/251bd0442dfcc53b5a761e050f8022b8-Supplemental.pdf)

## What changed from earlier additive models

A generalized additive model represents the conditional mean through a link function. With $K$ features and score $z$, its binary form is

$$
z(x)=\beta+\sum_{k=1}^{K} f_k(x_k), \qquad
\log\frac{P(Y=1\mid x)}{1-P(Y=1\mid x)}=z(x), \qquad
P(Y=1\mid x)=\sigma(z(x)).
$$

Here $\beta$ is the shared intercept. The link is the logit and its inverse is the sigmoid $\sigma$. The identity link gives the regression form. A linear model uses slopes $f_k(u)=a_k u$. Splines or boosted shallow trees can supply nonlinear curves. Lou et al. compared additive shape estimators well before this paper, including tree-based ways of retaining sharp changes. Earlier generalized additive neural networks also used feature-specific subnets. The NAM authors describe an interactive predecessor in which a practitioner inspected partial residuals to decide how many units to add or remove. [Lou et al., Sections 2–4](https://www.cs.cornell.edu/~yinlou/papers/lou-kdd12.pdf) · [NAM Appendix A.7](https://proceedings.neurips.cc/paper_files/paper/2021/file/251bd0442dfcc53b5a761e050f8022b8-Supplemental.pdf#page=6)

NAM keeps the univariate inputs and additive score, and fits potentially wide or deep subnets together by backpropagation. The residual of a prediction supplies a training signal to every contributing subnet. Figure 1 shows where information first meets: each box has its own input, and only the scalar outputs and intercept enter the sum. A neural net that first mixes columns and then labels its hidden outputs with feature names would lose this property. In the paper's fraud example, most inputs are principal components. Exact curves for those coordinates give much less information about the original actions behind a transaction.

## Build each feature curve

A rectified linear unit (ReLU) can express sharp changes with large slopes. Reaching such slopes in minibatch training was difficult in the authors' toy problem. Their exp-centered unit (ExU) learns a log slope $w$ and a center $c$. With the cap used in their experiments,

$$
h(u)=\min\{1,\max\{0,e^w(u-c)\}\}.
$$

The ramp starts at $c$ and ends at $c+e^{-w}$. Above that interval the unit outputs one. Its *slope* has local support, while its output can persist beyond the ramp. A signed readout can produce either an upward or a downward step; two opposite readouts can bound a local bump. In the interior, $\partial h/\partial w=e^w(u-c)$ and $\partial h/\partial c=-e^w$. In the plateaus both derivatives vanish away from the endpoints. The implementation's clipping primitive supplies the boundary derivative. Scale inputs before choosing the centers: a width of 0.018 in scaled units can mean something quite different in years, dollars or lab units.

Inputs: $X$ is a finite $B\times K$ matrix of transformed columns in a fixed order. Each subnet has independent parameters. A Glorot-uniform matrix with fan-in $a$ and fan-out $b$ draws each entry uniformly from $[-\sqrt{6/(a+b)},\sqrt{6/(a+b)}]$. A truncated normal redraws values more than two nominal standard deviations from the mean. Symbols $p_h,p_f$ are the hidden and feature dropout probabilities, both below one. `@` denotes matrix multiplication; row vectors broadcast across examples.

```text
initialize(X_fit, type, width_policy):
    beta = 0
    for column k:
        H = chosen first width for k
        if width_policy is "release cap":
            H = min(chosen cap, multiplier * count_distinct(X_fit[:, k]))
        c[k] = independent truncated_normal(0, 0.5, size=H)
        if type is shallow ExU:
            w[k] = independent truncated_normal(4, 0.5, size=H)
            extra[k] = []
        else:                                   # deep standard ReLU
            w[k] = Glorot_uniform(1, H)
            extra[k] = [(Glorot_uniform(H,64), zeros(64)),
                        (Glorot_uniform(64,32), zeros(32))]
        v[k] = Glorot_uniform(last_hidden_width, 1)
    return parameters for every column and beta

drop(A, p, training):
    if not training or p == 0: return A
    M = independent Bernoulli(1-p) for each entry of A
    return (M * A) / (1-p)

curve(k, u, training):                         # u: B by 1; one member's parameters
    centered = u - c[k]                         # B by H
    if type is shallow ExU:
        h = clip(exp(w[k]) * centered, 0, 1)
    else:
        h = maximum(0, w[k] * centered)
    h = drop(h, p_h, training)
    for (W, b) in extra[k]:
        h = drop(maximum(0, h @ W + b), p_h, training)
    return reshape(h @ v[k], [len(u)])          # scalar, signed, no output bias

forward(X, training):
    F[:, k] = curve(k, X[:, k:k+1], training) for each k
    z = beta + row_sum(drop(F, p_f, training))
    return z, F                                # z: B; F: B by K before feature dropout
```

For $w=\log 4$, $c=0.25$ and inputs $0.20,0.375,0.80$, one unit returns $0,0.5,1$. Readout $-2$ gives contributions $0,-1,-2$. With intercept 1 and no other active curve, the scores are $1,0,-1$ and the middle class probability is 0.5. A cap on $w$ or on the output of the entire subnet would produce a different function. Check finiteness of $e^w$ in the compute type. Extreme $w$ can overflow before clipping, including when multiplied by an exact zero. Monitor ramp occupancy and reject a nonfinite update before committing it.

The paper compared a 1,024-unit shallow ExU network against a 64–64–32 standard network for the benchmark fits. Section 2 describes a normal initialization with mean in $[3,4]$; the Google release uses a truncated normal with mean 4 and nominal standard deviation 0.5 for ExU log slopes, and one centered at zero with the same nominal standard deviation for centers. The standard first layer also uses a learned center, with an unconstrained Glorot slope. The release's builder uses $H_k=\min(H_{\max},m\,U_k)$ where $U_k$ is the number of distinct fitting values. With default cap 1,000 and multiplier 2 a binary column gets four units. Specify the intended architecture: the launcher's default deep configuration is not the reported shallow ExU recipe. [Feature nets and initialization](https://github.com/google-research/google-research/blob/cf61877d4c0021ff40ec3ecc0334aaa3937a1fcb/neural_additive_models/models.py#L41-L175) · [Width policy](https://github.com/google-research/google-research/blob/cf61877d4c0021ff40ec3ecc0334aaa3937a1fcb/neural_additive_models/graph_builder.py#L274-L300)

## Fit all curves together

The prediction loss uses a stochastic training pass. Hidden dropout perturbs the representation inside one curve. Feature dropout independently removes whole scalar contributions for individual rows before the sum. The Google implementation computes an additional differentiable pass with dropout disabled when the output penalty is positive. This shrinks unmasked curve magnitudes; large opposing terms otherwise can cancel in the sum. Its weight penalty covers every trainable variable including centers and the intercept. It is an explicit objective term, so replacing it with decoupled optimizer weight decay changes the update.

Inputs: raw fields have fixed types and identities, and fitting rows are nonempty. This portable preprocessing policy uses distinct reserved category labels for missing and previously unseen values. Numeric values are finite or marked missing. Every transformed column keeps the identity of its source field, so an added missingness indicator returns to the correct curve group at export.

```text
fit_column_transforms(fit_rows):
    for each raw field j in declared order:
        if numeric:
            obs = all observed fitting values for j
            fill[j] = median(obs) if obs is nonempty else 0
            lo[j], hi[j] = (min(obs), max(obs)) if obs is nonempty else (0, 0)
            record two columns owned by j: scaled number and missing flag
        else:
            vocab[j] = sorted distinct observed category values followed by MISSING and UNKNOWN
            record one indicator per vocab entry, all owned by j
    return frozen typed schema, column order, ownership, fill, bounds and vocabulary

transform(prep, rows):
    for each input row r in supplied order and field j in schema order:
        if numeric:
            u = fill[j] if missing else observed value
            a = 0 if hi[j] == lo[j] else 2*(u-lo[j])/(hi[j]-lo[j])-1
            emit a and integer(is_missing)         # retain out-of-range a
        else:
            key = MISSING if missing else (value if value in vocab[j] else UNKNOWN)
            emit integer(key == category) for each category in vocab[j]
    return finite row-by-column matrix in recorded order
```

For fitting values 10, 20 and one missing, a missing numeric field becomes $(0,1)$ and a new value 25 becomes $(2,0)$. A training-constant field emits zero in its numeric branch even for a new value; report such support violations separately. An unseen category activates the reserved unknown bit. That bit has no positive fitting example and its effect lacks empirical support. The portable example retains binary flags in $\{0,1\}$ and uses training-only extrema. The original loader one-hot encodes and applies min–max scaling to the full transformed matrix before splitting.

Inputs: fitting and validation rows are disjoint and nonempty. The transform and parameterized forward pass defined above are bound to the same member. Require positive epoch and patience limits. For the portable Adam update use moment coefficients 0.9 and 0.999, bias-correct both moment estimates, and divide the corrected first moment by the square root of the corrected second plus $10^{-8}$. $N$ is the nonzero number of fitting rows. Use finite regression targets or binary labels 0/1. The elementwise primitive `BCE(z,y)` uses the signed margin $a=(1-2y)z$. For $a>0$ evaluate $a+\operatorname{log1p}(\exp(-a))$; otherwise evaluate $\operatorname{log1p}(\exp(a))$. Evaluate only the selected branch. Both have derivative $\sigma(a)$, including $1/2$ at zero. The logit derivative is $(1-2y)\sigma(a)$. A differentiable library softplus applied to this signed margin implements the same operation. This retains the small loss and gradient for correctly predicted positive labels at large positive scores. The sampling mode, learning rate, penalty coefficients, checkpoint metric, patience and cap are specified before fitting. This portable loop selects on validation loss at the natural class frequencies. Its metric, fold-local preprocessing and validation cadence are deliberate choices.

```text
fit_member(raw_fit, raw_val, config):
    prep = fit_column_transforms(raw_fit.X)      # imputation, category order, min/max
    X, V = transform(prep, raw_fit.X), transform(prep, raw_val.X)
    N, K = shape(X)
    theta = initialize(X, config.type, config.width_policy)
    opt = Adam(theta, config.lr)                # fresh moments and step counter
    best_loss, best, stale = infinity, none, 0
    B = min(config.batch_size, N)
    for epoch from 1 through config.max_epochs:
        if mode is natural: order = random_permutation(N)
        for step from 0 through floor(N / B)-1:
            if mode is balanced_binary:        # requires both classes
                for each of B positions:
                    pick class uniformly, then a fitting row uniformly of that class
            else:
                pick order[step*B : (step+1)*B] # omit shuffled tail in this loop
            Xb, y = all columns and labels of the selected rows, in draw order
            z, _ = forward(Xb, true)
            L = mean(BCE(z,y)) if binary else mean((z-y)^2)
            if lambda_out > 0:
                _, F_clean = forward(Xb, false)  # keep computational graph
                L += lambda_out * sum(F_clean^2) / (B*K)
            if lambda_w > 0:
                L += lambda_w * sum_of_squares(all trainable parameters) / (2*K)
            g = differentiate L jointly with respect to theta
            candidate = propose one Adam step from (theta, opt) using g
            if loss, gradients, proposed parameters or moments are nonfinite:
                discard candidate and abort this trial
            theta, opt = candidate                # commit together after the checks
        opt.learning_rate *= config.decay
        zv, _ = forward(V, false)
        value = mean(BCE(zv,raw_val.y)) if binary else mean((zv-raw_val.y)^2)
        if value is not finite: abort this trial
        if value < best_loss:
            best_loss, best, stale = value, copy(theta), 0
        else: stale += 1
        if stale >= config.patience: break
    member = bind forward to best subnet weights, best beta, stored widths and config
    member.prep = prep                          # frozen schema and column ownership
    return member
```

As an arithmetic check, take one row with clean contributions $(2,-1)$, $\beta=0$ and no hidden dropout. If feature dropout has rate 0.5 and retains only the second term, the loss sees score $-2$. The raw output penalty before multiplication by its coefficient is $(2^2+(-1)^2)/2=2.5$. Its gradient with respect to the *first* contribution is 2, even though the task gradient through that term is zero for this mask. Penalizing the masked tensor would train a different model. If resume is required, also save optimizer state, epoch, current rate, random generator and sampler state, preprocessing, best checkpoint and patience counter. Restoring the prediction snapshot alone reproduces evaluation, not the next stochastic update. [Google training graph](https://github.com/google-research/google-research/blob/64f4804c078f5e3f48b8289ae3b8a23a40a034e9/neural_additive_models/graph_builder.py#L35-L130)

The paper gives Adam, batch size 1,024, at most 1,000 epochs, epochwise learning-rate decay of 0.995 and validation early stopping. Appendix A.6 reports no dropout for either regression task. The reported MIMIC-II setting uses learning rate 0.005, hidden dropout 0.2, feature dropout 0 and output penalty 0.3. Credit fraud uses learning rate 0.0157, hidden dropout 0.8 and zero output penalty. The written output-penalty search interval $[0.001,0.1)$ cannot produce either of those values. Treat these as reported configurations, with the historical search unresolved. The Google trainer's defaults evaluate every ten epochs with a 60-epoch patience flag. It draws binary training examples from two class streams with equal probability in expectation. Such resampling changes the effective prior. For population probabilities, validate calibration on representative untouched rows or use a natural-frequency fit. Re-centering curves alone cannot fix a shift in prior.

In the release, transformation is fitted before the fold split and one-hot output names are built separately from the transformer's output order. The portable transform above stores the order of the actual emitted columns. When explaining a category, evaluate its legal encoded row and sum every indicator contribution belonging to that field. Reusing display names derived separately from the encoder risks assigning a correct numerical term to the wrong field. [Released data path](https://github.com/google-research/google-research/blob/cf61877d4c0021ff40ec3ecc0334aaa3937a1fcb/neural_additive_models/data_utils.py#L332-L441)

## Turn curves into exact predictions

Constants can move between curves and the intercept without changing a score. Pick a fixed nonempty reference sample from the training population and average each curve on the *rows*, respecting repeats. Subtract those averages from the curves and add their sum to the intercept. Use the resulting constants for validation, production and plotting. A common raw reference across ensemble members also makes curves easier to compare. Each member still applies its own fitted input transform.

Inputs: members are fitted additive models with evaluation-mode dropout off and matching raw field meanings. A member can have its own encoded columns. Group these columns by raw field before combining members. $R$ contains training reference rows with their natural frequency. `mode` specifies regression, mean binary score before sigmoid, or mean binary probability.

```text
raw_terms(member, rows):
    X = transform(member.prep, rows)
    _, F = member.forward(X, false)
    G[:,j] = sum(F[:,k] for k with member.prep.owner[k] == j)
    return G                                   # rows by raw field

export(members, R):
    for m in members:
        mean_term[m] = column_mean(raw_terms(m, R))
        base[m] = m.beta + sum(mean_term[m])
        direct, _ = m.forward(transform(m.prep, R), false)
        reconstructed = base[m] + row_sum(raw_terms(m, R) - mean_term[m])
        verify direct and reconstructed agree to numerical precision on every reference row
    return members, mean_term, base

explain_and_predict(exported, rows, mode):
    for each member m:
        C[m] = raw_terms(m, rows) - mean_term[m]
        Z[m] = base[m] + row_sum(C[m])
    if mode is mean_probability:
        return mean_over_members(sigmoid(Z)), base, C  # separate member decompositions
    mean_base = mean_over_members(base)
    mean_C = mean_over_members(C)
    score = mean_base + row_sum(mean_C)
    pred = score if mode is regression else sigmoid(score)
    return pred, mean_base, mean_C
```

Suppose the reference feature outputs are $(0,2),(0,2),(3,-1)$. Their row means are $(1,1)$. With $\beta=-1$, the centered intercept is 1. A new row with outputs $(3,2)$ has centered terms $(2,1)$ and score 4 by either route. For binary classification its probability is about 0.982. The intercept equals the reference mean *score*, so its sigmoid generally differs from the mean probability. Setting a centered curve to zero preserves the mean reference score and changes individual predictions. It need not preserve calibration, ranking or group fairness.

For member logits 0 and 4, averaging probabilities gives about 0.741 and applying the sigmoid to their average gives about 0.881. Only the second convention generally permits collapsing the ensemble to one set of exact additive logit curves. The paper describes an ensemble without specifying the pooling scale in Appendix A.5. The later coauthor wrapper averages raw scores and then applies the sigmoid. Keep that distinction when comparing implementations. Plot in raw units, overlay centered member curves with reference counts, and label the vertical axis in score units. A coarse grid can miss an ExU ramp; evaluate the actual network for exact predictions. [NAM Section 2.1](https://proceedings.neurips.cc/paper_files/paper/2021/file/251bd0442dfcc53b5a761e050f8022b8-Paper.pdf#page=4) · [Later wrapper](https://github.com/lemeln/nam/blob/3c5c5bbf86d6343d59743160d6a321c9f6f4dc40/nam/wrapper/wrapper.py#L163-L179)

Centering resolves constants. It does little to separate interchangeable predictors. If $X_1=X_2$ takes the values $-1,1$ equally often, the two centered decompositions $(f_1(u),f_2(u))=(u,0)$ and $(0,u)$ agree on every supported row. They disagree at $(1,-1)$ and assign all credit to different fields. With near duplicates, inspect both individual curves and the grouped sum on actual rows across splits, as well as performance when the relationship changes. Feature dropout encourages spreading credit across predictive substitutes; it cannot reveal a unique cause. The dip at PFratio 332 in Appendix A.1 illustrates another ambiguity: mean imputation mapped many missing observations to that value. A sharp curve can correctly describe the predictor while mostly describing how data were collected.

## Share curves across related tasks

Suppose each task observes the same fields but needs a different curve for some of them. For feature $k$, learn $S$ scalar subnets $h_{ks}(x_k)$ and let task $t$ learn mixing weights $A_{kts}$. The resulting curve for one task and one field is $F_{tk}(u)=\sum_s A_{kts}h_{ks}(u)$. The mixing weights may have either sign and need not sum to one. Keep a bias $b_t$ for each task, then add its own $K$ curves. This is supervised sharing *across tasks within a field*. An ensemble instead fits multiple predictors and aggregates them after training. Subnet count, task count and ensemble size are three separate choices.

Inputs: $B$ rows, $K$ scalar columns, $S\ge1$ subnets per feature, $T$ tasks, targets $Y$ and observed-label mask $M$ of shape $B\times T$. Subnets use the `curve` construction with their own parameters. The task function below uses the correct loss for each observed label, including when other labels on that row are missing. This portable version uses the paper's bias-free mixture, fresh independent subnets, Glorot mixing weights, zero task intercepts and an unregularized data objective; hidden/feature dropout can still be enabled. `advance` means one Adam step on the gradients of its scalar loss.

```text
multi(X, training):
    for k in columns:
        H[:,k,s] = curve((k,s), X[:, k:k+1], training) for each s
        F[:,t,k] = sum_s(A[k,t,s] * H[:,k,s]) for each t
    Z = b + sum_over_features(drop(F, p_f, training))  # B by T
    return Z, F

multi_update(X, Y, M):
    active = [t for t in tasks if any(M[:,t])]
    if active is empty: return without changing parameters, moments or step count
    Z, _ = multi(X, true)
    L = 0
    for t in active:
        I = indices where M[:,t] is true
        if task t is binary: L += mean(BCE(Z[I,t],Y[I,t]))
        else:                L += mean((Z[I,t]-Y[I,t])^2)
    advance(joint parameters, L)                # sum of per-task means

predict_task(X, task_ids):
    Z, F = multi(X, false)
    for row r in input order:
        t = task_ids[r]                         # task identity available for this row
        pred[r] = sigmoid(Z[r,t]) if binary(t) else Z[r,t]
        terms[r,:] = F[r,t,:]
    return pred, terms                         # raw terms sum to score with b[t]
```

If a field's subnets return $(2,-1)$, task weights $(1,2)$ yield 0 while $(0,-1)$ yield 1. With zero task intercepts and no other fields, the two binary probabilities are 0.5 and about 0.731. A row labeled only for task 2 gives a data gradient to the second mixing row and to the shared subnets in proportion to that row's weights. At these weights the first subnet receives zero task-2 gradient. Summing all observed labels and dividing by their pooled count instead would give heavily observed tasks more influence. For one-task-per-row data, arrange balanced batches or explicitly use the active-task rule. In a new dataset, fit and validate the objective against the metric and task frequencies of interest. Store the task ID with each output and center curves separately per task on a declared reference.

The linked coauthor implementation uses a linear layer with bias for the subnet-to-task mixture, in addition to a shared-per-task intercept. During inference these field-specific constants can be folded into that intercept. During training their position relative to feature dropout and their penalties matter. Its feature module applies dropout after each listed layer, including the final readout. Its regularizer uses the returned dropped feature outputs, while its weighted data loss divides by the observed weight separately for each task and sums tasks. The published code has no zero-denominator guard on that division. The portable block gathers observed labels first and skips empty tasks. These are different regularization recipes from the original TensorFlow loop. [Task mixture](https://github.com/lemeln/nam/blob/3c5c5bbf86d6343d59743160d6a321c9f6f4dc40/nam/models/featurenn.py#L59-L111) · [Task reductions](https://github.com/lemeln/nam/blob/3c5c5bbf86d6343d59743160d6a321c9f6f4dc40/nam/trainer/losses.py#L8-L61)

Figure 7 uses the same machinery to generate coefficients for another prediction. A single-output NAM produces a baseline mortality score from context. A multi-output NAM produces one signed coefficient per recorded treatment. The coefficients are multiplied by the treatment vector and summed into the baseline. The following reconstruction uses **signed changes to the mortality logit**. A plotted *reduction* in log odds uses the opposite sign. The observed outcome supplies supervision for the combined prediction; there are no observed labels for individual benefits in this reconstruction.

Inputs: $X$ holds pretreatment context, $D$ is a row-aligned $B\times T$ array of exposure indicators in fixed treatment order, $y$ holds observed outcomes, and the two context models own disjoint parameters. This describes the forward/backward composition in Figure 7 with a portable loss; the paper does not supply the fit's full configuration.

```text
context_score(X, D, training):
    baseline, _ = baseline_NAM.forward(X, training)
    coeff, _ = coefficient_NAM.multi(X, training)    # raw signed logits; no sigmoid here
    return baseline + row_sum(D * coeff)

context_update(X, D, y):
    z = context_score(X, D, true)
    advance(both models' parameters, mean(BCE(z,y)))

context_predict(X, D):
    return sigmoid(context_score(X, D, false))
```

With baseline 1, coefficients $(-0.7,0.4)$ and exposure $(1,0)$, the logit is 0.3, so the predicted probability is about 0.574. The second coefficient receives zero direct data gradient from this example, although shared representations can still change. Since treatment indicators multiply context-dependent coefficients, this composite predictor has treatment–context interactions. The paper fitted observed outcomes for more than 3,000 patients. Separating treatment effects from who received treatment requires an identification strategy beyond this supervised objective. The example establishes a differentiable composition, not the expected effect of an intervention. [Section 4.1 and Figure 7](https://proceedings.neurips.cc/paper_files/paper/2021/file/251bd0442dfcc53b5a761e050f8022b8-Paper.pdf#page=6)

## What the experiments discriminate

| Question | Observed result | What to compare before transferring it |
|---|---|---|
| Can the subnet fit abrupt local variation? | Figure 2 tests 100 evenly spaced inputs, each with 100 Bernoulli draws at a separately sampled probability. At 10,000 epochs, a 1,024-unit capped ExU net follows the empirical log odds better than the equally wide standard ReLU net. Figure A.3 gives a deeper ReLU comparison. Section 2 footnotes that the stated difficulty did not occur with full-batch descent. | This deliberately tests training fit. Match width, gradient-update count and sampling. Vary log parameterization, initialization and cap separately. Check train error at the actual support, held-out performance on a real task and the stability of apparent jumps. |
| Are the neural curves competitive on ordinary tabular tasks? | Five-fold Table 1 gives NAM vs. explainable boosting machine (EBM) as $0.830\pm0.008$ vs. $0.835\pm0.007$ on MIMIC-II, and $0.980\pm0.002$ vs. $0.976\pm0.009$ on credit fraud. Root mean squared errors are $0.562\pm0.007$ vs. $0.557\pm0.009$ for California housing and $3.490\pm0.081$ vs. $3.512\pm0.095$ for FICO. Lower regression error is better. The unrestricted dense network reached $0.492\pm0.009$ on housing. | The signs depend on the task. The full network also changes capacity and optimization. Use the same folds, test rows, features and tuning opportunity for a linear model, a spline or tree additive model, separate ExU/ReLU NAMs and an interaction-capable model. Compare single fits and matched-size ensembles or measured resource budgets. |
| Do sharper curves buy predictive performance? | Figure 4 shows visibly sharper MIMIC-II ExU curves, yet its caption reports approximately 0.829 for either architecture and 0.830 for their ensemble. Figure 3 illustrates within-network dropout. The blue member lines in Figures 4 and 10 instead describe variation among fitted models. | Report the number of supporting rows near each jump, missing-value codes, sensitivity to preprocessing, and how well the competing fits agree on held-out predictions. A density overlay and a bundle of member curves do not give a confidence interval. |
| Does sharing help related tasks? | Table 2 reports mean squared error $1.083\to0.712$, averaged over six synthetic tasks and 20 trials, with 2,500 training and 10,000 test examples reported. Shared first and second feature functions and two basis functions for the third were built into the generator. Six subnets per field were used; Appendix A.8.2 also tried multiple subnets per field for separate-task models. On COMPAS, Table 3 gives combined ROC area $0.737\pm0.010\to0.739\pm0.010$ with gender-specific outputs. | The synthetic result supports sharing where the generator supplies shared structure. Check independent-task and pooled fits at equal total supervision, matched per-task capacity and tuning budgets. Report each task separately and weigh data scarcity, negative transfer and group sizes. The small observational difference on COMPAS establishes little about general gains or fairness. |

Appendix A.5 describes outer held-out folds of 20% with repeated 70% training and 10% validation assignments, 20 NAM or dense-network fits per outer fold and 100 EBM fits. NAM hyperparameters were tuned by Bayesian optimization using one train/validation split per fold; the 20 repeated fits supplied the ensemble predictions. The authors used settings from prior work for EBM. Table 1's dispersions are standard deviations across five folds. Section 3 and Appendix A.5 name **area under the precision–recall curve** for the binary tasks. The 2021 released trainer explicitly selects checkpoints by the **area under the receiver operating characteristic curve (ROC area)** on validation, and its example entry point does not compute the held-out table. Table 3 explicitly names ROC area. The Table 1 score values alone do not identify which routine produced them. For a replication, save each held-out prediction with its row ID, define the positive class and integration convention, and compute and name both measures on the same rows. [Paper, Table 1 and Section 3](https://proceedings.neurips.cc/paper_files/paper/2021/file/251bd0442dfcc53b5a761e050f8022b8-Paper.pdf#page=5) · [Appendix A.5–A.6](https://proceedings.neurips.cc/paper_files/paper/2021/file/251bd0442dfcc53b5a761e050f8022b8-Supplemental.pdf#page=5) · [2021 validation code](https://github.com/google-research/google-research/blob/64f4804c078f5e3f48b8289ae3b8a23a40a034e9/neural_additive_models/graph_builder.py#L377-L398)

## Add one nonlinear curve to an existing linear predictor

Suppose a deployed linear or logistic regression already uses numeric columns with a frozen scaling rule. One column shows a reproducible local prediction error in training or validation. Keep the old predictor and add one scalar residual curve on that transformed column. This proposal uses NAM's feature-local parameterization and preserves the host's predictions before fitting. It does not reuse paper weights. Choose the field from development data and preserve an untouched comparison set.

Inputs: a frozen host with intercept $b$, slopes $a$, a fixed transform and a direct raw-score output $z_0=b+Xa$. Field $j$ is available at inference. $H$ independently initialized capped ExUs have centers/log slopes as above; the new readout $v$ is exactly zero. `predict` below uses a binary sigmoid or the identity as appropriate. No dropout or penalties are used in the first-update equivalence check.

```text
attach(host, j, H):
    freeze host coefficients, intercept, transform and other state
    c[1:H], w[1:H] = independent draws as in the ExU initialization
    v[1:H] = 0
    opt = fresh Adam over (v, w, c)              # no host moments, no weight decay
    return host, j, v, w, c, opt

residual_score(raw):
    X = host.transform(raw)
    U = clip((X[:, j:j+1] - c) * exp(w), 0, 1)
    return host.raw_score_from_transformed(X) + U @ v

update_residual(raw, y):
    z = residual_score(raw)
    loss = mean(BCE(z,y)) if binary else mean((z-y)^2)
    take one Adam step on (v, w, c) using gradients of loss

predict(raw):
    z = residual_score(raw)
    return sigmoid(z) if binary else z
```

With one example, old logit zero, $y=1$ and hidden response $U=0.5$, the initial prediction is 0.5 and the data gradient on $v$ is $-0.25$. Gradients on $w,c$ are zero on that step because $v=0$. The update moves $v$ positive; an interior ramp can then learn its location and width on a later batch. If every new unit is inactive or the residual errors cancel in every readout gradient, there is no first movement. Distinct hidden responses allow the readout weights to separate. Zeroing both the hidden activations and readout would remove this opportunity. For plots, combine $a_j x_j$ with the learned residual, retain the other linear terms and apply the same centering/export rules. Predictions and the reference constants should be checked again after training.

One budgeted trial for an already scaled column uses widths 32 and 128, peak Adam rates 0.001 and 0.01, a constant rate, no warmup, natural-frequency minibatches of at most 256 rows and at most 2,000 updates per trial. Evaluate every 100 updates on validation log loss or regression error and keep the earliest best checkpoint. These are four proposed settings to test, not historical optima. Start with the same training examples, updates and evaluation cadence for a standard ReLU residual and an affine residual; include the untouched host. A fresh additive model using the same data tests whether retaining the host is a useful constraint. Compare conversion equality first, performance under the fixed recipe second, and then give viable alternatives equal additional wall time for tuning. If the curve memorizes poorly supported values, tune width or the deterministic output penalty. If all units saturate near the same end, inspect the scaling and ramp occupancy before changing the learning rate. Count the validation passes and measure held-out accuracy, calibration and per-request latency. A failed four-trial search cannot distinguish a genuinely additive limitation from insufficient data, a badly placed basis or a poorly scaled update.

For $B$ rows, one shallow member uses about $3\sum_k H_k+1$ trainable scalars (slope, center, readout and intercept). Its forward work grows as $B\sum_k H_k$. Dense extra layers add the products of neighboring widths per field. An output penalty needs another differentiable pass through the feature nets and its backward work when enabled. Training also needs gradient storage, two Adam moments per trainable scalar and intermediate activations. Multiply model storage and inference work by the number of ensemble members unless an exact precomputed lookup applies. Re-center once per stored model and reference sample; keep the schema, transforms, constants and bias with the weights. The residual proposal adds $3H$ parameters and one field evaluation; frozen host features and intercept still contribute to every prediction.

Two different limitations call for different changes. For many scalar fields with similar response shapes, the later Neural Basis Model learns one scalar-input network with several outputs and feature-specific mixing weights. This can reduce parameter storage but imposes common basis shapes; compare with private curves at matched accuracy, latency and tuning cost. An interaction such as exclusive-or on independent binary inputs cannot be captured by any additive binary score with one threshold: the diagonal/off-diagonal ordering requires the effect of flipping one input to switch signs. A wider ExU bank or a shared univariate basis cannot supply that dependence. A validated pairwise term would change the model class and the explanation would need a two-dimensional surface. Conversely, feeding arbitrary image pixels or contextual embeddings as “interpretable features” gives exact contributions only for those coordinates. Use raw-field or concept explanations only when the deployed input representation actually preserves those meanings. [Later basis-sharing model, Sections 3.2–3.3](https://papers.nips.cc/paper_files/paper/2022/file/37da88965c016dca016514df0e420c72-Paper-Conference.pdf#page=3)

## Sources and review scope

The numerical examples are hand calculations. The reconstruction uses the supplied proceedings version, its separately published appendix, two dated snapshots of the original implementation and the linked coauthor multitask release. The reported scores belong to the source experiments. Document review covers the reconstruction and its limits; training, benchmark replication, calibration and effects in a deployment remain unmeasured here. Source and figure record
