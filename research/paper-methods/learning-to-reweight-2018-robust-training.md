# Learning to reweight examples for robust training

## When this method is worth trying

A high-loss example could be a rare class the model needs to learn or a mislabeled example that would lead it astray. Ren, Zeng, Yang and Urtasun ask a more useful question. **If we took a small training step on this example, would a trusted set get easier to predict?** Every iteration, give more weight to the training examples with the strongest positive answers. Train the ordinary classifier once with those weights. Discard them before the next iteration.

Try this when you have many questionable labels and a smaller set with reliable labels that represents the performance you want. Count the trusted set as **training supervision**. Keep separate data for choosing a model and estimating its final performance. Under uniform label replacement in the paper's ten-class image experiment, random weights followed by clean fine-tuning came within 0.37 percentage points of the reported method. Include that control when deciding whether repeated access to trusted data justifies the cost. With no credible target sample, this procedure cannot tell you which bias to correct.

This study covers the supplied [2018 International Conference on Machine Learning paper](https://proceedings.mlr.press/v80/ren18a/ren18a.pdf), a [later appendix](https://arxiv.org/pdf/1803.09050v3#page=11) and the [March 2019 author release](https://github.com/uber-research/learning-to-reweight-examples/tree/0b616c99ecf8a1c99925322167694272a966ed00). The proposed transfers and hand calculations have no measured performance here.

## What the method learns

The ideal problem in Equations 1–2 chooses nonnegative training weights by evaluating the classifier **after fitting it** with those weights. Solving that problem repeatedly would be expensive. The proposed approximation asks about one temporary step at the current parameters. The persistent learning occurs in the classifier. There is no table of historical scores, separate network predicting weights or extra module at inference.

Three related operations help locate the contribution.

- [Koh and Liang, Sections 2–3](https://proceedings.mlr.press/v70/koh17a/koh17a.pdf) perturb the contribution of one example near a fitted solution. Their local derivative of a target loss includes the inverse matrix of second derivatives of the training objective between two gradients. Ren et al. differentiate a single plain gradient step. The resulting dot product measures a different quantity, so use it to choose an update, not to estimate the result of removing a record and retraining.
- [Model-Agnostic Meta-Learning, Algorithm 1](https://proceedings.mlr.press/v70/finn17a/finn17a.pdf) adapts parameters on a task and uses a subsequent loss to improve the shared initialization across tasks. Ren et al. keep differentiation through an update but vary temporary example coefficients. They reset those coefficients even for an example seen on two consecutive steps.
- The later [Meta-Weight-Net, Section 2.2](https://arxiv.org/pdf/1902.07379#page=4) uses clean feedback to update a persistent function of training loss. It can share information across visits. At fixed function parameters, two equal losses receive equal outputs. Here two equal losses can receive completely different weights because their gradients disagree.

The paper inherits ordinary supervised models, prediction losses, sampling and the final optimizer. Its distinctive operation joins the temporary step, clean feedback, rectification, normalization and one real update. The dense-layer formula and automatic differentiation compute the same signal under the conditions below. LeNet and residual networks serve as experimental hosts. Reconstructing every inherited convolution or the unpublished historical run environment is outside the claim.

### Why the temporary update can equal zero

Let $B$ contain $n$ ordered training occurrences and $A$ contain $m$ trusted occurrences. At the current model parameters $\theta$, write $f_i$ for training row $i$'s loss and $G_A$ for the mean trusted loss. Freeze the inputs, random draws and starting model buffers during this calculation. Put $g_i=\nabla_\theta f_i(\theta)$ and $h=\nabla_\theta G_A(\theta)$. For a positive virtual step size $a$, make one differentiable coefficient $\epsilon_i$ per training occurrence.

$$
\widehat\theta(\epsilon)=\theta-a\sum_{i=1}^n\epsilon_i g_i,\qquad
s_i=-\left.\frac{\partial G_A(\widehat\theta(\epsilon))}{\partial\epsilon_i}\right|_{\epsilon=0}
=a\,h^\top g_i .
$$

At [zero perturbation](https://github.com/uber-research/learning-to-reweight-examples/issues/3#issuecomment-663550850) the temporary model has the current parameter values. The derivative of its parameters with respect to coefficient $i$ is still $-a g_i$. Replacing the temporary step with an assignment of the original parameters breaks that connection. An equivalent shortcut contracts the derivative of the temporary training gradient with the trusted gradient directly. This computes all scores without explicitly storing one parameter vector per example.

For $r_i=\max(0,s_i)$ and $D=\sum_i r_i$, set $w_i=r_i/D$ when $D>0$ and $w_i=0$ otherwise. Use $\sum_i w_i f_i$ as the real data objective. A second division by $n$ shrinks this gradient. A fixed positive multiplier on every score, including the paper's meta step size $\eta$, cancels in exact arithmetic. This explains using $a=1$ for scoring. The **real** learning rate still controls progress. A positive floor, a nonzero initial perturbation, a virtual optimizer with history or numerical underflow can change the answer.

When the real and scored gradients coincide and $D>0$, the dot product of the real data gradient with $h$ is $\sum_i [h^\top g_i]_+^2/\sum_i[h^\top g_i]_+>0$, where $[x]_+=\max(x,0)$. This is a local descent direction for the sampled objective after negating the gradient. Its magnitude depends on gradient lengths as well as angles. Clipping each pairwise contribution before averaging, normalizing vectors to unit length or using only the hardest examples changes the rule.

### What Figure 1 and Equation 12 add

In [Figure 1 and Algorithm 1](https://proceedings.mlr.press/v80/ren18a/ren18a.pdf#page=4), the black paths carry a noisy forward pass, its gradient and the temporary parameters to the clean forward pass. The dashed red path goes back from the clean loss through the noisy gradient computation to obtain example scores. The final weighted training backward pass and optimizer step appear in lines 12–14 of the algorithm. Treat the selected weights as constants there. Differentiating through their selection again would add terms involving $f_i\nabla_\theta w_i$.

For a dense layer with input column $x$ and derivative $d$ with respect to its preactivation, the matrix gradient is $x d^\top$ in the paper's orientation. Its elementwise inner product with another such matrix is $(x^\top x')(d^\top d')$. Append a constant one to $x$ for a trainable bias. Sum over trainable layers and average over trusted rows **before** rectification. Count a shared parameter once with its accumulated gradient. When a convolutional kernel is reused across locations, the inner product of sums contains cross-location terms. Multiplying only matching positions drops terms. A batch-dependent normalization also makes each row's derivative depend on its neighbors. The full gradient calculation below handles these dependencies. The output-layer shortcut assumes that its weights and bias are used only by that affine layer.

## Build a training run

The following procedures are a portable reconstruction of Equations 5–12 and Algorithm 1. They also specify comparisons, transfer choices and failure handling. The published code differences follow the procedures. All calculations use one logical batch per stream. A division across workers must reproduce that batch's moments, trusted gradient and denominator to preserve this calculation.

### 1. Assign roles and, if needed, simulate corruption

Pick the unit that must generalize, such as a person, a product or a source image. Bind all its views and duplicate records before assigning roles. When predicting the future, require fitting labels to be available at the training cutoff and preserve the comparison and test periods. In this reconstruction, each trusted row is reserved for scoring or a named clean-data control. Section 3.1 permits also putting it in the training pool, a consequential difference for the theory. The [author's clarification](https://github.com/uber-research/learning-to-reweight-examples/issues/1#issuecomment-496070483) and the released experiments support drawing the trusted set from the training data. The release separates the two resulting pools.

**Inputs.** Each original has a unique key, group, input and, when available, a label in $0,\ldots,K-1$, with $K\ge2$. The preassigned group map uses `B` for ordinary training, `A` for trusted supervision, `V` for independent selection and `E` for final evaluation. Labels for `E` remain sealed. Supplied rows use `observed`. Synthetic runs start with correct labels, a fraction $0\le q\le1$, a known background class `b` when required and a private random stream. `Draw(S,k)` returns an ordered uniform sample of $k$ distinct elements, requiring $0\le k\le |S|$. `UniformInt(l,u)` includes both integer endpoints. Operations on rows preserve their original keys.

```text
Prepare(rows, role, mode, q, b):
    require unique keys and exactly one valid role per group
    B, A, V, E = partition copies of rows by role[group]
    require all four sets nonempty and usable labels on B, A, V
    require trusted labels on A, reliable labels on V and a documented target
    require mode in {observed, uniform_other, background}
    if mode != observed:
        require 0 <= q <= 1
        if mode == background: require 0 <= b < K and integer b
        for i in Draw(positions(B), floor(q * size(B))):
            old = B[i].y
            if mode == uniform_other:
                k = UniformInt(0, K - 2)
                B[i].y = k + integer(k >= old)
            else:
                B[i].y = b
    return B, A, V, inputs_and_keys(E)
```

With three classes and old label 1, the two uniform draws map to labels 0 and 2. Background replacement with $b=1$ leaves that row unchanged. Consequently, a fraction *selected for replacement* and a fraction *actually mislabeled* need separate counts. Keep original labels and any simulated corruption flags outside the fitting interface. The control here corrupts only `B`. The paper also corrupted a monitoring split.

### 2. Compute the scores

**Inputs.** A host classifier consists of a feature extractor and a trainable affine output layer. `Forward(P,U,X,mode,key)` is the ordinary functional host forward pass with parameters `P`, immutable buffers `U`, ordered inputs `X` and a fixed random key. It returns features $H$ of shape $r\times d$ for $r$ rows, logits $Z=HW+\mathbf{1}b^\top$ and candidate buffers. `train` uses training transformations, dropout and batch statistics where configured. Each batch normalization layer uses its own batch and spatial moments per channel and proposes running statistics $\rho U+(1-\rho)U_{\mathrm{batch}}$ with population variance. `eval` uses its stored moments and deterministic inputs with dropout off. Bufferless models return empty buffers. `P` includes every trainable tensor exactly once. Here both the extractor and output layer can train. The host supplies its parameter-sharing map. For the shortcut, require an independently trainable affine matrix and bias with no shared use, so that $H$ is independent of these variables.

**Primitives.** For $K$ logits, `Loss(Z,y)` returns a vector of stable cross-entropies, one per row, and `Residual(Z,y)` returns row softmax minus one-hot labels. With a single binary logit use the equivalent logits $(0,z)$ for loss and probabilities, and only the trainable column $\operatorname{sigmoid}(z)-y$ for the residual. `Grad(L,P,graph)` differentiates a scalar with respect to the specified variables without accumulating optimizer gradients. `graph=true` keeps the derivative differentiable. Retain the training graph until the real gradient has been computed. `Dot` sums over every matching tensor element. `Stop` removes gradient paths. `Check` rejects any nonfinite entry, invalid variance or incompatible shape before further use. Check numerical primitive results throughout, including loss values, even when a later coefficient could mask them.

**Variables.** `L,H,Z` come from the current training forward pass on `X`, a batch of labeled rows. `Y` contains the ordered trusted batch. `c` is a fixed nonnegative vector of trusted masses with sum one. `train_key` and `clean_key` are independent. `virtual` and `product` score all trainable parameters. `head` scores only the last affine layer. `d` is the feature width and `k` is the logit width.

```text
Scores(P, U, X, L, H, Z, Y, c, clean_key, route):
    require route in {virtual, product, head}
    if route == head:
        require independent trainable W and b used only in the final affine map
    if route != head:
        e = differentiable_zeros(size(X))
        u = Grad(Dot(e, L), P, graph=true)
        Check(u)
    Q = P
    if route == virtual:
        Q = P - u
    Check(Q)
    J, R, ignored = Forward(Q, U, Y.inputs, train, clean_key)
    Check(J, R, ignored)
    if route == head:
        D = Residual(Stop(Z), X.labels)
        F = Residual(Stop(R), Y.labels)
        M = zeros(d + 1, k)
        for j in positions(Y):
            M = M + c[j] * outer(append(Stop(J[j]), 1), F[j])
        Check(D, F, M)
        for i in positions(X):
            s[i] = Dot(append(Stop(H[i]), 1) @ M, D[i])
    else:
        G = Dot(c, Loss(R, Y.labels))
        Check(G)
        if route == virtual:
            s = -Grad(G, e, graph=false)
        else:
            h = Stop(Grad(G, P, graph=false))
            Check(h)
            s = Grad(Dot(u, h), e, graph=false)
    Check(s)
    return Stop(s)

Normalize(s):
    Check(s)
    r = maximum(s, 0) elementwise
    mass = sum(r)
    Check(mass)
    if mass == 0: return zeros_like(r)
    w = r / mass
    Check(w)
    return Stop(w)
```

For two training derivatives $(2,0)$ and $(-1,2)$ and two equally weighted trusted derivatives $(1,1)$ and $(1,-1)$, the trusted mean is $(1,0)$. The temporary parameters change by zero. The derivatives of the trusted loss with respect to the coefficients are $(-2,1)$. The product route gives scores $(2,-1)$ directly. Both yield weights $(1,0)$. Rectifying each pair first would instead give scores $(2,0.5)$ and weights $(0.8,0.2)$. The real update would acquire a spurious second component.

The head route aggregates trusted output gradients into one small matrix. For one binary trusted row with feature 2 and residual $0.5$, the matrix column is $(1,0.5)$. Training features 1 and $-1$, each with residual $0.5$, score $0.75$ and $-0.25$. Only the first row contributes directly to the data loss. Dropping the bias would change both scores. Hidden-layer contributions can even reverse their signs. This is an exact shortcut for the independent output parameters of that host under the same draws. If a weight also builds the features, the formula omits that path. For example, a tied scalar $z=(Wx)W+b$ has derivative $2Wx$ with respect to $W$, while holding the feature fixed gives only $Wx$. Using those weights to update the entire network is a proposed approximation.

### 3. Make exactly one persistent update

**Inputs.** A fixed configuration selects `ordinary`, `random`, `trusted_only`, `ordinary_then_clean`, `random_then_clean` or one of the three routes in `Scores`. It specifies $T>0$ base steps, $F>0$ extra steps only for a two-stage control and $F=0$ otherwise. Require $1\le n\le |B|$, $1\le m\le |A|$, $0\le\mu<1$ for momentum, $\lambda\ge0$ for the penalty and a finite positive real rate `rate[t]` for every step, numbered from one. `penalized` always refers to the current copy of the selected trainable matrices and filters subject to decay. `mean` draws $m$ trusted rows. The optional `target` assigns strictly positive class masses $\pi$ summing to one and requires all classes represented in `A`. This second objective applies only to scoring. `Normal(n)` draws $n$ independent standard normal values.

**State.** Start from a valid classifier checkpoint `P0,U0`, or the host's seeded initialization with distinct random filters, zero biases, zero running means and unit running variances. Set velocity `v` to zero and completed steps `t` to zero. `rng` holds independent streams for ordinary sampling, trusted sampling, each forward key and random weights. All random primitives advance their respective stream in a private candidate state. `Commit` atomically publishes a detached copy including all stream positions, step, configuration and dataset identity. On any failed prerequisite or numerical check, abort the run, discard candidate changes and retain the last committed state. Restoration requires the exact same configuration, data identities and all state fields. `Copy` creates fresh differentiable parameter leaves, with no prior computation history.

```text
Step(state, B, A, config):
    P, U, v, t, rng = Copy(state)
    Check(P, U, v)
    require 0 <= t < T + F
    if policy == head: require independent trainable W and b used only in the final affine map
    clean_phase = (policy == trusted_only or t >= T)
    if t == T and F > 0:
        v = zeros_like(v)
    if clean_phase:
        X = Draw(A, m)
    else:
        X = Draw(B, n)
    H, Z, U_next = Forward(P, U, X.inputs, train, next(train_key))
    Check(H, Z, U_next)
    L = Loss(Z, X.labels)
    Check(L)
    if clean_phase or policy in {ordinary, ordinary_then_clean}:
        w = ones(size(X)) / size(X)
    else if policy in {random, random_then_clean}:
        w = Normalize(Normal(n))
    else:
        if objective == mean:
            Y = Draw(A, m)
            c = ones(m) / m
        else:
            require objective == target and valid class masses
            Y = A in original key order
            N = counts_by_class(Y.labels)
            require N[k] > 0 for every class k
            for j in positions(Y):
                c[j] = pi[Y[j].y] / N[Y[j].y]
        Check(c)
        s = Scores(P, U, X, L, H, Z, Y, c, next(clean_key), policy)
        w = Normalize(s)
    Check(w)
    data_loss = Dot(Stop(w), L)
    penalty = (lambda / 2) * sum(Dot(p, p) for p in penalized)
    Check(data_loss, penalty, data_loss + penalty)
    g = Grad(data_loss + penalty, P, graph=false)
    Check(g)
    v_next = mu * v + g
    Check(v_next)
    P_next = P - rate[t + 1] * v_next
    Check(P_next, U_next)
    return Commit(P_next, U_next, v_next, t + 1, rng, config, dataset_identity)
```

For the two-gradient example above, starting at $(1,1)$ with zero velocity, rate $0.1$ and no penalty gives $(0.8,1)$ and velocity $(2,0)$. On a second batch with scores $(-2,0)$, both coefficients are zero. With $\mu=0.9$ the next velocity is $(1.8,0)$ and parameters become $(0.62,1)$. The training buffers and step also advance. Skipping the entire step would keep $(0.8,1)$ and old buffers. A zero-weight row can still affect another row through batch statistics. Deleting it before the forward pass is a different algorithm.

Use stable floating-point reductions for both differentiations and the score sum. Remove mixed-precision loss scaling before forming the products. If underflow is suspected, recompute the same uncommitted attempt at higher precision with the same draws. Treat any unrepresentable result as a failed run. Do not silently turn a bad gradient into a zero vector. A run interrupted between scoring and committing resumes from the prior state and replays the whole step.

### 4. Select a fitted classifier and predict

**Inputs.** `Candidates` is an ordered finite list of valid configurations with fixed seeds. Use the same initial host for matched comparisons. `Prepare` runs once. `Start` constructs the initial state defined above separately for each configuration. `V` contains reliable labels. The example selection metric is mean accuracy for equal value per row or class-weighted accuracy for fixed target masses $\pi$, chosen before fitting. Every class needs support in `V` for the latter. `Predict` accepts a sequence of unique keys and inputs without labels. Binary scores use logits $(0,z)$. `Softmax` subtracts the row maximum first. Invalid candidate runs yield no predictions for selection.

```text
Predict(P, U, rows):
    Check(P, U)
    out = empty ordered list
    for batch in consecutive nonempty chunks(rows):
        H, Z, ignored = Forward(P, U, batch.inputs, eval, no_key)
        Check(H, Z, ignored)
        if one logit per row: Z = columns(zeros(size(batch)), Z)
        prob = Softmax(Z, axis=classes)
        Check(prob)
        for i in positions(batch):
            label = smallest class index attaining max(Z[i])
            append (batch[i].key, prob[i], label) to out
    return out

SelectAndPredict(rows, role, mode, q, b, Candidates):
    B, A, V, E = Prepare(rows, role, mode, q, b)
    best = none
    for config in Candidates in declared order:
        on any candidate failure: record failure and continue with next config
        state = Start(P0, U0, config, dataset_identity)
        while state.t < config.T + config.F:
            state = Step(state, B, A, config)
        out = Predict(state.P, state.U, inputs_and_keys(V))
        for row in V:
            hit[row.key] = integer(out.by_key(row.key).label == row.y)
        if metric == accuracy:
            value = mean(hit over all V keys)
        else:
            require valid pi and every class in V
            value = sum(pi[k] * mean(hit over V keys of class k) for k in classes)
        Check(value)
        if best == none or value > best.value:
            best = detached_copy(value, state.P, state.U, config)
    require best != none
    return best, Predict(best.P, best.U, E)
```

A failed candidate exits its loop, records the failure and contributes no score. If the validation comparison ties, the earlier candidate stays. For binary evaluation logits $0$ and $2$ on keys 17 and 4 in that order, the predictions remain attached to those keys and are classes 0 and 1. A partial final chunk counts once per example. No trusted example, coefficient, shadow model or optimizer state is needed to deploy the winning classifier. Only after selection should an evaluator join the sealed outcomes by key.

## What changes when reproducing the release

The [public code](https://github.com/uber-research/learning-to-reweight-examples/tree/0b616c99ecf8a1c99925322167694272a966ed00) is valuable for resolving ambiguity. It postdates publication. The following differences affect either the update or the interpretation of an experiment.

### Which examples supply information

- The paper's modified National Institute of Standards and Technology digit experiment (MNIST) selects 5,000 examples of 4 and 9 with 9 dominant. The [digit split](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/mnist/mnist_train.py#L144-L244) shuffles within class, reserves five examples of each for trusted feedback, then takes the remaining training allocation. It uses a balanced 500-example test by default. At a nominal 99.5 percent majority, the intended allocation of 25 fours and 4,975 nines leaves 20 and 4,970 respectively for ordinary training. Ratios after reservation differ. The code displays test accuracy during fitting. No selection based on those displays is established. Keep the test sealed in a new comparison.
- For the Canadian Institute for Advanced Research image sets (CIFAR-10 and CIFAR-100), Section 4.2 describes 1,000 clean examples under uniform noise or ten per class under background noise, plus a 5,000-example monitoring set corrupted with the same noise type. The [released generator](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/cifar/generate_noisy_cifar_data.py#L206-L387) separates the monitor from 50,000, reserves a random trusted **total** from the remainder and corrupts ordinary training rows. Both drivers default to 100 trusted examples and batch sizes 100 for both streams. A random total of 100 gives no ten-per-class guarantee, even for ten classes. Set class quotas explicitly when replicating that condition. Keep original identifiers before serialization, since the release writes local positions.
- The released uniform generator floors draws from $[0,K-1)$ without skipping the old label. Under the intended interval this permits unchanged labels and omits class $K-1$ as a destination. Its noise mask marks selected rows even when the label survives. The background path makes one such draw and marks unchanged rows clean. For perfectly balanced classes the expected changed fraction under either replacement scheme is $q(1-1/K)$ ignoring rounding, whereas `uniform_other` changes every selected label. Measure the realized transition counts. Never infer identical data from two reported 40 percent settings.
- The [driver](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/cifar/cifar_train.py#L570-L663) uses `train_clean` for feedback. It evaluates both clean and corrupted versions of the same monitor pool, distinct from the trusted and test sets. They are paired views. Figure 7 does not settle which one was plotted. Both training streams undergo random cropping back to $32\times32$ after padding to $36\times36$, horizontal flipping and scaling to $[-1,1]$. Evaluation omits random transformations. The public shuffle queues do not certify one visit per trusted image per step even when batch size equals pool size.

### Which gradients and state change

The [digit scorer](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/mnist/reweight.py#L117-L154) explicitly subtracts a unit virtual gradient. Its [caller](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/mnist/mnist_train.py#L313-L395) fetches the weights as values and feeds them to a separate optimizer call. The [CIFAR scorer](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/models/reweight_model.py#L38-L97) defaults to a positive gradient product at the original parameters. Its optional `legacy` path instead subtracts a unit gradient. The default floor is zero. The code adds one to a zero denominator and explicitly stops gradients through the weights.

For the **random control**, the portable procedure uses the same zero-mass guard as the [digit routine](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/mnist/reweight.py#L103-L114). The [uniform](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/cifar/cifar_train.py#L268-L271) and [background](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/cifar/cifar_train_background.py#L278-L281) image drivers divide by the clipped sum directly. All nonpositive Gaussian draws give an undefined quotient there. This difference applies to the random comparison only.

There is a material caveat to the equivalence of these two scoring constructions. The [assigned model cost](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/models/assigned_weights_resnet_model.py#L150-L169) adds the [collection of regularization losses](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/models/cnn/cnn_model.py#L162-L175) on both streams. Write that penalty as $R(\theta)$. In the default product, differentiating the noisy gradient with respect to $\epsilon_i$ removes its additive penalty derivative. The clean gradient supplied to that product can still be $\nabla(G_A+R)$, where the collection depends on the scored parameters. An explicit subtraction of the *whole* noisy gradient instead probes at $\theta-\nabla R$ at zero. The collection refers to graph variables, so a substituted tensor need not even redirect the clean penalty. Disable penalties on both probes for an equivalence check. The portable procedures penalize only the real update.

In the release, [assigned normalization](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/models/assigned_weights_resnet_model.py#L72-L87) takes separate current moments with a learned offset, no scale and stabilizer 0.001. The [ordinary module](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/models/cnn/resnet_module.py#L194-L206) uses the fused library operation. TensorFlow 1.10 [defaults](https://github.com/tensorflow/tensorflow/blob/v1.10.0/tensorflow/contrib/layers/python/layers/layers.py#L429-L440) include decay 0.999, scale off and stabilizer 0.001. The [real step](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/models/weighted_resnet_model.py#L68-L108) fetches optimizer and normalization updates. Its displayed mean cross-entropy differs from the minimized weighted sum plus penalty. The [driver](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/cifar/cifar_train.py#L265-L290) reuses the already transformed noisy arrays, but evaluates another training graph. Its dropout masks can differ. The portable version retains the same training graph and commits its running statistics once. Matching the release instead requires budgeting another training forward pass and checking actual random draws and variance conventions.

## What the evidence supports

### Published configurations and important controls

The [digit experiment](https://proceedings.mlr.press/v80/ren18a/ren18a.pdf#page=5) reports LeNet, stochastic gradient descent, learning rate 0.001, batches of 100 and 8,000 steps. Figure 2 averages ten random splits. Test error grows more slowly for reweighting than for the unweighted, random, inverse-frequency, resampling and hard-mining comparisons as the majority share approaches 99.5 percent. Its scale suggests about 3–4 percent error there versus about 18 percent for unweighted training. The meaning of those error bars is unspecified.

The release's [LeNet variant](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/mnist/reweight.py#L50-L100) uses three $5\times5$ convolutions with 16, 32 and 64 channels, same-padding pooling with stride two, 100 hidden units and a single output logit. [Its configurations](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/mnist/mnist_train.py#L75-L141) give the method 4,000 steps and other listed policies 8,000. The real optimizer uses momentum 0.9 and binds the constant 0.001. Feeding a half-rate placeholder after halfway leaves that optimizer unchanged. Two comparison details also matter. The inverse-frequency branch assigns opposite class proportions without a unit-sum reduction. The hard-mining branch uses batches of 500 and masks a loss that `get_model` has already averaged. It cannot rank majority examples by their individual losses. A fair local check needs unreduced losses, fixed tie handling and a matched update budget. These differences prevent reading the public commands as exact reproductions of Figure 2.

For CIFAR under nominal 40 percent noise, [Tables 1–2](https://proceedings.mlr.press/v80/ren18a/ren18a.pdf#page=6) report test accuracy in percent. The authors describe means over five splits with 95 percent confidence intervals. The last column below compares another method that also used the trusted images. Fine-tuning adds 5,000 clean steps.

| Noise and dataset | Ordinary | Random weights | Reweighting | Clean-data comparison |
|---|---:|---:|---:|---|
| Uniform, CIFAR-10 | $67.97\pm0.62$ | $86.06\pm0.32$ | $86.92\pm0.19$ | Random then fine-tune $86.55\pm0.24$ |
| Uniform, CIFAR-100 | $50.66\pm0.24$ | $58.01\pm0.37$ | $61.34\pm2.06$ | Random then fine-tune $58.54\pm0.52$ |
| Background, CIFAR-10 | $59.54\pm2.16$ | $69.51\pm1.36$ | $86.73\pm0.48$ | Oracle class weighting then fine-tune $85.98\pm0.47$ |
| Background, CIFAR-100 | $37.82\pm0.69$ | $36.56\pm0.44$ | $59.30\pm0.60$ | Confusion-initialized transition model, early stop and fine-tune $55.75\pm1.26$ |

Uniform noise uses a wide residual network of depth 28 and width multiplier 10 with dropout 0.3. Background noise uses a 32-layer residual network. Both start at rate 0.1, momentum 0.9 and batch size 100. The ordinary 32-layer schedule runs 80,000 steps with tenfold rate drops at 40,000 and 60,000. The wide and early-stopped 32-layer schedules run 60,000 steps with drops at 40,000 and 50,000. The released [wide](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/cifar/configs/cifar-wide-resnet-28-10.prototxt) and [32-layer](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/cifar/configs/cifar-resnet-32.prototxt) configurations specify a $2\times10^{-4}$ coefficient on half the sum of squared penalized weights. The [scheduler](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/utils/learn_rate_schedulers.py#L43-L65) changes the rate before the numbered update. The five background labels were 0, 1, 3, 5, 7 for ten classes and 7, 12, 41, 62, 85 for one hundred. Varying both class and partition makes their individual contributions hard to separate.

Random weights provide a strong alternative explanation for gains over uniform weighting. Sparsifying the gradient and changing its variance can slow memorization even without clean feedback. The random baseline actually trails ordinary training on CIFAR-100 background noise. Comparing the same noise setting within one host is more informative than subtracting across the two architectures. Marginal intervals alone cannot establish a paired improvement. The MentorNet numbers come from a different model comparison, and Table 2 gives identical CIFAR-100 entries for random and oracle-weighted training before fine-tuning. The [released ratio branch](https://github.com/uber-research/learning-to-reweight-examples/blob/0b616c99ecf8a1c99925322167694272a966ed00/cifar/cifar_train_background.py#L282-L289) hard-codes 0.1 and 0.40 and uses a count-array position as a class index, which can select the wrong class when labels are absent. Its output should not stand in for a verified oracle.

### What the figures can and cannot explain

[Figures 3–4](https://proceedings.mlr.press/v80/ren18a/ren18a.pdf#page=7) probe a partially trained model on unseen monitoring examples and vary the trusted budget. Under background corruption, noisy rows concentrate near weight zero both in a mixed batch and in batches drawn from one original non-background class. Clean and noisy cases overlap. This is evidence of selective weighting under that corruption process. A zero score cannot diagnose an incorrect label. In the separate label-3 experiment, reweighting already reaches about 84 percent with 15 clean images. Its curve flattens around 100 images as the stronger fine-tuning comparison catches up near 1,000. Neither threshold transfers directly to other class counts.

[Figures 5–7](https://proceedings.mlr.press/v80/ren18a/ren18a.pdf#page=8) show the strongest separation as background corruption increases. At zero noise the method can lose accuracy. In the background confusion matrices the bird-to-cat entry falls from 0.42 to 0.02 at displayed precision. After the first scheduled rate drop, baseline training accuracy keeps climbing while its validation accuracy falls. The reweighted model's validation curve stays high after the drop, even when its training accuracy is substantially lower. Early stopping and noise modeling also matter. Table 2's confusion-initialized transition model rises from 68.93 to 79.24 on CIFAR-10 with the shorter schedule. These observations motivate monitoring overfitting and comparing schedule choices. They do not isolate the effect of the clean gradient.

### A limit on the convergence argument

Section 3.4 considers the full trusted set, a validation objective with $L$-Lipschitz gradient and example gradients bounded by $\sigma$. It claims nonincrease for $\alpha_t\le 2n/(L\sigma^2)$ and a minimum expected squared gradient of order $1/\sqrt{T}$. [Appendices B–C](https://arxiv.org/pdf/1803.09050v3#page=11) also rely on trusted examples being available in the ordinary training pool with positive sampling probability. There are two problems in applying this reasoning.

1. Equation 30 scales $\sum_i [h^\top g_i]_+g_i$ by $\alpha_t/n$. Algorithm 1 instead divides by the sum of positive scores. A small positive score can receive all the mass.
2. Equations 34–35 replace the squared norm of a vector sum by at most the sum of squared norms. Two identical unit vectors give 4 on the left and 2 on the right. The general bound needs a factor of $n$. This affects the stated step condition and the later rate argument.

A direct check also rules out universal monotonicity for the normalized update under that bound. Take $G(x)=\log\cosh x$ and a training pool containing its trusted example plus a row with $f(x)=\log\cosh(x+1)$. Both derivatives have magnitude bounded by one and $L=1$. At $x=0.1$, sample just the second row, so $n=1$. Both derivatives are positive. The weight is one. With rate $0.5$ the new value is $0.1-0.5\tanh(1.1)\approx-0.300$. The trusted loss rises because the absolute distance from zero grew. The step satisfies the paper's bound. This hand calculation concerns a finite step. It leaves the local derivative and the empirical comparisons intact.

## Transfer, adjustments and rejection tests

**Start with a matched comparison.** Use a working supervised classifier, its input representation, trusted labels from the intended population and the same output vocabulary. Copy every parameter, normalization buffer and preprocessing rule. For a fresh comparison initialize velocity to zero in every arm. For an intervention midway through a run, branch the same checkpoint including optimizer history, step and streams. Switching only the scoring rule changes no prediction at conversion. There is no new trainable group or symmetry to break. On the first update, every trainable layer reached by the selected loss can move. A zero activation, cancellation or frozen parameter can prevent movement. Test the evaluation logits immediately, the first gradient and the saved classifier after restoring its buffers.

**Separate class mix from label quality.** Suppose a catalog classifier receives many vendor labels and a few audited items. Group products across photographs and sellers where they identify the same item. Reserve independent audited products for selection and evaluation. For per-item accuracy use a representative trusted draw. For equal importance per class, try `target` with $\pi_k=1/K$ over the full trusted set. Three trusted rows of one class and one of another then receive masses $(1/6,1/6,1/6,1/2)$ instead of four quarters. If the corresponding scalar derivatives are $(1,1,1,-2)$, the trusted derivative flips from $0.25$ to $-0.5$. For training derivatives $(1,-1)$ the second row now gets all the weight. This changes which error is worth correcting. It can amplify a single mistaken audit. Compare independent per-class recall and individual trusted-row sensitivity. Reject this change if an unsupported class is required or if the apparent benefit disappears across independent audits. Weighted cross-entropy is a surrogate for the chosen accuracy, not its derivative.

**Reduce cost only after checking the signal.** The paper estimates roughly three times ordinary training time. With a retained graph, each full step needs two forwards, the exploratory training backward pass, a trusted backward pass, differentiation through the training gradient and the real weighted backward pass. Carry model parameters, velocity, buffers, the two streams and the graph until its last consumer. Avoid allocating $n$ complete parameter gradients. A smaller trusted batch reduces work but increases variability and can omit rare classes. Averaging independently normalized microbatches gives each microbatch equal mass even when one has nearly all positive scores. With independent rows and fixed random draws, accumulate the trusted gradient first, then raw scores under that same gradient and normalize once over the full training batch. Batch-dependent moments require the original joint computation too.

For an expensive encoder with an independent affine output layer, try `head` before redesigning the host. For tied output weights, choose `virtual` or `product` instead. The head shortcut uses two forwards and one weighted model backward pass. The extra accumulator has $(d+1)k$ entries and scoring work grows as $(n+m)(d+1)k$ for a sampled trusted batch. The trusted encoder can run without retaining gradients. [Grad-Match, Section 4](https://proceedings.mlr.press/v139/killamsetty21a/killamsetty21a.pdf#page=6) uses a related layer restriction for subset selection. Here the training batch stays intact, and we still update the encoder. On fixed paired batches compare full and restricted score signs, selected mass by class, all-zero frequency, time and peak memory. Reject the shortcut if the saved budget fails to offset poorer independent performance or systematically excludes important cases. A pretrained image encoder with the same labels permits direct transfer of the entire classifier. A different label set requires a new output layer and a separate baseline. A catalog with only noisy vendor tags and a clean audit of unrelated product categories lacks the feedback required for either route.

**Retune only after preserving the reference.** First retain the host's peak rate, warmup, optimizer, parameter groups, decay, augmentation and total updates. The paper's configurations are conditional starts for matching image models, not general optima. For a matched new trial, use rectified Gaussian and ordinary weights, clean-only fitting and clean fine-tuning alongside the full scorer. In the portable fine-tuning control keep parameters and running moments, clear velocity once at transition, then train all layers on uniform trusted batches. As a proposed starting schedule use the preceding final rate for the extra phase with no new warmup. The release can restore optimizer slots. Report that distinction and the extra steps.

If a few rows dominate, log the effective count $1/\sum_i w_i^2$ for positive mass and report zero batches separately. Compare the reference peak with half that rate under the same decay boundaries if update norms spike. If spikes occur only at initialization, test a linear rise from zero to that peak over the first 5 percent of steps, with the first update at one increment. Check trusted coverage before extending training when most weights vanish. If later improvement is cut short, compare a longer budget with the same fractional decay points. These are trial choices. Give controls equal tuning opportunities and report both matched updates and matched wall time, including independent selection passes and any additional trusted draws. Use separate paired runs over splits and random seeds to quantify variability. Compare random and informed weights with identical sample access where possible, including the fine-tuning controls. A gain after retuning supports a complete recipe. Failed retuning alone does not identify a cause.

## Review and remaining limits

The original experiment seeds, exact realized label transitions, figure-specific monitoring stream and private checkpoints remain unresolved. The portable objective, schedule probes and output-layer approximation require local validation. This document records source inspection and hand reasoning only.
