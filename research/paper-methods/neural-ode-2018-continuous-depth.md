# Neural Ordinary Differential Equations

Chen, Rubanova, Bettencourt and Duvenaud, 2018. A neural ordinary differential equation (ODE) learns the **velocity** of a hidden state. A numerical solver starts at the input, repeatedly evaluates the same learned function, and returns the state at the requested time. The method is useful when the time of a prediction matters, when the intermediate transformation must carry a density, or when storing every internal step is expensive. The last use has a condition. Integrating backward can discard the memory of those steps while still giving a poor numerical gradient. [Supplied June 2018 preprint, revision 1](https://arxiv.org/abs/1806.07366v1) · [Conference paper and supplement](https://papers.nips.cc/paper/7892-neural-ordinary-differential-equations)

## What changed and what the results support

A residual network advances a state by adding the output of its next block. With a common field $f_\theta$, a step of length $h$ gives $z_{k+1}=z_k+h f_\theta(t_k,z_k)$, an Euler step. Haber and Ruthotto had already used this interpretation to design stable networks. Chen et al. specify the differential equation itself and let the solver choose the evaluations. Their training procedure combines the classical adjoint sensitivity method with automatic differentiation of a learned field inside a larger model. Solvers, residual connections and variational inference all predate this work. [Haber and Ruthotto, §§2–3](https://arxiv.org/abs/1705.03341v1) · [Conference paper, §§1–3, 7](https://papers.nips.cc/paper_files/paper/2018/file/69386f6bb1dfed68692a24c8686939b9-Paper.pdf)

| Application | Predecessor and changed operation | Reported evidence and decision |
| --- | --- | --- |
| Image classification | Keep a stem that downsamples and a classifier. Replace six residual blocks by a shape-preserving solve. The field reuses its weights on each evaluation. | On the MNIST handwritten-digit benchmark, Table 1 gives test errors of 0.41% for the residual network, 0.42% for the adjoint ODE network and 0.47% for direct differentiation through Runge–Kutta integration. Parameter counts are 0.60, 0.22 and 0.22 million respectively. The comparison supports similar accuracy at these sizes. It does not isolate the effect of sharing, integrator choice or gradient method. |
| Density estimation | A discrete planar flow adds one rank-one transformation and adjusts log density by a log determinant. A continuous flow integrates the negative divergence of its velocity along the trajectory. For additive planar units their traces add. | Figures 4–5 compare known target densities and synthetic samples in two dimensions. The density-matching runs use different optimizers and budgets (10,000 Adam updates versus 500,000 RMSprop updates). Width and depth also differ. A controlled comparison would match wall time, search budget and number of parameters. [Rezende and Mohamed, §4](https://arxiv.org/abs/1505.05770) |
| Sequence prediction | A variational autoencoder infers and samples a latent variable. Here a recurrent encoder infers the state at the beginning of a series, and an ODE generates all later latent states. | On 1,000 synthetic spirals, Table 2 reports test root-mean-square error at 100 extrapolation times. With 30, 50 and 100 observations, the latent model gives 0.1642, 0.1502 and 0.1346 versus 0.3937, 0.3202 and 0.1813 for the recurrent baseline. The table has one baseline row although the text describes two variants. Forecasts on other processes, especially those with shocks, need their own evidence. [Kingma and Welling, §2](https://arxiv.org/abs/1312.6114) |

Figure 1 marks evaluation locations on the paths; these marks need not coincide with the times requested by the caller. Figure 2 shows a continuous state and jumps in the gradient of the loss with respect to that state at observations. Figure 3 relates forward field evaluations to numerical error, time and backward evaluations; its last panel tracks the count through training. An evaluation of the augmented backward field costs more than a forward evaluation. Figure 6 connects one inferred starting state to every decoded point, including predictions outside the observed interval. Its arrows alone do not specify the encoder's traversal order. The text specifies reverse chronological order. Figures 1–10 and implementation notes

## Solve the forward problem and differentiate it

**Solver inputs.** Let $T=(t_0,\ldots,t_n)$ be finite, strictly monotone requested times in integration order. Either direction works. A singleton returns the input. The state may contain several tensors. The field returns derivatives of the same shapes. It must return the same value on repeated calls with the same arguments. Uniform Lipschitz continuity in state and continuity in time on the relevant interval suffice for a unique trajectory with the usual existence conditions. For the gradient derivations assume differentiability along that trajectory. Treat weights as constant during a solve. A per-call evaluation counter is diagnostic only.

**Primitives.** The following reference solver uses the classical fourth-order Runge–Kutta method on a fixed mesh with maximum positive step length H. An adaptive library may implement the same requested-output interface with its own error estimator and interpolation. Give it separate absolute and relative tolerances, a step cap and a failure result. Pseudocode uses componentwise arithmetic on state tuples. All callers abort the entire update on a failed solve or nonfinite result. A vector–Jacobian product, written VJP(F, inputs, v), denotes the transpose of the Jacobian of F multiplied by v, with unused inputs returning zero. A differentiable solve S binds the field weights explicitly. Choose a tape through the forward arithmetic, the continuous pullback below, or fixed-grid replay in the final section. Each gradient rule must return one contribution per input, which the outer graph adds to any direct gradients. H_back is the positive maximum step for the reverse integration. CHECK_FINITE returns its input or signals failure immediately.

```text
rk_step(F, t, y, h):
    k1 = CHECK_FINITE(F(t, y))
    k2 = CHECK_FINITE(F(t+h/2, CHECK_FINITE(y+h*k1/2)))
    k3 = CHECK_FINITE(F(t+h/2, CHECK_FINITE(y+h*k2/2)))
    k4 = CHECK_FINITE(F(t+h, CHECK_FINITE(y+h*k3)))
    return CHECK_FINITE(y + h*(k1 + 2*k2 + 2*k3 + k4)/6)

solve(F, y, T, H, record_steps=false):
    require nonempty T, valid direction, finite y,T and finite H > 0
    Y = [y]; tape = []; endpoints = [0]; evaluations = 0; steps = 0
    for each consecutive (left, right) in T:
        n = ceil(abs(right - left) / H)
        h = (right - left) / n
        for j = 0 .. n-1:
            t = left + j*h
            require evaluations + 4 <= evaluation_budget
            if record_steps: append (t, copy(y), h) to tape
            y = rk_step(F, t, y, h)
            evaluations += 4; steps += 1
        append y to Y; append steps to endpoints
    if record_steps: return Y, tape, endpoints
    return Y
```

**Adjoint inputs.** For the continuous rule save requested states Y and grid T, omitting the tape for internal forward steps. On backward entry G[i] is the direct upstream gradient of the complete outer loss at output i, including its reductions. It can be zero or include several observations at the same time. Use column gradients. Each VJP treats its incoming seed as fixed during that product. The formula for time at index zero assumes the initial state is held fixed when differentiating the solver. The surrounding graph handles explicit time dependencies of the loss, encoder or initial state separately.

```text
pullback(F_theta, T, Y, G):
    a = G[last]; b = zeros_like(theta); clock = 0; dT = zeros_like(T)
    for i = last .. 1 descending:
        dT[i] = dot(flatten(G[i]), flatten(F_theta(T[i], Y[i])))
        clock = clock - dT[i]
        augmented(t, (z, a, b, clock)):
            velocity = F_theta(t, z)
            dz, dp, dt = VJP(velocity, (z, theta, t), a)
            return (velocity, -dz, -dp, -dt)
        start = (Y[i], a, b, clock)
        _, a, b, clock = solve(augmented, start, [T[i], T[i-1]], H_back)[last]
        a = a + G[i-1]
    dT[0] = clock
    return (gradient_of_initial_state=a, gradient_of_field_weights=b, grid_gradient=dT)
```

The reference budget is local to each solve and counts its field calls. In pullback each reverse interval has its own budget for augmented calls. The boundary evaluation used for dT[i] is additional. Count it in total field work; a separate aggregate workload cap must debit it before evaluating the field. The minus signs belong in the derivatives of the augmented system. The integration step is already negative on a reverse-time interval of a forward run. Reanchor the state to the saved value at each requested time and carry the accumulated adjoints across that boundary. For $f=\theta$, $z(0)=0$, times $(0,1,3)$ and loss $2z(1)+z(3)$, the two intervals contribute 2 and 3 to the parameter gradient. The initial-state gradient is 3. The grid gradient is $(-3\theta,2\theta,\theta)$. Dropping the middle jump would train the field with gradient 3 instead of 5. A new solve starts with fresh accumulators. These are analytic checks. The June text contains an inconsistent minus sign in the definition of the adjoint. Algorithm 1, the conference supplement and the authors' backward implementation establish the positive terminal seed. [Conference supplement, Apps. B–D](https://papers.nips.cc/paper_files/paper/2018/file/69386f6bb1dfed68692a24c8686939b9-Supplemental.zip) · [December 2018 backward implementation](https://github.com/rtqichen/torchdiffeq/blob/530b8b6a379cc105f8e48220ed4195c4ae5e2b01/torchdiffeq/_impl/adjoint.py)

**Update contract.** UPDATE(loss, parameters) clears gradients, backpropagates through the selected S and through the ordinary layers, proposes one optimizer step and checks gradients, proposed weights and optimizer buffers for finiteness before committing. Failure retains the previous weights, buffers and schedule position. Retry from the original inputs, field weights and random draw. Record optimizer, solver settings, step, sampler and random-generator state for reproducible resume at an update boundary. Prediction needs only the trained model, preprocessing and forward settings.

## Three callers

### Image classifier

**Classifier inputs.** A batch has B grayscale 28 by 28 images. The stem uses the pinned example's convolution option: valid 3 by 3 convolution to 64 channels, then two 4 by 4 stride-two convolutions with padding one. The first two layers each end in group normalization and rectification. The field below uses 32 groups of two channels and keeps the spatial dimensions by padding its 3 by 3 convolutions. The head has independent normalization weights. Training labels are integers from zero to nine. The example also supports a residual downsampling stem.

```text
field(t, z):
    u = conv3(relu(group_norm1(z)))
    v = conv3_second(relu(group_norm2(u)))
    return group_norm3(v)

classify(x, mode, labels=None):
    require finite images of the expected shape
    if mode == train: require B > 0 and one valid label per image
    z0 = stem(x)
    z1 = S(field, z0, [0, 1])[1]
    logits = linear10(mean_over_height_and_width(relu(head_group_norm(z1))))
    if mode == predict: return first_argmax_over_classes(logits)
    loss = mean_b(logsumexp(logits[b]) - logits[b, labels[b]])
    UPDATE(loss, stem_weights + field_weights + head_weights)
    return loss
```

The velocity has no residual addition. The solver adds its increments. A zero field must pass the entire stem output unchanged to the head. Adding the state inside the field would instead cause growth. In the published experiment the host used an implicit Adams method. In the December example the library defaults to Dormand–Prince, the script requests absolute and relative tolerances of 0.001, and direct differentiation is the default command-line selection. Select the adjoint explicitly to study its memory behavior. [Classifier, ODEfunc, ODEBlock and main](https://github.com/rtqichen/torchdiffeq/blob/530b8b6a379cc105f8e48220ed4195c4ae5e2b01/examples/odenet_mnist.py)

### Latent trajectory for irregular observations

**Sequence inputs.** Work per series, preserving each record's identifier. Anchor time A is fixed and no later than any requested time. C contains only context records available at prediction time, with finite times, values and a feature mask. Q contains requested times with identifiers in caller order. For training, targets attached to Q carry their own values and masks. Multiple records at a time retain independent likelihood terms if they represent distinct observations. Use a stable order by time then record identifier for the encoder. Require measured context for conditioned value prediction. Reject empty training batches and value-only training series without targets. Unconditional generation and event-only training with empty context can use the prior. Validate unique record identifiers, dimensions, time bounds, exposure and masks before running the encoder or solver. All observed features must be finite. The caller uses a diagonal Gaussian posterior, fixed positive observation standard deviations s, and one draw per series during training. It returns records with named id and mean fields. Event training takes positive exposure A < end, one record per physical event with its exact time in (A,end], and optional value targets Q. Distinct events must have distinct exact times. Several measured features or records from one event may share its time in Q. Count that event once in E. Its empty-window case can draw from the prior with zero posterior penalty.

```text
initial_draw(C, A, prior):
    if prior: return sample_standard_normal(latent_width), 0
    h = zeros(hidden_width)
    for r in reverse(stable_sort(C, by=(time, id))):
        if any(r.mask):
            v = concat(where(r.mask, r.values, 0), r.mask, r.time-A)
            h = tanh(W_rec * concat(v, h) + b_rec)
    mu, logvar = split_equal(W_out*h + b_out)
    z0 = mu + exp(logvar/2) * sample_standard_normal(latent_width)
    kl = sum_over_latent(0.5 * (exp(logvar) + mu*mu - 1 - logvar))
    return CHECK_FINITE(z0), CHECK_FINITE(kl)

trajectory(C, Q, A, mode, E=[], end=None):
    validate inputs for mode using the conditions above
    if mode == train_events:
        require A < end and exact event times in (A,end]
        require unique event ids and distinct event times in E
        require every event-linked value row refers to its event at the same time
    prior = (mode == generate or (mode == train_events and no measured context))
    z0, kl = initial_draw(C, A, prior)
    if mode == train_events:
        return joint_loss_for_one_series(z0, A, end, E, Q, kl)
    T = sorted_unique([A] + [q.time for q in Q])
    Z = S(latent_field, z0, T)
    pred = [record(id=q.id, mean=decoder_mean(Z[index_of(T,q.time)])) for q in Q]
    if mode != train_values: return pred
    loglik = sum(normal_logpdf(q.value[d], pred[j].mean[d], s[d])
                 for j,q in enumerate(Q) for d where q.mask[d])
    return kl - loglik

train_series(batch, mode):      # one of train_values, train_events
    require nonempty batch
    loss = mean(trajectory(row.C, row.Q, row.A, mode, row.E, row.end) for row in batch)
    owners = recognition_weights + latent_field_weights + decoder_weights
    if mode == train_events: owners += rate_weights
    UPDATE(loss, owners)
    return loss
```

A one-hidden-layer network with 20 units can serve as the autonomous field or decoder, following the paper's spiral description. The paper uses latent width four and 25 recurrent hidden units. Mask and explicit time inputs above are teaching choices. The December demonstration feeds values alone on equally spaced contiguous slices and uses a two-hidden-layer field. Its sampled initial state and analytical Gaussian penalty illustrate learning, while its data generator cannot reproduce Table 2's irregular subsampling. For a forecast, repeat the conditional call with new latent draws at fixed context and average per identifier, or take quantiles. To generate observations rather than their conditional means, sample from the decoder distribution. For Q at times [3,1,3] the solver sees [A,1,3] when A is 0; predictions for the first and third records use the same latent state and retain distinct identifiers. Encoder state resets on the next series. [Supplied paper, §5 and App. D](https://arxiv.org/abs/1806.07366v1) · [December trajectory example](https://github.com/rtqichen/torchdiffeq/blob/530b8b6a379cc105f8e48220ed4195c4ae5e2b01/examples/latent_ode.py)

When observation times are informative, the paper adds the likelihood of an inhomogeneous Poisson process over a known observation window. If different events collide after rounding or the source records only counts per time bin, fit an observation model for that resolution. The exact-time branch rejects those inputs. [Rasmussen, §§2.1, 3.1](https://arxiv.org/abs/1806.00221) For a positive rate, integrate the expected event count alongside the state and score each event once. A gap with no events still supplies evidence. Use this only when the observation process and exposure window have a defensible interpretation.

```text
joint_loss_for_one_series(z0, A, end, events, Q, kl):
    T = sorted_unique([A, end] + times(events) + times(Q))  # all within [A,end]
    rate(z) = softplus(linear_rate(z)) + positive_floor
    Z, I = unzip(S(lambda t,(z,I): (latent_field(t,z), rate(z)), (z0,0), T))
    logtime = sum(log(rate(Z[index_of(T,e.time)])) for e in events) - I[last]
    logvalue = sum(normal_logpdf(q.value[d], decoder_mean(Z[index_of(T,q.time)])[d], s[d])
                   for q in Q for d where q.mask[d])
    return kl - logvalue - logtime
```

The event branch uses the same single posterior draw and its penalty, then returns to the same series-level reduction. For a series with no measured context or events, the prior draw still incurs the exposure term. One event with two observed features contributes one event term and two value terms. For constant rate 2, an empty interval of length 3 costs 6 in negative log likelihood. If the constant rate is a trainable parameter, that empty window contributes gradient 3 with respect to the rate, and descent lowers it. An externally fixed examination schedule does not by itself identify an event mechanism. [Supplied paper, §5 and Fig. 7](https://arxiv.org/abs/1806.07366v1)

### Continuous normalizing flow

**Flow inputs.** Each row is an independent point in D-dimensional space. A base distribution has a sample procedure and a joint log density per row. Use smooth dynamics with unique solutions in both directions over the finite interval. A time network maps scalar time to M triples of vectors w, u and scalar bias plus scalar gate logits. All parameters are shared across rows. Here w and u have shape M by D, while bias and gate_logit each have M entries. The following sum of planar units uses the paper's scalar gates. A mean over units and vector gates appear in the authors' later code. The log-density derivative along a sample is $-\mathrm{tr}(\partial f/\partial z)$. The June Eq. 10 drops the minus sign when summing units; Eq. 8, the change-of-variables proof and the source implementation agree on the negative sign.

```text
flow_field(t, (z, delta)):
    w, u, bias, gate_logit = time_network(t)
    velocity = zeros_like(z); div = zeros(number_of_rows)
    for m in 0 .. M-1:
        h = tanh(z @ w[m] + bias[m])
        v = sigmoid(gate_logit[m]) * u[m]
        velocity += outer(h, v)
        div += (1 - h*h) * dot(w[m], v)
    return velocity, -div

flow(batch_or_count, mode):
    require start < end, M > 0, finite inputs and valid mode
    require a positive row count for train and a positive sample count for match_known_target
    if mode == score and no rows: return empty vector
    if mode == sample and count == 0: return empty points, empty log densities
    if mode draws samples: require a nonnegative integer count
    if mode == score or mode == train:
        x = batch_or_count
        z0, d0 = S(flow_field, (x, zeros(len(x))), [end, start])[last]
        logq = base_log_density(z0) - d0
        if mode == score: return logq
        UPDATE(-mean_rows(logq), time_network_weights)
        return logq
    z0 = base_sample(batch_or_count)
    x, d1 = S(flow_field, (z0, zeros(len(z0))), [start, end])[last]
    logq = base_log_density(z0) + d1
    if mode == match_known_target:
        UPDATE(mean_rows(logq - target_log_density(x)), time_network_weights)
    return x, logq
```

In one dimension $f(z)=cz$ on [0,1] expands length by $e^c$. Backward integration from data gives $z_0=e^{-c}x$ and $d_0=c$; the returned log density is $\log p_0(z_0)-c$. Forward sampling produces the same correction. Use a differentiable target log density for reverse Kullback–Leibler training; its unknown additive normalizing constant does not change gradients. Direct differentiation of a generic automatic trace during training requires derivatives through that trace. The analytic planar trace above makes this dependency explicit. A width-M planar field costs order $MD$ per row per evaluation, excluding the time network. A generic dense field can require D reverse products for its exact trace. These statements concern different field structures. [Author's March 2019 planar field](https://gist.github.com/rtqichen/91924063aa4cc95e7ef30b3a5491cc52/5e929e53591718592b2a4c0d5c1bfc4922e91c83) · [2020 example, explicit trace and likelihood caller](https://github.com/rtqichen/torchdiffeq/blob/137c78050c72af912ffbd1b38c58c98b1b3e8f8c/examples/cnf.py)

## Reuse, failure and cost

A pretrained residual stack with different weights at every layer has no unique conversion to one smooth shared field. For a classifier with a trusted trunk and head, an alternative is to insert a new residual transformation in series at a constant-width interface. The following proposed conversion preserves the initial prediction exactly in the fixed-step solver. The learned output projection starts at zero, exposing its first gradient while keeping the upstream network trainable.

```text
converted_classifier(x):
    h = old_trunk(x)
    extra(t, z) = P @ tanh(W @ z + b)   # per position, P=0, b=0; independent random rows of W
    z = S(extra, h, [0,1])[last]
    return old_head(z)

conversion_update(batch):
    require nonempty finite images and valid labels
    saved_buffers = clone(all_mutable_model_buffers)
    saved_random = capture_random_generator_states()
    try:
        loss = mean_cross_entropy(converted_classifier(batch.x), batch.labels)
        require finite(loss) and valid_updated_model_buffers()
        UPDATE(loss, trainable_old_weights + [P,W,b])
        return loss
    on any failure:
        restore_model_buffers(saved_buffers)
        restore_random_generators(saved_random)
        abort update
```

Preserve all original weights, normalization placement and buffers. Validate a normalized layer’s running mean and variance for finiteness and its variance for nonnegativity. If the old trunk updates a running mean before a later solve fails, restoring the pre-forward buffer prevents a retry on the same materialized batch from counting it twice. In the inserted branch use no normalization across old and new channels. With $P=0$ the new field vanishes, the input gradient passes unchanged, and the data gradient for $W,b$ is zero on the first update. That for $P$ can be nonzero given a nonzero feature and upstream residual. Initialize its hidden rows independently to avoid identical features. Preserve optimizer state for unchanged weights, initialize new buffers to zero and exclude decay on the new parameters for the first-step check. Frozen parameters must be excluded from the optimizer. If the old trunk contains training-time randomness or mutable statistics, compare cloned models in the same mode with matched draws and pre-call buffers. For fine-tuning, first hold the old schedule fixed and measure the immediate output/gradient check and held-out result. Under an equal retuning budget, vary the new group's peak rate and warmup if its field changes rapidly or its step count spikes, keeping update count, decay and data exposure recorded. Compare with an equally sized ordinary residual insertion. The identity check alone says nothing about trained accuracy.

A smooth uniquely solved flow in one dimension cannot swap two ordered points. A classifier can sometimes change its *readout*, but asking the invertible state itself to collapse different inputs to one point or cross trajectories is an invalid mapping. Dupont et al. later gave the state extra coordinates to move around such barriers. That changes the state space; a density model in the enlarged space needs an explicit probability construction to score the original observations. It cannot discard the new coordinates and reuse the old density calculation. [Augmented Neural ODEs, §§3–4](https://arxiv.org/abs/1904.01681)

For a contracting field $z'=-kz$ with positive $k$, final-state error is amplified by $e^{k\Delta t}$ during reverse reconstruction. Even a perfectly recovered trajectory leaves a second question: the continuous adjoint and the derivative of a finite forward program can differ. On a small fixed-grid case compare both gradients against a central finite difference of the *same* forward loss, with the same random draws. Halve the step and vary the finite-difference perturbation to distinguish truncation from roundoff. Checkpointing requested states shortens reverse segments. If reverse reconstruction remains inaccurate or the finite program itself is the training target, a stronger alternative is to differentiate its forward updates. The fixed-grid replay below registers a custom gradient only for initial state and weights, with the grid and mesh held constant. The input time grid can be increasing or decreasing. Use the continuous rule or a forward tape if time gradients are required.

```text
fixed_grid_S(F_theta, y0, T):             # theta is an explicit differentiable input via the field
    require T held fixed
    Y, tape, endpoints = solve(F_theta, y0, T, H, record_steps=true)
    register backward(G):
        a = G[last]; b = zeros_like(theta)
        for i = last .. 1 descending:
            for k = endpoints[i]-1 .. endpoints[i-1] descending, inclusive:
                t, z, h = tape[k]
                u = rk_step(F_theta, t, z, h) under a local differentiation tape
                a, increment = VJP(u, (z,theta), a)
                b += increment
            a += G[i-1]
        return a, b
    return Y
```

To use it, bind S in the classifier, trajectory or flow caller to fixed_grid_S and use its registered backward exactly once in UPDATE. For the earlier constant field and times 0, 1 and 3, the terminal seed crosses the second interval with weight 1, contributing 2. Add the intermediate seed 2, then replay the first interval with weight 3, contributing 3 more; UPDATE receives 5. A singleton grid has no tape entries and returns G[0] and zero field gradient. Store one state per step plus one step's live differentiation tape; sparse checkpoints require extra forward recomputation. For an adaptive solver, records also need accepted times/step sizes and any history required by its method. Replay with fixed recorded steps differentiates that mesh, excluding derivatives of the adaptive controller. [ANODE, §§III–IV](https://arxiv.org/abs/1902.10298) · [Adaptive Checkpoint Adjoint, §3](https://proceedings.mlr.press/v119/zhuang20a.html)

For B rows of state width D, K requested outputs and P field parameters, storing returned states takes order $KBD$. Backward reconstruction also carries a state gradient and P parameter accumulators; a field evaluation or its derivative needs its own workspace. Direct differentiation retains internal stages unless they are recomputed. Count forward and backward evaluations separately; include derivatives, head, decoder, inference draws, optimizer buffers and measured elapsed time in a whole-update comparison. Validation and deployment require forward solves at their actual batch sizes and tolerances. A shared adaptive grid can make simple examples pay for difficult batch members. An error norm that averages over all rows can also dilute one row’s large error. Compare with independent solves on representative and difficult cases. Relax tolerances only while task outputs, density estimates or forecast errors remain acceptable against a tighter solution. Extra latent samples multiply forecast work. Numerical tolerances control an internal error estimate; they do not specify allowable classification or forecast error.

## Source and review record

The attachment's filename contains 2026. Its title page identifies arXiv revision 1, June 19, 2018. The conference supplement has a different appendix order. The original experiment checkpoints and exact historical training runs were outside this reconstruction. All worked examples are analytic and the structural conversion is a proposal. Source and figure inspection
