# Alignment and uniformity on the hypersphere

## Conclusion and scope

Tongzhou Wang and Phillip Isola's *Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere* (ICML 2020) turns two geometric tendencies of normalized contrastive representations into explicit measurements and trainable losses. Alignment attracts paired views. Uniformity minimizes a Gaussian interaction energy between independently sampled representations. Their weighted sum is a practical alternative objective, with evidence on several tasks; it is not an exact finite-batch rewriting of the usual contrastive loss and does not guarantee useful downstream semantics.

The main implementation decision is the **distribution and gradient ownership of the pairs**. Unique unordered pairs and correctly normalized ordered pairs give the same uniformity loss. Including self pairs, pooling correlated views, using a queue of detached old features, or averaging separate log losses changes that contract. These choices remain separate below. A stable, memory-bounded implementation can preserve the original objective by retaining all cross-block pairs and differentiating the single global log reduction.

The supplied PDF is the 11-page conference main paper, including references and excluding the supplement. The report also checks the conference supplement, the corrected arXiv v10 dated August 15, 2022, and pinned author implementations. The later revision corrects the asymptotic convergence rate and removes two plotted runs; the original figures and numerical tables are identified as such. This is a reviewed engineering reconstruction, not a training reproduction.

## Method coverage

| Procedure or choice | Coverage and output | Boundary |
|---|---|---|
| Population alignment and Gaussian uniformity | Definitions, assumptions and relation to asymptotic contrastive loss | No finite-negative equality or downstream guarantee |
| Direct two-view training | Unit normalization, pair enumeration, gradients, optimizer, checkpoint and frozen classifier | Portable single-device construction; distributed BatchNorm changes require a declared policy |
| Author's later Momentum Contrast implementation | Query/key ownership, old queue, cross versus cross-plus-intra pairs, local log reduction and state update | Explicitly not the implementation that produced the conference results |
| Exact blocked uniformity | Global reduction and custom first-order backward through every pair | Mathematical equivalence; no implemented kernel or timing claim |
| Wider projection and changed pair semantics | Weight transfer, symmetry-breaking initialization, coupled tuning and diagnostic comparisons | Proposed adaptations, not reported improvements |
| Depth prediction and sentence prediction experiments | Evidence, outcome differences and transfer limitations | No claim to reproduce their full task pipelines from the public loss example |

## Construction and development

Contrastive Predictive Coding, instance discrimination, Contrastive Multiview Coding and Momentum Contrast already learned representations by distinguishing related examples from sampled alternatives. SimCLR made normalized embeddings, positive augmentations and temperature central to a strong visual recipe. This paper contributes a geometric interpretation, a Gaussian energy measurement with a uniform-distribution optimum, empirical analysis across configurations, and direct optimization of separate alignment and uniformity terms. It does not introduce positive-view augmentation, spherical normalization, pairwise repulsion or momentum queues. The existing [SimCLR](simclr-2020-contrastive-visual-learning.md) and [Momentum Contrast](moco-2020-momentum-contrast.md) reports supply the previously checked host-method context.

Let the shared encoder $f$ map a view into the unit sphere $\mathbb S^{d-1}$. The positive-pair distribution $p_{\mathrm{pos}}$ is symmetric and has both marginals equal to the view distribution $p_{\mathrm{data}}$. Negative views are independent draws from that marginal. Define, for fixed $\alpha>0$ and $t>0$,

$$
\mathcal A_\alpha(f)=\mathbb E_{(x,y)\sim p_{\mathrm{pos}}}\|f(x)-f(y)\|_2^\alpha,
\qquad
\mathcal U_t(f)=\log\mathbb E_{x,y\stackrel{\mathrm{iid}}{\sim}p_{\mathrm{data}}}
\exp[-t\|f(x)-f(y)\|_2^2].
$$

The second expectation samples two independent views, not necessarily a positive pair. Lower values are preferable for both losses; uniformity is ordinarily negative. A smaller absolute value of uniformity is not the objective. Its energy before the logarithm has the uniform spherical measure as its unique distributional minimum. A realizable encoder family, a finite dataset and a finite batch need not attain that measure. Perfect positive alignment can also conflict with uniformity when augmentation equivalence classes or their masses constrain possible outputs.

For a fixed positive temperature $\tau$ and $M$ independent negatives, the asymptotic contrastive decomposition is

$$
\lim_{M\to\infty}\bigl(\mathcal L_{\mathrm{con},M}-\log M\bigr)
=\frac{\mathcal A_2}{2\tau}-\frac1\tau
 +\mathbb E_x\log\mathbb E_y\exp[f(x)^\top f(y)/\tau].
$$

The last term is an **expectation of a conditional logarithm**. In contrast, choosing $t=1/(2\tau)$ gives

$$
\mathcal U_{1/(2\tau)}=-\frac1\tau+
\log\mathbb E_x\mathbb E_y\exp[f(x)^\top f(y)/\tau].
$$

Jensen's inequality relates these quantities; it does not make their functions or gradients identical. Their distributional optimum can agree while the optimum within a restricted network family differs. The corrected rate in arXiv v10 is $O(M^{-1/2})$, replacing the conference $O(M^{-2/3})$, with the negative count increasing under the theorem's fixed-temperature sampling setup. Neither rate licenses substituting a finite batch for the limiting objective. [Original paper and supplement](https://proceedings.mlr.press/v119/wang20k.html), [author revision history and corrected text](https://arxiv.org/html/2005.10242v10).

For a batch of independent source examples and their two views, use

$$
\widehat{\mathcal A}_\alpha(X,Y)=\frac1B\sum_{i=1}^B\|X_i-Y_i\|_2^\alpha,
\quad
\widehat{\mathcal U}_t(X)=\operatorname{LSE}_{i<j}(-t\|X_i-X_j\|_2^2)-\log {B\choose2},
$$
$$
\mathcal L=w_A\widehat{\mathcal A}_\alpha(X,Y)
 +\frac{w_U}{2}\left[\widehat{\mathcal U}_t(X)+\widehat{\mathcal U}_t(Y)\right].
$$

Here $\operatorname{LSE}$ is log-sum-exp. The arithmetic mean of Gaussian pair energies is an unbiased estimate of the population energy under independent source sampling; its logarithm is generally biased. Finite-batch losses, a dataset-level loss and averaged microbatch losses are therefore distinct even before considering Batch Normalization. Repulsion has derivatives at both endpoints. Its normalized pair weight is proportional to $\exp(-t\|X_i-X_j\|^2)$: increasing $t$ changes the emphasis on close pairs as well as the gradient scale. Changing $w_U$ only rescales that term.

## What the diagrams establish

All eight figures in the supplied PDF were inspected as rendered pages, together with the displayed loss definitions and Tables 1–2.

| Location | Observation | Engineering consequence |
|---|---|---|
| Figure 1, page 1 | Two related views share an encoder; arrows show attraction while distributions illustrate spreading | Preserve view identity through batching; there is no target network in this direct construction |
| Figure 2, page 2 | A spherical cap can be separated by a plane | This illustration does not establish linear separability of arbitrary semantic sets |
| Figure 3, page 4 | Two-dimensional embeddings compare random, supervised and contrastive training, with angles and positive distances | The supervised classifier is better despite a less globally uniform embedding; plot geometry is not a model-selection rule |
| Figure 4, page 5 | Gaussian potential values approach the uniform-circle reference | The plotted quantity is energy, not its logarithm; do not compare it numerically to logged training losses |
| Figure 5, page 7 | Direct losses use positive distances and unique within-view pairs, averaging the two uniformity losses | The exact pair reduction is implementable without merging all views into one pair set |
| Figures 6 and 8, pages 8–9 | Configurations with different losses and training choices occupy different geometry/transfer locations | Correlation across recipes does not isolate a causal improvement due solely to one geometric statistic |
| Figure 7, page 8 | Extra training from a suboptimal checkpoint compares alignment-only, uniformity-only and combined objectives | The displayed loss weights differ across arms; preserve them as distinct interventions |

The conference Figure 6 includes 306 STL-10 encoders. The 2022 revision removes two encoders that used additional unreported regularizers, leaving 304. The revised count must not silently replace the count attached to the supplied figure. [Author changelog](https://arxiv.org/abs/2005.10242).

## Evidence and possible causes

The source's direct-loss results support feasibility rather than universal dominance. In Table 1, STL-10 linear accuracy on the output improves from 80.46% to 81.15%, and on the preceding layer from 83.89% to 84.43%. These are selected recipes, using training-set cross-validation. For NYU depth prediction, the conv5 mean squared error improves from 0.7024 to 0.7014, while conv4 worsens from 0.7575 to 0.7592. Table 2 improves ImageNet-100 top-1 accuracy from 72.8% to 74.6%, but the sentence experiments worsen on movie reviews from 77.51% to 73.76% and customer reviews from 83.86% to 80.95%. The paper's broad favorable wording should not erase those differences.

The confounded alternatives matter. Loss weights change update sizes; temperature changes pair emphasis; augmentations change the information that alignment discards; different output dimensions change the reference geometry; and a projector can absorb geometric constraints while an earlier representation transfers better. Figure 7's extra training uses different coefficients for individual versus combined losses, so its result cannot isolate geometry from optimization time or gradient scaling. The direct losses also do not reproduce every positive/negative coupling in a contrastive softmax denominator.

Later evidence changes how the geometry should be used. Wang and Liu analyze how temperature redistributes contrastive gradients among negative pairs and demonstrate a tradeoff between global spreading and tolerance of semantically related examples. Their experiments support checking semantic neighbors alongside uniformity; they do not establish an automatic temperature conversion for the separate Gaussian loss. [CVPR 2021 paper, Sections 3–4](https://arxiv.org/html/2012.09740).

Saunshi and colleagues show why the representation family and training algorithm cannot generally be omitted from transfer arguments. Under their disjoint-augmentation assumptions, constrained representations can have low contrastive loss and poor transfer; their CIFAR-10 experiments also expose architecture-dependent sensitivity to augmentation and artificial identifying pixels. This supports holding the architecture and view process fixed when interpreting geometry comparisons. It does not imply that any particular architecture always wins. [ICML 2022 paper, Lemma 4.2 and Section 5.1](https://proceedings.mlr.press/v162/saunshi22a/saunshi22a.pdf).

One ancillary proof requires qualification. The supplement's single-negative theorem invokes complete monotonicity of $h(s)=a/(1+\exp(as))$, where $a=1/(2\tau)>0$. But $h'''(0)=a^4/8>0$, and continuity gives the same sign for sufficiently small positive squared distances. For dimensions at least two, these are admissible squared distances between unit vectors. Complete monotonicity would require the third derivative to be nonpositive. This invalidates that displayed proof step; it does **not**, by itself, disprove the theorem. The latest inspected revision retains the step. This report does not use the single-negative claim as a justification for adopting the loss. The central loss definitions, corrected asymptotic decomposition and executable reconstruction do not depend on it; the source inspection records the derivation and scope.

## Implement the method

The following is original pseudocode. Tensor operations, differentiation, ordinary convolution, Batch Normalization, linear layers, log-sum-exp and cross-entropy are standard primitives. A batch row denotes a source example, not an interchangeable token. Parameters and Batch Normalization buffers are separate state. `stop_gradient` removes a derivative edge; it does not select evaluation mode. All array indices below are zero-based.

### 1. Normalize and reduce the intended pairs

Inputs are two feature matrices with equal shape $B\times d$, positive-row correspondence, fixed $\alpha\ge1$, fixed $t>0$, and nonnegative weights, at least one positive. The paper allows $0<\alpha<1$, but a nonsmooth/singular zero-distance policy would be needed for that optional setting; this reconstruction supports $\alpha\ge1$. At $\alpha=1$, use the zero subgradient at coincident vectors. `norm_floor` is a diagnostic rejection threshold, not a denominator clamp that changes the unit-sphere contract.

```text
UNIT_ROWS(H, norm_floor):
    require H is finite and norm_floor > 0
    r = sqrt(sum(H * H, axis=feature, keep_dimension=True))
    require every r is finite and r > norm_floor; otherwise abort and restore the last complete state
    return H / r                         # retain gradient through r

ALIGN(X, Y, alpha):
    require same shape and matched source identity in corresponding rows
    return mean_over_rows(norm(X - Y, axis=feature) ** alpha)

UNIFORM_DENSE(X, t):
    require row_count(X) >= 2 and t > 0
    scores = empty differentiable list
    for i in 0 .. row_count(X)-1:
        for j in i+1 .. row_count(X)-1:
            append -t * sum((X[i] - X[j]) ** 2) to scores
    return logsumexp(scores) - log(length(scores))

DIRECT_LOSS(H_all, B, alpha, t, wA, wU, pair_backend, norm_floor):
    require B >= 2 and shape(H_all)[0] == 2*B
    require alpha >= 1 and t > 0 and wA >= 0 and wU >= 0 and wA+wU > 0
    Z = UNIT_ROWS(H_all, norm_floor)
    X = Z[0:B]; Y = Z[B:2*B]              # retain both gradient paths
    A = ALIGN(X, Y, alpha)
    Ux = pair_backend(X, t); Uy = pair_backend(Y, t)
    return wA*A + wU*(Ux+Uy)/2, (A, Ux, Uy)
```

A failed finite-value or norm check aborts this training attempt; restore the last complete checkpoint before further use. A failed forward may already have changed Batch Normalization buffers, so continuing from that partial state is not an accepted recovery. Finite entries can still yield an infinite computed norm; checking that norm before division prevents a zero output from silently entering the unit-sphere loss. The source helper expects already normalized features; normalizing inside its caller is necessary. `pair_backend` is either `UNIFORM_DENSE` or the fully specified blocked version below, not a method-specific unresolved helper. Exact duplicate rows from different source examples remain eligible pairs. A self pair is excluded by index, not by zero distance. The author's small loss helper uses exponentiation followed by mean and log; log-sum-exp preserves that objective while avoiding underflow. [Pinned loss file](https://github.com/SsnL/align_uniform/blob/78ccdb19af60126564ef60c84443722ae2fda28d/align_uniform/__init__.py).

For two antipodal unit vectors, $\widehat{\mathcal U}_t=-4t$. Including self pairs gives $\log[(1+\exp(-4t))/2]$, a different objective. For identical rows, uniformity is zero; the derivative of every squared distance is also zero at exact collapse. The objective alone is not a promise that optimization escapes every collapsed stationary point. Normalization also projects radial gradients away, so inspect the gradient after normalization rather than assuming each nonzero feature-space derivative causes an update.

### 2. Build, train and consume an encoder

The source STL-10 example uses a small AlexNet-style encoder. For $64\times64$ inputs, its five bias-free $3\times3$ convolutions have stride one, padding one and channels $3,96,192,384,384,192$; each has Batch Normalization and ReLU. Max pooling with kernel three and stride two follows convolutions one, two and five, leaving $192\times7\times7$. The first two dense layers have width 4096, no bias, Batch Normalization and ReLU. The final biased projection has width $d$, followed by row normalization. Initialize convolution and dense weights from a zero-mean normal distribution with standard deviation 0.02, dense biases to zero, and normalization scale/bias to one/zero. [Pinned encoder](https://github.com/SsnL/align_uniform/blob/78ccdb19af60126564ef60c84443722ae2fda28d/examples/stl10/encoder.py).

`encoder.raw_projection` implements that layout up to its last affine output; `encoder.pre_projection` returns the second 4096-dimensional dense activation. Both share the same parameters. The following single-device caller uses one combined forward for both views, as in the source. The source also wraps the encoder in DataParallel; a new distributed implementation must specify local versus synchronized Batch Normalization and keep its checkpoint buffers consistent. It cannot assume that splitting a batch preserves training behavior.

```text
FIT_DIRECT(data, encoder, cfg, optional_resume, preserve_initial_weights=False):
    # cfg fixes augmentation, preprocessing, sampling, epochs, pair backend and probe layer.
    if optional_resume exists:
        restore encoder parameters and buffers, all momentum buffers,
                epoch, next_batch, data order, augmentation/random states
    else:
        if not preserve_initial_weights:
            initialize encoder as specified above
        velocity[p] = zeros_like(p) for each trainable parameter p
        epoch = 0; next_batch = 0
    for epoch from restored epoch to cfg.epochs-1:
        lr = cfg.initial_lr * 0.1 ** count(m <= epoch for m in cfg.milestones)
        encoder.train_mode()
        for sources in declared shuffled data order, starting at next_batch:
            B = length(sources)
            require B >= 2               # check before BatchNorm updates or forward
            view1 = [augment(s, independent_rng_1) for s in sources]
            view2 = [augment(s, independent_rng_2) for s in sources]
            H = encoder.raw_projection(concat(view1, view2, row_axis))
            loss, metrics = DIRECT_LOSS(H, B, cfg.alpha, cfg.t,
                                      cfg.wA, cfg.wU, cfg.backend, cfg.norm_floor)
            zero_all_parameter_gradients()
            backward(loss)
            require loss and every gradient are finite
            for each trainable p:
                g = gradient[p] + cfg.weight_decay*p
                velocity[p] = cfg.momentum*velocity[p] + g
                p = p - lr*velocity[p]
            require all parameters, velocities and encoder buffers are finite
            advance next_batch and data/random state
            save resumable state only after a complete update, when requested
        next_batch = 0
    return encoder, architecture, input/feature contracts and cfg.norm_floor

FIT_FROZEN_PROBE(encoder, labeled_train, validation, cfg):
    encoder.eval_mode()                   # freeze BatchNorm behavior as well as gradients
    Hdim = 4096 if cfg.layer == pre_projection else cfg.projection_dimension
    W = uniform(-1/sqrt(Hdim), 1/sqrt(Hdim), shape=[Hdim, cfg.classes])
    b = uniform(-1/sqrt(Hdim), 1/sqrt(Hdim), shape=[cfg.classes])
    Adam state for W,b = zero first/second moments and step zero
    for epoch in 0 .. cfg.probe_epochs-1:
        lr = cfg.probe_lr * 0.2 ** count(m <= epoch for m in cfg.probe_milestones)
        for images, labels in shuffled labeled_train:
            with no_gradient:
                H = encoder.pre_projection(probe_train_transform(images))
                if cfg.layer == projection:
                    H = UNIT_ROWS(encoder.final_affine(H), cfg.norm_floor)
            logits = H @ W + b
            loss = mean(cross_entropy(logits, labels))
            update only W,b with Adam(loss, lr, beta1=0.5, beta2=0.999,
                                      epsilon=1e-8, weight_decay=0)
        evaluate validation with evaluation transforms and no parameter/buffer changes
        retain checkpoint using the predeclared validation rule
    return frozen encoder, selected W,b, layer choice, evaluation transform, cfg.norm_floor

CLASSIFY(images, bundle):
    bundle.encoder.eval_mode()
    H = bundle.encoder.pre_projection(bundle.evaluation_transform(images))
    if bundle.layer == projection:
        H = UNIT_ROWS(bundle.encoder.final_affine(H), bundle.norm_floor)
    return argmax(H @ bundle.W + bundle.b, axis=class)
```

The release trains on STL-10's train-plus-unlabeled examples. Its default direct recipe has batch size 768, 200 epochs, $\alpha=t=2$, equal loss weights, momentum 0.9 and weight decay $10^{-4}$. The configured learning rate 0.12 is multiplied by batch size divided by 256, giving 0.36 here; it drops by ten at epochs 155, 170 and 185. Views use random resized crops of size 64 with scale range 0.08–1, horizontal flips, color jitter with all four magnitudes 0.4, and grayscale probability 0.2. The released means are $(0.4408780,0.4279063,0.3867879)$ and standard deviations $(0.2682677,0.2610450,0.2686684)$. These values are source settings, not recommendations for another dataset. No warm-up is present in that caller. [Pinned training caller and transforms](https://github.com/SsnL/align_uniform/blob/78ccdb19af60126564ef60c84443722ae2fda28d/examples/stl10/main.py).

The frozen linear example defaults to the 4096-dimensional pre-projection layer, 100 epochs, batch size 128, Adam learning rate 0.001 and decay epochs 60 and 80. Its training transform is a size-64 random resized crop plus flip; evaluation resizes to 70 then center-crops to 64. The published script prints test accuracy each epoch. The report's separate validation-based checkpoint choice is an engineering correction to prevent test-driven model selection, not an assertion about how the original paper selected every checkpoint. The released encoder-only save is sufficient for feature extraction, but not exact training continuation; the fuller state above is proposed. [Pinned probe caller](https://github.com/SsnL/align_uniform/blob/78ccdb19af60126564ef60c84443722ae2fda28d/examples/stl10/linear_eval.py).

The consuming distinction is concrete: a probe with the default layer needs 4096 inputs, while the normalized output typically has 128. Loading a 128-column classifier onto the earlier layer is not merely a metric change. In training, concatenating two views of each source into interleaved order and then splitting halves breaks the row correspondence; the caller deliberately uses all first views followed by all second views.

### 3. Preserve the separate queue-based source variant

The author's later Momentum Contrast fork combines independently selectable contrastive, alignment and uniformity weights. Its default is $3\mathcal A_2+\mathcal U_3$, with no contrastive term, and includes intra-query pairs. The fork explicitly disclaims being the code used for the conference results. Its defaults and later ImageNet results must not be merged into the conference recipe. [Pinned README](https://github.com/SsnL/moco_align_uniform/blob/7ff7bfb1df1473936c8da880028d31dac40afbaf/README.md).

Let $Q$ be the current local query batch of $b$ unit vectors, $K^+$ the detached matching keys, and $R$ a snapshot of $n$ old queue vectors. Uniformity uses every query/queue pair, optionally supplemented with unique query/query pairs. Its denominator is $bn$ or $bn+b(b-1)/2$, respectively. Queue/key endpoints have no gradient; both endpoints of a query/query pair do. Neither objective is the symmetric two-view loss above. Each distributed worker computes its own logarithm; averaged worker gradients optimize the average of those local log losses.

`all_ranks_report` is a Boolean AND reduction that returns the same decision on every rank; a false result makes all ranks abort and restore the last complete checkpoint before another step. `all_rows_finite_and_norms_above` computes the same row norms as `UNIT_ROWS` and returns true only when all entries and all computed norms are finite and every norm exceeds the floor. A finite input alone is insufficient because squaring its entries can overflow. The distributed configuration and collective sequence are identical across ranks. These numerical guards are a tutorial addition to the source, not a claim that the release implements transactional recovery. An unexpected process or device failure requires aborting the distributed job, not retrying one worker in place. The host owns the ordinary ResNet encoder and shuffle/unshuffle Batch Normalization described in the [Momentum Contrast report](moco-2020-momentum-contrast.md). Here `SHUFFLED_KEYS` is expanded: gather all key images in rank order, broadcast one permutation, give each rank its assigned permuted slice, run its key encoder without gradients in training mode, gather outputs, invert the permutation, and return that rank's original matching rows. This changes Batch Normalization grouping without detaching or reordering query identities.

```text
INITIALIZE_QUEUE_HOST(query_encoder, n, dimension, norm_floor):
    require all_ranks_report(n and dimension are positive integers and norm_floor > 0
                             and query_encoder.declared_output_dimension == dimension)
    key_encoder = deep_copy(query_encoder)     # distinct parameters and buffers
    disable_parameter_gradients(key_encoder)
    raw_queue = normal_random(shape=[n, dimension])
    require all_ranks_report(all_rows_finite_and_norms_above(raw_queue, norm_floor))
    queue = UNIT_ROWS(raw_queue, norm_floor)
    pointer = 0
    host = {query: query_encoder, key: key_encoder, queue: queue,
            pointer: integer_buffer(pointer), norm_floor: norm_floor}
    for state_ref in host.query.parameters + host.key.parameters + host.query.buffers + host.key.buffers + [host.queue, host.pointer]:
        copy_in_place(state_ref, broadcast(rank_zero_value(state_ref)))
    return host                            # identical initial state on every rank

QUEUE_LOSSES(Q, Kplus, R, alpha, t, tau, include_intra):
    require Q,Kplus,R have unit rows; Kplus and R are detached
    require row_count(Q) == row_count(Kplus) and row_count(R) > 0
    A = ALIGN(Q, Kplus, alpha)
    S = [-t*sum((Q[i]-R[j])**2) for all i in Q and j in R]
    if include_intra:
        append -t*sum((Q[i]-Q[j])**2) for each i<j to S
    U = logsumexp(S) - log(length(S))
    C = 0
    for i in 0 .. row_count(Q)-1:
        positive = dot(Q[i], Kplus[i]) / tau
        alternatives = [dot(Q[i], R[j])/tau for all j]
        C += logsumexp([positive] + alternatives) - positive
    return A, U, C / row_count(Q)

QUEUE_STEP(host, first_views, second_views, cfg):
    gather local batch sizes and require on every rank that they are equal and positive
    gB = sum(gathered_batch_sizes); n = row_count(host.queue)
    local_ok = (cfg.norm_floor == host.norm_floor
                and host.query.declared_output_dimension == host.key.declared_output_dimension
                and host.query.declared_output_dimension == column_count(host.queue)
                and n > 0 and n % gB == 0 and host.pointer % gB == 0
                and cfg.alpha >= 1 and cfg.t > 0 and cfg.tau > 0
                and nonnegative cfg.wA,cfg.wU,cfg.wC with positive total)
    require all_ranks_report(local_ok)
    for buffer in host.query.buffers + host.key.buffers + [host.queue, host.pointer]:
        copy_in_place(buffer, broadcast(rank_zero_value(buffer)))
    host.query.train_mode(); host.key.train_mode()
    raw_Q = host.query(first_views)
    require all_ranks_report(all_rows_finite_and_norms_above(raw_Q, cfg.norm_floor))
    Q = UNIT_ROWS(raw_Q, cfg.norm_floor)
    with no_gradient:
        for matching parameters q,k:
            k = cfg.ema*k + (1-cfg.ema)*q    # before key forward; not an optimizer update
        all_images = gather(second_views, rank_order)
        perm = broadcast_random_permutation(length(all_images))
        local_images = rank_slice(all_images[perm])
        raw_keys = host.key(local_images)
        require all_ranks_report(all_rows_finite_and_norms_above(raw_keys, cfg.norm_floor))
        shuffled_keys = UNIT_ROWS(raw_keys, cfg.norm_floor)
        all_keys = gather(shuffled_keys, rank_order)
        Kplus = rank_slice(all_keys[inverse(perm)])
    R = detached_copy(host.queue)           # immutable loss snapshot
    A,U,C = QUEUE_LOSSES(Q, Kplus, R, cfg.alpha, cfg.t, cfg.tau, cfg.include_intra)
    loss = cfg.wA*A + cfg.wU*U + cfg.wC*C
    require all_ranks_report(is_finite(loss)); otherwise abort and restore all ranks
    with no_gradient:
        new_keys = gather(Kplus, rank_order)
        gB = row_count(new_keys); n = row_count(host.queue)
        require n % gB == 0 and host.pointer % gB == 0
        host.queue[host.pointer:host.pointer+gB] = new_keys
        host.pointer = (host.pointer + gB) % n
    zero_query_gradients()
    backward(loss); average_query_gradients_across_ranks()
    require all_ranks_report(all_query_gradients_are_finite)
    update_query_parameters_with_declared_SGD_and_epoch_schedule()
    require all_ranks_report(all_parameters_buffers_and_optimizer_state_are_finite)
    return loss, host                       # key buffers/queue/pointer changed too

FIT_QUEUE(data, query_encoder, cfg, optional_checkpoint=None):
    initialized_host = INITIALIZE_QUEUE_HOST(query_encoder, cfg.queue_length,
                                             cfg.dimension, cfg.norm_floor)
    initialize declared distributed sampler
    if optional_checkpoint exists:
        require every rank agrees that architecture, objective, data/view contract,
            total epoch horizon, schedule, rank count and batch layout match the saved cfg
        restore rank-zero query/key parameters and buffers, queue, pointer and norm_floor
            into initialized_host; broadcast each restored tensor in place to all ranks
        restore query SGD momentum buffers on every rank
        restore this rank's sampler and all data/augmentation/random states
        start_epoch = optional_checkpoint.next_epoch
    else:
        initialize query SGD momentum buffers to zero
        start_epoch = 0
    for epoch in start_epoch .. cfg.epochs-1:
        set sampler epoch; set query learning rate from cfg.schedule
        for equal-size rank batches, dropping an incomplete final batch:
            make two independent declared views of each source
            QUEUE_STEP(initialized_host, first_views, second_views, cfg)
        after all ranks complete successfully, save rank-zero encoder parameters,
            canonical rank-zero buffers, queue, pointer, norm_floor, SGD state,
            next_epoch=epoch+1 and cfg, plus each rank's sampler and all random states
            # These checkpoints are at completed epoch boundaries, not arbitrary batches.
    synchronize all ranks at completion
    exported_encoder = deep_copy(rank_zero_query_parameters_and_buffers)
    strip its projection if the requested output is the backbone feature
    set exported_encoder to evaluation mode
    return exported_encoder and complete continuation state
```

Initialization broadcasts all parameters and buffers, including the queue and pointer. Each step then broadcasts rank-zero buffers before local train-mode forwards, matching the inherited distributed wrapper; local current-batch statistics still differ. Query parameters stay synchronized through averaged updates. Export uses rank-zero query buffers, and the explicit epoch-boundary restore branch reinstates the same canonical state, optimizer and each rank's data/random state before resuming this policy. The resume caller rejects a changed objective, schedule horizon or distributed batch layout; adapting those requires a separately declared continuation experiment. These operations are distinct from synchronizing the current-batch statistics. On a failed finite check, discard the partial step and restore both encoders, their buffers, queue, pointer and optimizer from the last complete checkpoint. Declared dimensional/divisibility prerequisites are checked before key updates; initialization has already validated the queue width. Collective failure aborts all workers, including those whose own values remain finite. The SGD update is the same momentum recurrence expanded in `FIT_DIRECT`, applied only to the query parameters after rank averaging. The source caller uses ResNet-50, dimension 128, queue length 65,536, momentum coefficient 0.999 for the key encoder, 200 epochs, learning rate 0.03, SGD momentum 0.9 and weight decay $10^{-4}$. The per-node batch default is 128, divided across local processes. Step decay by ten at 120 and 160 is the default; cosine decay, a projection multilayer perceptron, and stronger augmentation are independently enabled flags. Key Batch Normalization buffers change through its forward; they are not updated by the parameter averaging formula. The source enqueues before backward using a detached queue clone; moving enqueue later is safe only if the exact same old snapshot is consumed. [Pinned builder](https://github.com/SsnL/moco_align_uniform/blob/7ff7bfb1df1473936c8da880028d31dac40afbaf/moco/builder.py), [pinned caller](https://github.com/SsnL/moco_align_uniform/blob/7ff7bfb1df1473936c8da880028d31dac40afbaf/main_moco.py).

For one query, two queue keys and no intra-query pairs, the denominator is two. The queue need not represent independent current-encoder draws; staleness and initial random entries matter. With two local queries, adding one intra-query pair changes the denominator from $2n$ to $2n+1$, not $2n+2$. With two workers, averaging $\log a$ and $\log b$ gives $\log\sqrt{ab}$, not $\log[(a+b)/2]$. Changing the number of ranks can therefore change pair composition and the reduction even at the same total batch size. In the next step, the newly stored keys become old queue candidates; they must not receive retroactive gradients.

### 4. Compute the exact pair objective with bounded pair workspace

This proposed implementation retains the dense objective and its first derivative. It reduces pair workspace, not quadratic arithmetic. `blocks` partitions row indices into contiguous ascending ranges without overlap. A standard custom vector-Jacobian product lets the forward return a scalar attached to `X` while the backward explicitly supplies its gradient. The backward must not be replaced with detached chunk losses.

```text
UNIFORM_BLOCKED(X, t, block_size):
    require row_count(X) >= 2 and block_size >= 1 and t > 0
    L = -infinity; count = 0
    without recording pair-operation graphs:
        for each ordered block pair (a,b) with a <= b:
            scores = []
            for i in block[a], j in block[b]:
                if i < j:
                    append -t*sum((X[i]-X[j])**2) to scores
            if scores is nonempty:
                L = logaddexp(L, logsumexp(scores))
                count += length(scores)
    require count == row_count(X)*(row_count(X)-1)/2
    save X, t, block_size, L for the custom backward
    return attached_scalar(L - log(count), backward=UNIFORM_BLOCKED_BACKWARD)

UNIFORM_BLOCKED_BACKWARD(upstream, X, t, block_size, L):
    G = zeros_like(X)
    for each ordered block pair (a,b) with a <= b:
        for i in block[a], j in block[b]:
            if i < j:
                delta = X[i]-X[j]
                weight = exp(-t*sum(delta**2) - L)
                v = upstream * (-2*t) * weight * delta
                G[i] += v; G[j] -= v
    return gradient_for_X=G                 # t fixed; no encoder re-forward
```

The caller is `DIRECT_LOSS` with `pair_backend` bound to this routine and a fixed block size. Its returned gradient flows through `UNIT_ROWS` and the original combined encoder forward into the same SGD update. Saving the feature matrix and recomputing only distances avoids extra Batch Normalization updates. Keeping every chunk's ordinary differentiation graph would not provide the same memory claim. This construction retains $O(B^2d)$ work and $O(Bd)$ saved features plus block workspace; higher-order differentiation and actual accelerator speed are not established here.

For rows $e_1,e_1,-e_1$, the pair energy is $(1+2\exp(-4t))/3$. Splitting them into a two-row block and a singleton must still include the two cross-block pairs. Averaging the first block's uniformity with an undefined singleton loss is wrong. In the backward, every pair contributes opposite feature-space vectors to its two endpoints; detaching one endpoint preserves the scalar value but changes the encoder update. On the three-row example, the antipodal derivatives are radial and vanish after unit normalization; a non-antipodal three-point example is needed to observe a nonzero projected gradient.

## Use and adapt the method

Use the direct objective when paired views express the intended invariance and normalized geometry is appropriate for the output. Use the metrics to diagnose a fixed representation and view process, together with a task-relevant held-out probe. For retrieval, sequences, graphs or scientific measurements, decide whether the positive operation preserves the needed target before importing image augmentations. Two neighboring sentences can differ semantically; two crops can remove the object; graph edits can change the property being predicted. Low alignment loss then rewards discarding information the application needs.

Keep the following controls separate when comparing modifications:

| Change | What remains comparable | Initialization and training action | Diagnostic |
|---|---|---|---|
| Dense to exact blocked reduction | Same pairs, scalar and first derivatives | Reuse all weights, optimizer state and schedule | Compare pair counts, scalar and normalized-feature gradients on the same inputs |
| Increase batch size or change rank count | Architecture and view process can remain fixed | Retune peak learning rate and check Batch Normalization; gradient accumulation does not create cross-microbatch pairs | Separate pair-set change from optimizer and normalization change |
| Change $t$ versus change $w_U$ | Same encoder and source pairs | Hold one fixed when varying the other; restart each arm from the same state | Inspect concentration of pair weights, per-term gradient norms and transfer |
| Use a detached queue | Representation dimension can stay fixed | Copy query weights into a distinct key encoder; initialize queue and pointer; set key momentum and queue length | Compare stale-key age, queue warm-up, query-only gradients and final probe |
| Pool both views into one uniformity set | Positive alignment term can stay fixed | No weight conversion; preserve optimizer state for a controlled continuation or reset all arms together | Positive partners now also repel; compare with separate within-view losses |
| Change projection width | Earlier features can be retained | Use the construction below; retune geometric scale and update size jointly | Compare old-feature probe, projection norms and gradient received by new coordinates |

For a wider final projection, preserving the earlier network is straightforward; preserving its normalized output while enabling new coordinates is not automatic. Let the old affine map have weight shape $H\times d$ and bias $d$. The added dimensions receive a small nonzero initialization, while all earlier weights and buffers are copied. This is a proposed controlled starting point, not a universal initialization scale.

```text
WIDEN_AND_RESUME(old_encoder, new_dimension, epsilon, training_data, cfg):
    require new_dimension > old_encoder.output_dimension and epsilon > 0
    new_encoder = copy all earlier parameters and buffers from old_encoder
    H = old_encoder.final_weight.row_count
    r = new_dimension - old_encoder.output_dimension
    new_columns = normal_random([H,r]) * epsilon / sqrt(H)
    new_encoder.final_weight = concat_columns(old_encoder.final_weight, new_columns)
    new_encoder.final_bias = concat(old_encoder.final_bias, zeros(r))
    new_encoder.output_dimension = new_dimension
    # This adaptation resets the schedule and all momentum buffers, not only new columns.
    cfg.projection_dimension = new_dimension
    require cfg.initial_lr > 0 and cfg.t > 0
    require cfg.wA >= 0 and cfg.wU >= 0 and cfg.wA+cfg.wU > 0
    # cfg already supplies the explicitly chosen trial settings and epoch horizon.
    return FIT_DIRECT(training_data, new_encoder, cfg, optional_resume=None,
                      preserve_initial_weights=True)
```

The raw earlier-layer output is initially preserved in evaluation mode. The normalized projection is perturbed by the new coordinates; the distortion depends on their norm relative to the old output. Measure that ratio before deciding whether to lower the proposed $\epsilon$. Padding with exact zeros would preserve all old pair similarities initially, but under the squared-distance losses the new coordinate derivatives are also zero when every new coordinate is zero. Random nonzero columns break that invariant subspace. The original probe on the earlier layer can remain dimensionally valid; a projection probe must be refitted. Reducing width has no general function-preserving inverse.

A useful comparison distinguishes the original architecture with its original recipe, the modified architecture under that same recipe, and the modified architecture after matched-budget tuning. When additional tuning is material, give the original architecture the same opportunity. Record whether training restarts or continues, the optimizer-state policy, the total number of examples and updates, and the evaluation layer. No universal learning-rate multiplier follows from adding projection dimensions.

## Specific limits and candidate improvements

**Incorrect invariance removes useful information.** Alignment uses the declared positive relation even when it changes the task label. A concrete improvement is to restrict the view generator using known task constraints, or train with multiple separately weighted positive relations. Preserve relation identity, compute a separate alignment mean per relation, and combine those means with explicit weights; pooling all pairs instead would silently weight frequent relations more. Initialize from the same encoder, keep the marginal sampling policy fixed if possible, and compare label preservation and held-out transfer before attributing gains to geometry. Where a reliable positive relation is missing, this remains a data/semantics dependency rather than a complete recommendation.

**Uniform repulsion can separate examples that should remain related.** A candidate modification is an explicit pair eligibility mask based on reliable relation metadata. For each within-view pair, include its Gaussian score only if eligible; subtract the logarithm of the eligible-pair count; reject a batch with no eligible pairs or skip that term under a declared policy. The backward uses the same eligible set. Keep the original all-pairs arm as a control. This changes the target distribution and removes the original uniform-sphere argument; it must not be described as estimating the same uniformity more accurately. If metadata is unavailable, inventing pseudo-label exclusions can reinforce initial mistakes.

**Finite sample geometry and global semantics are different.** Uniformity compares distances without knowing which semantic grouping should be linearly readable. Four equally spaced points can support an adjacent-versus-adjacent class split or an alternating split with the same geometry, but different linear separability. A concrete diagnostic improvement is to save a fixed held-out view sample, compute its full pair reduction with the blocked algorithm, and evaluate a declared earlier-layer and output-layer probe. Hold dimension, $t$, preprocessing and sample size fixed; otherwise even uniform reference values change. Do not select a model solely because it occupies the lower-left corner of an alignment/uniformity plot.

**Quadratic pair work limits large-batch estimation.** The blocked construction solves pair workspace growth while retaining quadratic work. Sampling pairs is another independently selectable approximation: sample uniformly from eligible unordered index pairs, estimate the energy mean, then take its logarithm. This does not make the logged estimate or its gradient unbiased for the full logged objective. Declare pair count and sampling policy, share sampled pairs across compared configurations where appropriate, and compare against the exact blocked calculation on the same fixed feature sample. Neither random subsampling nor ordinary gradient accumulation should be reported as exact full-batch uniformity.

## Remaining gaps and sources

The report establishes implementable direct losses, the later queue variant, and precisely labeled adaptations. It does not establish model accuracy, numerical parity with historical checkpoints, accelerator performance, or a complete reproduction of the original depth and sentence pipelines. In particular, the public compact example is insufficient to settle every reduction and training detail of the original sentence experiment. Its poorer results are preserved as evidence against universal transfer claims.

Source reconciliation uses the positive distance objective and the actual unique-pair reduction from Figure 5 and the author code. Supplement expressions with an ordered-pair summation but an unordered-pair count need explicit interpretation: changing only a constant normalizer shifts the logged scalar without changing feature gradients, whereas double-counting only the intra-query component changes its weight relative to queue pairs. These are not the same discrepancy. No published implementation was executed.

Primary entry points are the [conference page and supplement](https://proceedings.mlr.press/v119/wang20k.html), [corrected v10](https://arxiv.org/html/2005.10242v10), [direct-loss implementation pin](https://github.com/SsnL/align_uniform/tree/78ccdb19af60126564ef60c84443722ae2fda28d), and [queue implementation pin](https://github.com/SsnL/moco_align_uniform/tree/7ff7bfb1df1473936c8da880028d31dac40afbaf). External findings and existing reports are reused only for the qualifications stated above. The corrected rate and ancillary proof concern do not change the existing SimCLR report's already qualified asymptotic decomposition, so that report remains unchanged.

## Review status

Document acceptance is separate from implementation execution and measured benefit.
