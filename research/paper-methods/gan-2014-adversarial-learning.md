# Method study: Generative Adversarial Nets

## Conclusion and scope

A generative adversarial network (GAN) learns a sampler by passing a discriminator's input gradients into a generator. Its defining engineering object is the coupled learning procedure: the two losses, gradient ownership, update order, sampling, and state must be specified together. Replacing a network block while keeping an unsuitable balance between these updates can change both the available gradient and the opponent that produces it.

The supplied nine-page manuscript is **Goodfellow et al., arXiv:1406.2661v1, 10 June 2014**, titled *Generative Adversarial Nets* internally. Its ideal optimum is distribution matching; its theorem does not guarantee convergence of finite neural networks under the actual training recipe. The practical non-saturating generator objective is already in the original paper. Batch normalization, Adam, Wasserstein critics and gradient penalties belong to later variants. [P1, §§3–6](https://arxiv.org/abs/1406.2661v1)

This guide teaches a complete sequential, non-saturating construction, distinguishes it from the published minimax algorithm and pinned code, and develops conditional generation, continuous-vector completion, network edits and a concrete regularized alternative. It provides procedures, not reproduced scores. No method code, training, dataset fitting or benchmark evaluation was executed.

Use the method when representative training samples are available, the generator can produce the required output, and a useful discriminator gradient can reach its parameters. A discriminator score is not an application-class label, a normalized data likelihood, a calibrated uncertainty measure or a privacy guarantee. Treat unknown empirical benefit as an open comparison, rather than leaving otherwise implementable changes unspecified.

## Method coverage and reading map

| Component | Treatment and engineering consequence |
| --- | --- |
| Learned sampler and separate discriminator | Full construction, objectives, gradient paths, parameter/state ownership and generation. |
| Minimax versus non-saturating learning | Both losses and derivatives; the main tutorial uses non-saturating learning. Their updates are not interchangeable. |
| Alternation and published implementations | Explicit sequential algorithm and separate simultaneous variant; class weighting and code settings are reconciled. |
| Multilayer perceptron (MLP), maxout and dropout | Needed inherited operations are defined; the original MNIST dimensions are a concrete construction. |
| Convolutional demonstration | Original generator geometry and a complete declared convolutional adaptation; historical discriminator configuration is distinguished from the selected replacement. |
| Distribution optimum and convergence | Result with its support and optimization assumptions; subsequent work limits the practical inference. |
| Sampling, interpolation and Parzen evaluation | Complete output and estimator definitions; historical results are not treated as exact generator likelihood. |
| Conditional and cross-domain use | Both players receive conditions; a continuous-vector completion procedure reaches final physical-unit outputs. Discrete sampling is an invalid direct mapping. |
| Further extensions in §7 | A bounded inverse mapper and feature reuse are explained. The paper proposes rather than implements a universal conditional family and semi-supervised algorithm; no unstated supervision or complete new method is attributed to it. |

The main tutorial is a teaching variant. Exact historical dependency behavior, stopping checkpoint and Toronto Face Database fold-specific runs are not fully reconstructed. Those limits prevent a claim of numerical reproduction, not implementation of the adversarial mechanism.

## Construction and development

### What changed from the closest relevant predecessors

Noise-contrastive estimation (NCE) already learned a generative density through discrimination. With equally frequent data and fixed-noise samples, it uses a classifier whose logit is the difference between the model log-density and known noise log-density. It estimates an explicit, possibly unnormalized density and its normalizing parameter. GAN instead learns a separate discriminator and changes the competing sample distribution through a differentiable generator. Learning a classifier is inherited; using its derivative to train an implicit sampler against an evolving opponent is the consequential change. This is a functional predecessor comparison, not an exhaustive priority claim. [R1, §2, equations 3–9](https://proceedings.mlr.press/v9/gutmann10a/gutmann10a.pdf)

The original paper also contrasts its one-pass sampler with generative Markov-chain methods, and discusses contemporary variational models. Backpropagation, rectified activations, maxout, dropout and momentum are not new GAN inventions. Removing a sampling chain does not remove optimization difficulty: coordination of the two learners replaces part of the earlier computational burden. Nor does an implicit sampler automatically provide an encoder from observations to latent variables. [P1, §§2, 6–7](https://arxiv.org/abs/1406.2661v1)

### What the figures actually show

The original has no modern layer-by-layer architecture diagram. Figure 1 on page 3 is a conceptual distribution-and-mapping diagram; Algorithm 1 on page 4 supplies the training loop. Both were visually inspected, as were Figures 2–3 and Tables 1–2.

- In Figure 1, the black dotted curve is the data distribution, the green curve is the generated distribution, and the blue dashed curve is the discriminator. The lower horizontal axis contains latent values; arrows map them to the upper data axis. Unequal spacing after mapping illustrates a changed density, not a second network or a reconstruction path. Panel b updates the discriminator with the generator held fixed; panel c changes the mapping using its gradient. Panel d is an ideal matched distribution with discriminator probability one half. The ellipsis does not establish a finite convergence rate.
- Algorithm 1 repeats discriminator optimization before sampling again for the generator. The text uses $p_z$ for the prior; the algorithm prints $p_g(z)$. The tutorial resolves this as the prior $p_z$, not as an instruction to sample latent variables from the learned data distribution. The caption reports $k=1$ in the experiments; the update rule permits momentum.
- Figure 2 has separate MNIST, face, fully connected CIFAR-10 and convolutional CIFAR-10 panels. The yellow-bordered rightmost columns are nearest training examples, not additional generated samples. The remaining examples are described as random draws. This supports qualitative feasibility, not a comprehensive memorization test.
- Figure 3 linearly interpolates latent coordinates and displays generated digits. For endpoints $z_0,z_1$, the operation is $G((1-t)z_0+t z_1)$ for selected $t\in[0,1]$. Intermediate latents need not have the training prior's distribution; a smooth strip does not demonstrate coverage of every data mode.
- Table 2 separates training, inference, sampling and evaluating density. Its inference row does not give the base generator a learned inverse. The additional inverse network remains a separate procedure.

Later diagrams also matter to the comparison. The conditional GAN diagram sends the condition into both networks; conditioning only the generator is not that construction. The Deep Convolutional GAN (DCGAN) diagram maps a latent vector through a projected $4\times4$ representation and repeated spatial upsampling to $64\times64$ images; its normalization and optimization changes accompany that architecture. Mescheder et al.'s phase portraits distinguish rotating dynamics from contraction under particular regularizers; they are illustrative systems, not measured trajectories of the 2014 networks. [R2, Fig. 1](https://arxiv.org/abs/1411.1784v1), [R3, Fig. 1 and §§3–4](https://arxiv.org/abs/1511.06434v2), [R5, Figs. 2–3](https://proceedings.mlr.press/v80/mescheder18a/mescheder18a.pdf)

## Objectives, evidence and possible causes

Let $x\sim p_{\mathrm{data}}$ be a real observation, $z\sim p_z$ an independent latent draw, $G_\theta(z)$ a generated observation, and $a_\psi(x)$ the discriminator logit. Its probability output is $D_\psi(x)=\sigma(a_\psi(x))$, with $\sigma(a)=1/(1+\exp(-a))$. The parameters $\theta$ and $\psi$ are disjoint. The original game is

$$
\min_\theta\max_\psi V(\theta,\psi),\qquad
V=\mathbb E_x[\log D_\psi(x)]+\mathbb E_z[\log(1-D_\psi(G_\theta(z)))].
$$

For a fixed generator and unrestricted discriminator, pointwise maximization gives

$$
D^*(x)=\frac{p_{\mathrm{data}}(x)}
{p_{\mathrm{data}}(x)+p_g(x)},\qquad
\max_D V=-\log4+2\operatorname{JSD}(p_{\mathrm{data}}\Vert p_g).
$$

Here $\operatorname{JSD}$ denotes Jensen–Shannon divergence. The discriminator formula applies on the union of the two supports; outside it, the ratio is undefined and the objective imposes no value. Equality identifies the generated distribution, not unique network weights or a unique latent correspondence. Proposition 2 reasons in distribution space with an optimal discriminator and sufficiently small improving distribution updates. Finite parameterized networks and finite inner loops do not satisfy those assumptions automatically. [P1, §4](https://arxiv.org/abs/1406.2661v1)

For implementation, define stable softplus by $\operatorname{sp}(a)=\max(a,0)+\log(1+\exp(-|a|))$. For real logits $r_i$ and fake logits $f_i$, use separate class means:

$$
L_D=\frac1{m_r}\sum_{i=1}^{m_r}\operatorname{sp}(-r_i)
+\frac1{m_f}\sum_{i=1}^{m_f}\operatorname{sp}(f_i),\qquad
L_G^{\mathrm{sat}}=-\frac1{m_g}\sum_{i=1}^{m_g}\operatorname{sp}(f_i),\qquad
L_G^{\mathrm{ns}}=\frac1{m_g}\sum_{i=1}^{m_g}\operatorname{sp}(-f_i).
$$

All three are minimized with respect to their owning parameters. The first generator loss is the minimax term; the second is the practical non-saturating alternative in §3. Its gradient multiplier with respect to a fake logit is $\sigma(f)-1$, compared with $-\sigma(f)$ for the saturating loss. At $f=-10$, these are approximately $-0.99995$ and $-0.0000454$. This hand calculation explains a stronger logit-level signal. It does not guarantee a useful $\nabla_x a_\psi(x)$ or generator Jacobian. Do not describe the practical non-saturating trajectory as exact descent on the optimized Jensen–Shannon expression.

### What the historical results establish

Table 1 reports Parzen-window test log scores of $225\pm2$ on MNIST and $2057\pm26$ on the Toronto Face Database. On MNIST, the listed deep generative stochastic network has $214\pm1.1$; on faces, the listed stacked contractive autoencoder has $2110\pm50$. Thus the GAN is not best on both listed columns. MNIST errors are standard errors across test examples; face errors are across folds, with bandwidth selected separately on each fold's validation data. They are not seed-to-seed training uncertainty. The MNIST comparison uses real-valued images, not a binary likelihood task. No quantitative CIFAR-10 result is supplied in that table. [P1, Table 1 and §5](https://arxiv.org/abs/1406.2661v1)

The paper establishes that the adversarial procedure can produce recognizable samples in its settings. It does not isolate the contribution of adversarial learning from capacity, activations, dropout, architecture and tuning. The reported non-saturating replacement has a derivable gradient effect; the paper does not provide a matched ablation showing how much of each reported score it caused.

Later research changes the engineering interpretation:

| Question | Inspected evidence and resulting decision |
| --- | --- |
| Does the ideal divergence provide a useful parameter gradient? | WGAN's parallel-line example has discontinuous Jensen–Shannon divergence as one line approaches another, while Wasserstein distance changes with their separation. This identifies a support/geometry issue, not merely too little training. A Wasserstein critic changes the objective and needs a Lipschitz constraint; deleting the sigmoid alone is insufficient. [R4, Example 1, §3](https://proceedings.mlr.press/v70/arjovsky17a/arjovsky17a.pdf) |
| Does alternating optimization guarantee convergence? | Mescheder et al. give counterexamples and analyze regularized dynamics under specified assumptions. Their non-saturating example behaves differently from the minimax example; neither supports a blanket claim that every practical GAN must diverge. Use regularization and update diagnostics conditionally. [R5, §§2–4](https://proceedings.mlr.press/v80/mescheder18a/mescheder18a.pdf) |
| Must the discriminator's numeric learning rate always be larger? | Two Time-Scale Update Rule (TTUR) theory requires conditions on update sequences, noise, stability and bounded iterates. Appendix A5 explains that gradient magnitudes, objectives and architecture also determine perturbations. Tune the two rates independently; a fixed ratio of finite constant rates is not the theorem. [R6, §2 and Appendix A5](https://arxiv.org/abs/1706.08500v6) |
| Did later convolutional success validate the 2014 recipe unchanged? | DCGAN jointly changes architecture, activation, normalization, initialization and optimizer settings. Its result supports a coupled recipe in its tested settings, not attribution to a single change or automatic transfer of its settings. [R3, §§3–4](https://arxiv.org/abs/1511.06434v2) |
| Does a high Parzen score or a nonidentical nearest neighbor establish distribution quality? | Theis et al. show counterexamples to both interpretations. Keep the historical estimator explicit and assess the intended application's quality and coverage separately. [R7, §§3.4–3.5](https://arxiv.org/abs/1511.01844v3) |

## Implement the core method

### 1. Fix representation and construct the networks

Use vectors $x\in[0,1]^{784}$ for the MNIST teaching example, flattened from $28\times28$ images in one recorded axis order. Retain real-valued intensity targets; do not silently binarize them. Fit any data-derived initialization on the training split only. The pinned configuration selects the first $50{,}000$ training images and uses the next $10{,}000$ for validation. These are historical choices, not a required split for other tasks. [C1, mnist.yaml](https://github.com/goodfeli/adversarial/blob/1720041f51efcb92df61d1638f1a74aea2ae74c2/mnist.yaml)

The generator samples $z\in\mathbb R^{100}$ with independent coordinates uniform on $[-\sqrt3,\sqrt3]$, then applies affine layers with widths $100\to1200\to1200\to784$, rectified linear unit (ReLU) activations after the first two, and sigmoid at the output. The prior has unit variance per coordinate; replacing it with uniform $[-1,1]$ changes the input scale. In batch notation, an affine operation is $H W+b$ with $W$ shaped input-width by output-width and $b$ broadcast across examples. A rectifier is $\max(0,h)$. Do not add Bernoulli pixel sampling after the output: the displayed real-valued generator sample itself is the model output.

The discriminator uses two maxout layers, each with $240$ output units and $5$ affine pieces per unit, then one affine logit. A maxout layer first computes $B\times(240\cdot5)$ values, reshapes to $B\times240\times5$, and takes the maximum over the last dimension. Its gradient goes through a maximizing piece; choose and document one deterministic tie rule. Apply dropout to the inputs of its three affine stages with keep probabilities $0.8,0.5,0.5$. For keep probability $q>0$, replace $h$ during training with $h\odot M/q$, where independent entries of $M$ are Bernoulli with probability $q$. Evaluation uses $h$ directly. The generator has no hidden dropout in this base construction.

The code configuration supplies uniform weight ranges of $0.05$ for the generator and $0.005$ for the discriminator. The tutorial draws independently in the corresponding symmetric intervals, sets hidden and discriminator biases to zero, and initializes the generator output bias from clipped training-pixel means:

$$
\bar x_j=\frac1N\sum_{i=1}^{N}x_{ij},\quad
\tilde x_j=\min(1-\epsilon,\max(\epsilon,\bar x_j)),\quad
b_j=\log\frac{\tilde x_j}{1-\tilde x_j}.
$$

Use $\epsilon=10^{-6}$ as a declared numerical guard for this unit-range tutorial, not as a historical dependency default. Clipping precedes the logarithm. The code requests marginal-based bias initialization, but its historical helper version is not pinned here. Random hidden contributions mean this initialization does not make every generated pixel equal its empirical mean. [C1, Generator.get_noise, AdversaryCost2 and mnist.yaml](https://github.com/goodfeli/adversarial/blob/1720041f51efcb92df61d1638f1a74aea2ae74c2/__init__.py)

### 2. Choose one update semantics

The main tutorial follows Algorithm 1's order with the non-saturating generator loss. A discriminator phase updates only $\psi$; a generator phase updates only $\theta$. Freezing discriminator parameters must preserve differentiation through its input. Conversely, fake samples are detached from the generator graph in the discriminator phase.

~~~text
initialize G parameters, D parameters, separate optimizer states
initialize separate random streams and successful-update counters
choose positive phase batch sizes, discriminator steps k, and finite budget
for each outer iteration within that budget:
    save a restorable snapshot of both learners and iteration state
    repeat k times:
        draw real examples and independent latent samples
        fake = G(latent) with generator parameter gradients disabled
        real_logits = D(real, dropout active)
        fake_logits = D(detach(fake), dropout active)
        loss_D = mean(softplus(-real_logits)) + mean(softplus(fake_logits))
        differentiate loss_D only with respect to D parameters
        construct candidate D parameters and optimizer buffers without committing
        if loss, gradients, candidate parameters or buffers are nonfinite:
            restore the outer-iteration snapshot and stop for diagnosis
        atomically commit candidate D parameters, buffers and its counter
    draw fresh latent samples
    fake = G(latent) with generator gradients enabled
    fake_logits = D(fake, dropout active, D parameters held fixed)
    loss_G = mean(softplus(-fake_logits))
    differentiate through D's input into G parameters only
    construct candidate G parameters and optimizer buffers without committing
    if loss, gradients, candidate parameters or buffers are nonfinite:
        restore the outer-iteration snapshot and stop for diagnosis
    atomically commit candidate G parameters, buffers and its counter
    mark this complete pair as last-valid; keep candidates separate from it
    save the completed state at the chosen checkpoint intervals
if no outer iteration completed: return no trained model and the failure reason
persist the last completed pair and return its G with the termination status
~~~

Each discriminator update is followed by a new forward pass; the generator sees the latest discriminator. In the pseudocode, stopping for diagnosis exits the whole outer loop and reaches the guarded return path; it never continues with a generator phase after a failed discriminator phase. Clear or replace each active learner's gradient buffers before its phase. Do not obtain both parameter gradients by differentiating the sum of the two losses with respect to both networks: that changes each player's objective. A frozen opponent still performs forward work and, in the generator phase, input-gradient work.

The pinned public MNIST configuration names standard Pylearn2 stochastic gradient descent and AdversaryCost2. That cost supplies separate parameter gradients for both networks from the same pre-update graph and generated batch, uses the non-saturating generator loss, and multiplies the discriminator's real-plus-fake loss by $0.5$. It does not itself implement the sequential resampling loop above. Under simultaneous commit, compute both gradients at the old pair and apply both updates afterward. This is a separate valid teaching variant, not an algebraic rewriting of sequential alternation. The repository also contains specialized optimizers and optional switches; their existence does not mean the MNIST configuration selects them. Exact behavior of the original Pylearn2/Theano dependency versions remains a reproduction limit. [C1, mnist.yaml; AdversaryCost2.get_samples_and_objectives/get_gradients; README](https://github.com/goodfeli/adversarial/tree/1720041f51efcb92df61d1638f1a74aea2ae74c2)

```text
generator(z, G):
    h1 = max(0, z @ G.W1 + G.b1)
    h2 = max(0, h1 @ G.W2 + G.b2)
    return sigmoid(h2 @ G.W3 + G.b3)

release_style_pair(real, old_G, old_D, state):
    require count(real) > 0
    z = uniform(-sqrt(3),sqrt(3), shape=[count(real),100])
    f = generator(z, old_G)
    real_score = discriminator_logit(real, old_D, dropout_on=true)
    fake_score = discriminator_logit(f, old_D, dropout_on=true)
    LD = (mean(softplus(-real_score)) + mean(softplus(fake_score))) / 2
    LG = mean(softplus(-fake_score))       # reuses that same fake/dropout realization
    gD = gradient(LD, old_D); gG = gradient(LG, old_G)
    for (player,g) in [(D,gD),(G,gG)]:
        v_new[player] = momentum[player]*state.velocity[player] - rate[player]*g
        w_new[player] = old_weights[player] + v_new[player]
    if any loss, gradient, v_new or w_new is nonfinite: restore pre-pair state; stop
    commit both new weights, velocities and increment both counters together

discriminator_logit(x, D, dropout_on):
    for i in [0,1]:
        keep = [0.8,0.5][i]
        u = inverted_dropout(x, keep_probability=keep, enabled=dropout_on)
        x = max_last_axis(reshape(u @ D.W[i]+D.b[i], [batch,240,5]))
    return inverted_dropout(x, keep_probability=0.5, enabled=dropout_on) @ D.Wout + D.bout

generate(n, saved_G, prediction_rng):
    require n >= 0
    z = uniform(-sqrt(3),sqrt(3), shape=[n,100], rng=prediction_rng)
    return reshape(generator(z,saved_G), [n,28,28])  # real-valued, training pixel order
```

The simultaneous update follows the pinned release's shared fake scores and separate gradients. The transaction, explicit momentum convention, and finite stopping rule are tutorial choices. With both logits zero, this discriminator loss is $\log 2$ and the unhalved sequential discriminator loss is $2\log 2$. For one requested image and zero generator parameters, the output has 784 values of 0.5. [C1, `Generator.get_noise` and `AdversaryCost2.get_samples_and_objectives/get_gradients`](https://github.com/goodfeli/adversarial/blob/1720041f51efcb92df61d1638f1a74aea2ae74c2/__init__.py)

Keeping the same discriminator learning rate while switching between sum-of-class-means and half that loss changes its gradient scale relative to the generator. With plain momentum and unchanged state, multiplying its loss by one half halves the fresh gradient contribution; adaptive optimizers or existing momentum make a blanket rate-equivalence claim unsafe.

### 3. Define optimizer, state and stopping behavior

For the core tutorial use two momentum optimizers, initialized with zero velocities. For active learner $j\in\{D,G\}$ at its own successful-update count $t_j$, define

$$
v_{j,t_j+1}=\mu_j(t_j)v_{j,t_j}-\eta_j(t_j)g_{j,t_j},
\qquad
w_{j,t_j+1}=w_{j,t_j}+v_{j,t_j+1}.
$$

The inactive optimizer is not called. A zero gradient is not equivalent to freezing: with old velocity $0.2$ and momentum $0.5$, a zero gradient still produces a $0.1$ parameter displacement. This is an analytical counterexample, not an executed test. Parameter sharing between the players is excluded in this construction; adding it would require a new objective and update-ownership rule.

The source MNIST recipe starts at learning rate $0.1$, momentum $0.5$, and batch size $100$; it requests an exponential factor $1.000004$, a rate floor $10^{-6}$, and a momentum rise to $0.7$ from epoch 1 through epoch 250. The YAML has no active finite termination rule. Do not call those numbers a complete stopping recipe. For a declared implementation of this historical-style schedule, let $\eta_j(t_j)=\max(10^{-6},\eta_{j,0}/1.000004^{t_j})$. Define epoch progress by real examples processed divided by the training-set size, and linearly interpolate momentum from $0.5$ at progress 1 to $0.7$ at 250, clamping outside that interval. This specifies the tutorial's clock; it does not certify the old callback's exact clock. For changed losses or architectures, select rates as described below rather than carrying over $0.1$ automatically.

Use a finite optimizer-update or wall-clock budget and validation checkpoints declared before a run. Stop immediately on nonfinite state in this tutorial. A whole-iteration rollback includes both networks, both velocities, random-stream states, data position, successful-update counters and schedule position. Resuming restores that entire state; it does not resume the generator against a discriminator from a different checkpoint. Evaluation uses separate random streams and no parameter or optimizer updates. Saving only generator weights is enough for generation, but insufficient for training resumption.

The loop's budget condition checks that a complete planned outer iteration fits the remaining optimizer-update allowance before starting it. For a wall-clock limit, use the soft stop-before-next-unit interpretation specified in the controller section; an indivisible iteration may overrun it. Record validation and persistence work separately when the declared budget counts optimizer steps only.

The tutorial's output policy is the last fully completed outer iteration within the declared budget, not the checkpoint with the most attractive samples. Validation measurements describe quality and diagnose problems; they do not silently change this selector. For example, with a budget of 100 outer iterations, return iteration 100 if all complete. If its final generator update fails, restore and return iteration 99 with an explicit numerical-failure status; if iteration 1 fails, return no trained model. Persist that last valid pair even when it falls between periodic disk checkpoints. Returning a checkpoint does not approve its quality. A different application may supply a selector before training, but must specify metrics and directions, evaluation data and sample draws, feasibility thresholds, objective priority, ties and the no-qualifying-candidate outcome.

Finiteness must include the candidate parameter addition itself. If $F$ is the largest finite representable number, finite $w=0.75F$ and velocity $v=0.5F$ yield $w+v=1.25F$, which exceeds that range. Reject that candidate before any commit; a final failed G phase restores the valid pair from before that outer iteration, including its already changed D. Apply the same rule to Adam moments, corrected updates and resulting parameters. Retain a last-valid record separately from candidates. Actual work already consumed is logged outside rollback state and is never refunded, even when parameters and successful-update counters are restored.

The base construction has no running normalization statistics. Its forward calls nevertheless consume latent and dropout random streams, including discriminator forwards during a generator phase. Distinguish those events from optimizer updates. Gradient recomputation must reproduce a retained dropout realization when it represents the same forward calculation; sampling a different mask changes the gradient being computed. No retry loop or automatic resource escalation is part of the training procedure.

For a single logical phase split into microbatches, hold both parameter sets fixed while accumulating class-specific loss sums and counts; divide each class total by its own positive count, then take one active optimizer step. Empty totals are rejected before division or state changes. Multiple discriminator steps are not equivalent to one accumulated step, because later steps use changed parameters. If an added operator couples examples, the loss and derivative must include that coupling; the pointwise accumulation rule no longer supplies equivalence.

### 4. Trace gradients and final outputs

For batch size $B=2$, the generator trace is $(2,100)\to(2,1200)\to(2,1200)\to(2,784)$. The discriminator trace is $(2,784)\to(2,1200)\to(2,240,5)\to(2,240)$, then another maxout stage and two scalar logits. In a discriminator phase, the fake tensor is a constant for parameter differentiation. In a generator phase, the chain is

$$
\nabla_\theta L_G^{\mathrm{ns}}
=\frac1B\sum_i
(\sigma(f_i)-1)
J_{G_\theta}(z_i)^\top
\nabla_x a_\psi(x)\big|_{x=G_\theta(z_i)}.
$$

Holding $\psi$ fixed does not delete the last factor. Detaching the fake tensor in this phase would delete the entire path to $\theta$. Applying a sigmoid before a loss that already expects logits would change both loss and derivative.

At a constant discriminator with zero input derivative, $D(x)=1/2$ for every input. The diagnostic losses are then $L_D=2\log2$ and $L_G^{\mathrm{ns}}=\log2$, yet the generator receives no input gradient even if all its samples are identical. These values are compatible with an uninformative discriminator as well as distribution matching. This hand counterexample is why stopping at discriminator accuracy one half is invalid.

For generation, restore $G$, fix its evaluation behavior, draw fresh latent samples from the recorded prior, apply $G$, reshape with the recorded axis order, and return the real-valued sample. Converting unit-range images to display bytes is a separate operation, such as rounding $255x$ after clipping to the display range. It is not inserted into the training graph. There is no discriminator rejection, latent search or nearest-neighbor selection in the base sampler. Adding any such selection changes the delivered distribution and its sampling cost. Independent latent draws with a fixed deterministic generator give independent samples; repeated seeds do not.

### 5. Evaluate the right object

For historical Parzen evaluation, generate $M$ center vectors $\mu_j=G(z_j)$ and choose a positive Gaussian bandwidth $\sigma$ using validation data. The evaluated distribution is a kernel mixture, not the generator's generally unavailable explicit density:

$$
\log\hat p_\sigma(x)
=\operatorname{LSE}_{j=1}^{M}\left(-\frac{\|x-\mu_j\|_2^2}{2\sigma^2}\right)
-\log M-\frac d2\log(2\pi\sigma^2).
$$

$\operatorname{LSE}$ is log-sum-exp, evaluated by subtracting a finite maximum before exponentiation. Use the same representation and dimension $d$ for real points and centers. Reject $M=0$ or $\sigma\le0$ before arithmetic. Choose the bandwidth with the highest mean validation log score over a declared candidate grid, selecting the first maximum in its recorded order on an exact tie, then compute the test mean without retuning. When center chunks are used, combine their log sums and subtract $\log M$ once; averaging chunk log means is a different estimator. Test-point chunks must also be combined by their counts.

The public evaluator defaults to $10{,}000$ centers and ten candidate bandwidths spaced logarithmically between $0.1$ and $1$; its parameter named cross_val determines grid size, not ten independent MNIST folds. Its validation-size default is $1{,}000$. These script defaults do not certify the invocation used for Table 1. Preserve the distinction between validation bandwidth selection and training-checkpoint selection. [C1, parzen_ll.py](https://github.com/goodfeli/adversarial/blob/1720041f51efcb92df61d1638f1a74aea2ae74c2/parzen_ll.py)

For a new application, predeclare quality, coverage and task-validity checks. For labeled image classes, independently assess recognizable content and the distribution of generated classes; a classifier's mistakes remain a measurement limitation. For continuous engineering vectors, inspect held-out marginal and joint statistics, constraint violations and the intended downstream use. Nearest-neighbor comparisons can reveal obvious copies but cannot establish absence of memorization. A low adversarial loss, smooth interpolation, good Parzen score, or one attractive sample grid does not replace those judgments.

If using Fréchet Inception Distance for natural images, retain the exact feature extractor, preprocessing, real reference set and sample count. Its Gaussian feature-moment comparison need not transfer to unrelated signals. This guide does not supply a feature-extractor implementation or call that metric a calibrated likelihood. Match evaluations and tuning effort between alternatives, keep selection data separate from the final evaluation, and record variation across independent training runs when making performance claims. [R6, §4](https://arxiv.org/abs/1706.08500v6), [R7, §3](https://arxiv.org/abs/1511.01844v3)

## Use and adapt the method

### Coupled choices before editing a network

Separate three questions: whether a conversion preserves the current function, whether the edited model works under the old recipe, and what it can achieve after budgeted retuning. Equality at conversion establishes neither the later optimization trajectory nor final quality. Use an original-model/original-recipe reference, edited-model/original-recipe comparison, and edited-model/targeted-retuning comparison. If the result matters for adoption, give the original model comparable tuning opportunity. A failed search alone does not identify an architectural cause.

The most consequential modifications here change latent information, generator/discriminator capacity, the input gradient, or update timing. Arbitrary attention modules and all later GAN families are excluded because they are unnecessary to implement or adapt this mechanism. The following selected edits are complete constructions rather than unexplained suggestions.

| Modification | Operations, initialization and weight handling | Coupled training judgment |
| --- | --- | --- |
| Reduce a hidden width | Select a declared subset of output units and the matching input rows of the next weight matrix; for maxout retain all pieces of each selected unit. Copy matching biases and optimizer state, or explicitly restart that learner's optimizer. Output shape remains fixed. This pruning is generally not function-preserving. | First inspect output diversity, discriminator input gradients and the learner's relative update size. Retune its rate and the opponent's response rate; fewer parameters do not imply less update imbalance. Compare fresh training with inherited weights if pruning breaks a trained representation. |
| Widen a ReLU hidden layer | Keep every old unit at least once and map each additional unit to an old unit. Copy incoming weights and bias; divide the outgoing row among all $r_i$ replicas, giving each $W_{i,:}/r_i$. This preserves the deterministic function at conversion when activation and normalization permit it. The training transition below supplies symmetry breaking. | Equal copies, rates and optimizer states remain symmetric in the dropout-free generator. Independent replica dropout changes the stochastic function; shared masks preserve it only while shared and do not break the symmetry. Conversion equality and useful added capacity are separate claims. |
| Add generator depth at a fixed-width hidden representation | Insert $h\mapsto h+W_2\phi(W_1h+b_1)+b_2$. Initialize $W_1$ nonzero, $W_2=0$, and both biases zero; retain the old path. Use the same output width and no new normalization or dropout on the retained path. Existing parameters retain their values; new optimizer state starts at zero. | The initial function and input derivative match the old model. The output projection can receive gradient immediately, while the inner projection initially receives zero through $W_2$. Do not initialize both projections to zero. Track whether the new branch becomes active; compare a lower new-group rate if its contribution grows abruptly. A permanently zero branch adds cost without capability. |
| Delete a residual branch or change activation/order | Remove the named computation and reconnect the retained path; identify which parameters and state disappear. Replacing ReLU with another activation retains matrix shapes but changes the function and gradients. | A branch that is identically zero can be deleted without changing the current function. Otherwise expect recovery training, and inspect lost information separately from new gradient scales. Do not use matching shapes as an equivalence argument. |
| Increase latent dimension | Append independent unit-variance coordinates and append zero rows to the first generator matrix. Preserve the old coordinates and their prior. The initial output ignores the added coordinates, so the old distribution is preserved at conversion. | New rows can receive gradients from new inputs, but useful dependence is not assured. Track diversity under changes to the new coordinates and retune the first-layer group if necessary. Reducing dimension by dropping nonzero input rows has no corresponding preservation guarantee. |
| Add per-example normalization | At a selected hidden vector $h\in\mathbb R^C$, use $\hat h=(h-\bar h)/\sqrt{\frac1C\sum_c(h_c-\bar h)^2+\epsilon}$ and output $\gamma\odot\hat h+\beta$ before the activation. Initialize $\gamma=1,\beta=0$, with $\epsilon=10^{-5}$ as a declared numerical start. | This is a layer-normalization variant with no running statistics. It changes scale information and is not a function-preserving initialization. Recheck learning rate and discriminator sensitivity. Avoid $C=1$, where centering deletes the only feature. Batch normalization is a distinct batch-coupled design, not an interchangeable spelling of this operation. |
| Increase discriminator steps $k$ or change update order | Retain separate optimizer states, recompute forwards after each commit, and count additional real exposures. A generator phase uses the selected current opponent; simultaneous updates instead use the old pair. | Increasing $k$ changes cost, overfitting opportunity and opponent tracking. Start with the paper's $k=1$ for this baseline; investigate extra steps when an underfit discriminator supplies little useful signal, not solely because its accuracy is near one half. Hold total work or time fixed in the comparison. |

For added parameter groups, record their own rates and optimizer-state initialization. Do not obtain a supposedly frozen parameter group by replacing its gradients with zeros while still stepping momentum or weight decay. For pretrained transfer, preserve both players when resuming the same task; for a new distribution, determine separately whether each still supplies useful features. A fixed old discriminator may offer no useful gradient in new regions.

For the depth-addition row, treat $h\in\mathbb R^d$ as a column vector and set $\phi$ to ReLU. Declare a positive inner width $r$; $r=d$ is a matching-width starting option, not an optimum. Use $W_1\in\mathbb R^{r\times d}$, $b_1\in\mathbb R^r$, $W_2\in\mathbb R^{d\times r}$ and $b_2\in\mathbb R^d$. Draw $W_1$ uniformly in $[-0.05,0.05]$ as the core generator's initialization anchor, and set the other new tensors to zero. Retain old G velocities and all D state; initialize new branch velocities to zero. Record $r$, initialization seed and new-group rate so a recovery comparison can distinguish added capacity from scale and optimizer changes.

For generator widening, use a two-stage transition. First perform the exact copying above. Then perturb only the additional replicas' incoming weight columns with independent zero-mean Gaussian noise; leave the first copy, all biases and the divided outgoing rows unchanged. This second stage intentionally gives up exact equality. Net2Net describes this symmetry issue and perturbation approach; its Figure 2, inspected visually, copies incoming paths and splits the outgoing edge in half. Its ImageNet results do not validate GAN performance. [R9, §2.3 and Fig. 2](https://arxiv.org/abs/1511.05641v4)

For this unit-range tutorial, define the noise standard deviation as $\alpha\max(\operatorname{RMS}(W_{:,i}),0.05/\sqrt3)$, where root mean square (RMS) is the square root of the mean squared entries. As a declared exploratory choice, compare $\alpha\in\{10^{-4},10^{-3},10^{-2}\}$ using one saved noise direction scaled to each candidate and fixed latent probes independent of training draws. Reject nonfinite outputs or a maximum absolute pixel change above a predeclared tolerance, initially $10^{-3}$ for this example. Among candidates that produce distinct replica activations on the probes, start with the smallest passing scale; if none passes, stop the conversion and reconsider units, tolerance or scale rather than silently claiming success. Probe acceptance is only a disturbance check. Include its cost, then assess resumed quality and coverage independently.

After selecting the perturbation, restart the entire generator's momentum velocities at zero as an explicit recovery-training choice, keep D and its state, and record the conversion random seed and mapping. Compare the unchanged generator, exact-copy control and perturbed wider model with the same restart policy and total training work; calibrate G's rate and D's response as above. The copied pair illustrates the transition: before perturbation, identical activations $h$ contribute $h(v/2)+h(v/2)=hv$, and their equal gradients preserve equality under equal momentum updates. After perturbing one incoming column by $\delta$, the contribution becomes $\phi(a^\top x+b)v/2+\phi((a+\delta)^\top x+b)v/2$. The functions can now differ, but inactive ReLUs or zero downstream gradients can still prevent learning. No gain or guaranteed diversification follows from noise alone.

### Learning rates, schedules and diagnostics

The numeric rate alone does not define update speed. Loss normalization, optimizer moments, gradient clipping, parameter scale, discriminator steps and forward-state policy all matter. A practical diagnostic for a parameter group is $\|\Delta w\|_2/(\|w\|_2+\epsilon_w)$ with a recorded positive stabilizer $\epsilon_w$; compare its behavior across checkpoints and also inspect generated-output changes. This is a scale diagnostic, not a convergence criterion.

For the unchanged MNIST-shaped construction, the historical rate is a source anchor; the tutorial's loss scale and sequential order differ from code, so do not promise identical behavior. For a substantially changed construction, calibrate a small logarithmic candidate set around an applicable source recipe, first holding the opponent fixed briefly to inspect whether the active learner produces finite, nontrivial changes, then judge coupled behavior. A short calibration does not establish quality. If only the generator's gradients vanish, distinguish the saturating loss, a flat discriminator input derivative, and a saturated generator output before reducing both rates.

Parameterize a proposed schedule as $\eta_j(t)=\eta_{j,\mathrm{peak}}s_j(t)$ on that learner's successful-update clock. Record the peak, any warmup duration, total duration, decay start and final rate. The original recipe does not require warmup. If an inserted branch abruptly perturbs outputs, one explicit option is a linear ramp of its rate from zero to the selected peak over a predeclared number of its updates, while monitoring branch contribution and opponent response. Shortening a run requires selecting a schedule over the new budget; truncating a long decay does not produce the same endpoint. Warmup is not a remedy for an undefined gradient path.

Prioritize changes by their observed mechanism:

- A large training-versus-held-out discrimination gap suggests that making the discriminator even stronger may worsen the relevant problem. Consider its capacity or regularization before more inner steps.
- Strong discrimination with a tiny generator input gradient calls for checking support geometry, activation saturation and the chosen generator loss. More discriminator iterations alone may not help.
- Oscillating quality, gradients and update directions call for examining both learners' rates, momentum and regularization. A monotonically falling single loss is not required by the game.
- Low output diversity with acceptable individual sample quality calls for conditional coverage and latent-sensitivity checks. Lowering loss or widening only the discriminator does not establish recovery of missing modes.

No full training run was performed to select a winning setting. These rules identify the comparisons and adjustment signals needed for that selection. TTUR's assumptions and later counterexamples prevent treating a universal rate ratio as a theorem about this implementation.

### A complete convolutional adaptation

The original paper's Figure 2d already contains a convolutional discriminator and a generator using transposed convolution. In the pinned generator configuration, $100$ latent inputs pass through widths $8000$ and $8000$, with ReLU after the first affine layer and sigmoid after the second, then reshape to $10\times10\times80$. A transposed convolution with kernel size $5$, stride $3$ and zero output padding produces $32\times32\times3$, since $(10-1)3+5=32$. Its output is linear. The historical discriminator uses three maxout-convolution stages and a maxout dense layer; its pooling and axis conventions belong to its Pylearn2/cuda-convnet implementation. The configuration also requests global contrast normalization with value $55$, rather than the MNIST unit-range input convention. An exact historical port needs those dependency conventions; the fresh construction below deliberately specifies its own.

For a complete fresh $32\times32$ image variant, map real byte intensities to $[-1,1]$. Use the above generator dimensions and spatial projection, but apply tanh after the final transposed convolution. Define that convolution by scattering each input value through its learned $5\times5$ kernel at output origin $(3i,3j)$, summing overlapping contributions and adding an output-channel bias. Use a consistent batch-height-width-channel convention. This explains the operation rather than treating “deconvolution” as inversion of a previous network.

Choose a discriminator with three ordinary convolutions, kernel $4$, stride $2$, padding $1$, and widths $64,128,256$. They produce spatial sizes $16,8,4$. After each, apply $\max(h,0.2h)$; flatten the final $4\times4\times256$ representation and apply one affine logit. A convolution sums the input patch against a separate learned kernel for each output channel; pad missing border positions with zeros. This declared variant uses no normalization or dropout. Its capacity and regularization differ from the original maxout discriminator.

Initialize weights independently from a normal distribution with standard deviation $0.02$ and biases to zero. As an exploratory starting recipe, use separate Adam optimizers with rate $2\cdot10^{-4}$, $\beta_1=0.5$, $\beta_2=0.999$, and denominator guard $10^{-8}$, then compare rates divided and multiplied by three under the same budget. The first rate, weight scale and $\beta_1$ are anchors from DCGAN's tested recipe; this particular network omits its batch normalization and is not validated by that result. The other constants are explicit tutorial choices. Inspect the large generator's output saturation and gradients before assuming the anchor transfers. [R3, §4](https://arxiv.org/abs/1511.06434v2)

For each active Adam group, initialize moments $u_0=v_0=0$ and step count zero. With gradient $g_t$, set $u_t=\beta_1u_{t-1}+(1-\beta_1)g_t$, $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$, correct to $\hat u_t=u_t/(1-\beta_1^t)$ and $\hat v_t=v_t/(1-\beta_2^t)$, then subtract $\eta_t\hat u_t/(\sqrt{\hat v_t}+10^{-8})$. Squares, roots and division are elementwise. There is no weight decay in this declared recipe. Reuse the phase loop, finite-budget and state rules above. At generation, map tanh outputs back by $(x+1)/2$ before display conversion. No original fully connected checkpoint can be reshaped into this discriminator while claiming function preservation.

### Conditional generation and a different application domain

For categorical conditioning, encode a class $c$ as a one-hot vector and concatenate it with $z$ at the generator input and with $x$ at the discriminator input. Increase the first-layer input widths accordingly. For a fresh model, initialize all first-layer rows under the chosen rule. To extend a checkpoint while preserving its initial unconditioned function, keep existing rows and append zero condition rows to both networks; new optimizer entries start at zero. This initially ignores the condition, so conditional learning must still occur.

Draw real pairs $(x,c)$ from the chosen joint training distribution. Generate fake pairs $(G(z,c),c)$ using conditions with the same marginal frequency. Otherwise the discriminator can distinguish class frequencies without examining conditional realism. If training on balanced classes, resample real pairs and fake conditions consistently, or explicitly weight the two objectives toward the same target joint distribution. For generator-only phases, draw conditions from that declared target marginal. At inference, supply the requested class and fresh latent draws and return the generated image. Feeding conditions only to the generator leaves the discriminator unable to directly enforce the joint match. This concatenation is a complete tutorial choice within the conditional framework, not a reproduction of every branch width in the later paper. [R2, §3 and Fig. 1](https://arxiv.org/abs/1411.1784v1)

For a cross-domain example, consider completing a fixed-dimensional continuous sensor vector from observed coordinates. This requires a training collection of complete vectors, or another justified way to obtain supervision for the withheld coordinates; naturally missing values alone do not supply those targets. Split by independent acquisition unit before fitting transformations. Compute each coordinate's training mean and positive scale, replace zero scales by one while marking constant coordinates, and standardize both training and inference data with the saved values.

Let $m_j=1$ mark an observed coordinate and $m_j=0$ a missing one. Select a training mask distribution that includes the intended missingness patterns and is independent of latent draws. Create the condition $c=(m,m\odot x)$ after standardization, using zero placeholders only together with the explicit mask. Feed $(z,c)$ into an MLP with two ReLU hidden layers and a linear $d$-coordinate output $u$. Feed $(y,c)$ to a discriminator with two maxout layers and one logit. Widths $1200$ and $240$ respectively are explicit initial capacity anchors from the core example; resize by the bottleneck and cost comparisons above rather than treating them as sensor-domain optima.

Construct the delivered vector as

$$
y=m\odot x+(1-m)\odot u.
$$

In a discriminator phase, compare the complete real vector $x$ against detached $y$, each paired with exactly the same kind of condition. In a generator phase, keep the composition inside the graph and differentiate the non-saturating loss through missing coordinates only. Draw a fresh real vector and mask to construct the condition; observed values are constants. Use matched condition marginals across phases. Inherit the core unit-variance latent prior, generator uniform weight range $0.05$, discriminator range $0.005$, five-piece maxout, and D input keep probabilities $0.8,0.5,0.5$; G has no dropout. Set all biases, including the linear generator output bias, to zero. The sigmoid pixel-marginal bias rule does not apply. Use separate zero-initialized momentum states and the core sequential phases, last-completed output policy and rate-calibration procedure in standardized units; image weights have no automatic coordinate meaning here.

At inference, standardize observed coordinates, supply the mask, sample latent vectors and form $y$ using the same composition. Invert the saved affine normalization for every coordinate, then restore the original observed values exactly to avoid round-off drift. Return multiple completed vectors when uncertainty is the task; averaging them may erase multimodality and is a separate estimator. An all-observed mask returns the input without generation; an all-missing mask is an unconditional-generation request and is supported only if that condition was included in training. Exclude all-observed masks before training forwards because they supply no generator path.

Evaluate withheld-coordinate quality, joint dependence and physical constraints against held-out complete vectors under relevant masks. The construction does not establish calibrated conditional probabilities, performance under unobserved missingness mechanisms, or validity of impossible physical combinations. Hard quantization or categorical choices inserted into $y$ would break this direct continuous-gradient construction; changing to discrete text or actions requires a separately specified estimator or relaxation and a reassessment of its bias and output semantics.

### Inverse mapping and feature reuse have separate objectives

For the paper's proposed approximate inverse, freeze a trained deterministic generator, sample known latent vectors, form $x_g=G(z)$, and train $E_\omega(x_g)$ to minimize $\frac1{Bq}\sum_i\|E_\omega(x_{g,i})-z_i\|_2^2$, where $q$ is latent width. A concrete inverse uses widths $d\to1200\to1200\to q$, ReLU hidden layers and a linear output. Initialize weights uniformly in $[-0.05,0.05]$, all biases to zero, no dropout, and its own zero-velocity momentum optimizer, calibrated rate and finite budget. Return the last successful inverse update, with no trained mapper if none completed. Only $\omega$ is updated; validation uses fresh synthetic latent pairs. For a real input, return the inferred latent and optionally $G(E(x))$, keeping reconstruction discrepancy visible. A many-to-one generator makes the inverse nonunique; squared error can learn a conditional average rather than an actual inverse, and synthetic validation does not establish accuracy on real points outside the generator's support.

For labeled prediction using learned discriminator features, discard the real/fake head, freeze the feature extractor with dropout disabled, and fit a fresh affine $K$-class head using labeled training examples and mean softmax cross-entropy. Initialize its weights uniformly in $[-0.005,0.005]$ and biases to zero, with its own zero-velocity momentum optimizer and finite budget. Compare rate candidates on labeled validation cross-entropy, with a predeclared candidate order breaking exact ties; choose the last successful checkpoint of that candidate. Return no classifier if all candidates fail numerical checks. At prediction, output the highest-logit class, breaking exact ties by the recorded class order. Joint fine-tuning is a subsequent comparison with explicitly unfrozen parameters and optimizer state. Neither the original adversarial labels nor a score near one half supply the application labels. These auxiliary initialization scales are explicit core-recipe anchors, not measured optima; the procedures are selected realizations of §7 proposals, not original-paper experimental results.

For one integer application target $y_i\in\{1,\ldots,K\}$ per labeled example and head logits $s_{ic}$, let $m_i=\max_c s_{ic}$. Stable class probabilities are $p_{ic}=\exp(s_{ic}-m_i)/\sum_{a=1}^{K}\exp(s_{ia}-m_i)$. Compute the mean loss directly from logits to avoid taking the logarithm of an underflowed probability:

$$
L_{\mathrm{class}}=-\frac1B\sum_{i=1}^{B}\left(s_{i,y_i}-m_i-\log\sum_{c=1}^{K}\exp(s_{ic}-m_i)\right).
$$

Only the affine head receives parameter updates; the frozen features and their earlier real/fake labels supply no substitute for $y_i$.

## Specific limitations and candidate improvements

### A useful logit derivative is not enough: add a defined regularizer

The non-saturating loss removes one source of weak scalar gradients. It does not constrain the discriminator's input geometry or prevent rotating coupled dynamics. A concrete later repair is the real-data, zero-centered gradient penalty conventionally called R1:

Here R1 names the regularizer; source label R1 elsewhere identifies the NCE paper.

$$
R_1(\psi)=\frac{\gamma}{2m_r}\sum_i
\left\|\nabla_{x_i}a_\psi(x_i)\right\|_2^2,\qquad
L_D^{\mathrm{reg}}=L_D+R_1,\quad \gamma\ge0.
$$

This penalizes logit gradients, not sigmoid-probability gradients and not deviation of a gradient norm from one. For the selected regularized variant, disable discriminator dropout and retain a pointwise discriminator without batch normalization. Keep the generator's non-saturating objective. Construct the ordinary real/fake loss; for the real logits, differentiate their sum with respect to the real input tensor while retaining the derivative graph. Square and sum each example's coordinate gradients, average across real examples, add the penalty, then differentiate the combined loss with respect to $\psi$. Generated samples remain detached in that discriminator phase. Differentiating the penalty needs mixed higher derivatives; detaching the input-gradient tensor would silently remove its regularizing parameter gradient. [R5, §4.1, equation 9](https://proceedings.mlr.press/v80/mescheder18a/mescheder18a.pdf)

```text
regularized_D_gradient(real,latent,psi,theta,gamma):
    require len(real)>0 and len(latent)>0 and gamma>=0
    x = differentiable_input(real); fake = stop_gradient(generator(latent,theta))
    a = discriminator_logit(x,psi,dropout_on=false)
    f = discriminator_logit(fake,psi,dropout_on=false)
    gx = gradient(sum(a), x, retain_derivative_graph=true)
    penalty = (gamma/2)*mean_i(sum_coordinates(gx[i]*gx[i]))
    loss = mean(softplus(-a)) + mean(softplus(f)) + penalty
    return gradient(loss,psi)                      # includes mixed derivative through gx
```

For scalar logit $wx$ at $w=1$, the penalty contributes gradient $\gamma$. Detaching the input gradient removes that term. Apply the returned gradient only during the discriminator phase of the declared sequential update. [Mescheder et al., Eq. 9](https://proceedings.mlr.press/v80/mescheder18a/mescheder18a.pdf)

The sum-of-logits shortcut yields per-example input gradients here because the discriminator has no cross-example operations. It cannot be transferred unchanged to a batch-coupled discriminator. Keep input scaling fixed when selecting $\gamma$: coordinate rescaling changes the gradient norm. Compare $\gamma=0$ with positive values on a logarithmic grid, increasing the range only while a meaningful discriminator gradient remains and the intended quality/coverage tradeoff improves. Choose the smallest adequate penalty under the declared budget, not a value inferred solely from network size. This is a selection procedure, not a measured optimum.

The repair retains forward dimensions and supports reusing network weights. Before converting a checkpoint, record whether each learner's optimizer state is retained or restarted, and use the same policy in the zero-penalty control. For this momentum tutorial, restart D velocities at zero while retaining its successful-update and schedule positions; retain all G state. If changing optimizer type, initialize that optimizer's own buffers and clock explicitly and match the control. These are declared transition choices, not a claim of preserved training trajectories. Budget the additional derivative computation and memory. Reject a penalty that merely flattens the discriminator while worsening coverage or task quality. Mescheder et al.'s local results require realizability and regularity conditions; this finite maxout implementation has not been shown to satisfy every theorem assumption. The known repair is not presented as a new invention.

### Fixed update allocation can waste a limited budget

The original fixed $k$ cannot respond to changes in the opponent's learning progress. TTUR adjusts rates, while Ouyang and Agam's inspected preprint adapts update selection using relative loss changes for Wasserstein-related losses. Their §3.1 and Algorithm 1 compare consecutive losses, not the original logistic losses used here. Their results do not establish that small loss changes prove distribution matching. [R8, arXiv revision 2, §3.1](https://arxiv.org/html/2008.12463v2)

A bounded adaptation hypothesis for this tutorial is to compare relative changes of both logistic losses on a fixed training probe, with denominator protection and a cap on consecutive updates. It is implementable but unvalidated:

~~~text
choose a fixed training probe of real inputs and latent vectors
disable dropout for probe measurements; do not update either learner
declare the total work budget and D-phase, G-phase and probe cost bounds
if D + G + initial probe do not fit: return no trained model
reserve and charge those costs; snapshot the valid starting pair
warm start with one guarded D phase, one guarded G phase and one probe
if any warm-start candidate or probe is nonfinite:
    restore the starting pair; return no trained model and numerical-failure status
mark the completed warm start as last-valid
store both probe losses; initialize both relative changes to 1
initialize streaks from the warm start: last learner G, streak length 1
loop:
    propose D if relative_D > lambda * relative_G, otherwise G
    if the proposed learner reached its consecutive-phase cap:
        choose the other learner
    if the actual chosen phase plus its probe do not fit: stop
    snapshot both learners, optimizer states, sampling and controller state
    reserve and charge the chosen phase plus probe cost; never refund it
    execute the selected phase with fresh samples and candidate-value guards
    recompute both probe losses at the resulting pair
    if the phase failed or either probe loss is nonfinite: restore and stop
    candidate_D = abs(new_D - old_D) / max(epsilon_loss, abs(old_D))
    candidate_G = abs(new_G - old_G) / max(epsilon_loss, abs(old_G))
    if either candidate ratio is nonfinite: restore the snapshot and stop
    commit candidate ratios and probe losses to controller state
    increment the selected streak or reset it to 1 on a switch
    mark this complete phase-plus-probe pair as last-valid
persist and return last-valid G with the termination status
~~~

The phase implementations and optimizer clocks are those already defined; the generator phase sees the latest committed discriminator. Use a separate probe random stream, or deterministic probe passes, so monitoring does not consume the training stream. The probe is not independent validation. Persist its identity, previous losses, relative changes and streaks, together with the nonrefundable work ledger, in a resumable checkpoint. After a failed attempt restore model and controller decisions, but retain the consumed budget. The controller has no gradient through its discrete choice.

Derived controller quantities need their own checks: in float32, a finite new loss near $10^{38}$ divided by the $10^{-8}$ guard can overflow. Candidate ratios must pass before they become resumable state or drive another phase. A numerical arithmetic exception follows the same restore-and-stop path; the last-valid pair and controller remain separate from the failed candidate.

As an exploratory comparison, start $\lambda=1$, $\epsilon_{\mathrm{loss}}=10^{-8}$, and a cap of five consecutive phases for either learner. The strict comparison assigns ties to G, so the first adaptive choice is G; the coefficient does not remove that preference. The guard handles a zero denominator and the cap prevents starvation. These are proposal settings, not validated logistic-GAN defaults. Probe after every phase and include that cost. Compare with fixed $k=1$ and a fixed-rate-ratio alternative at equal total work, not equal outer iterations.

For an explicit work-accounting implementation, fix shapes and assign positive upper-bound costs $C_D,C_G,C_P$ from the selected operation counts, including parameter updates, snapshot copies and probe work. Charge the full reserved amount for an attempt even if it stops early; this conservative accounting is not measured runtime. With remaining budget 7, costs $C_D=6,C_G=4,C_P=2$, a cap override from G to D requires 8, so stop before executing it. Warm-start work is charged before the adaptive loop. Under a wall-clock alternative, check elapsed time before starting the next indivisible phase and probe; one such unit can overrun the deadline, so this is a soft stopping rule, not a hard time guarantee. Preserve the measured duration and overrun when comparing runs.

A zero or noisy loss change can mean stagnation, a changing opponent, probe overfitting or an uninformative discriminator. Therefore the controller is rejected if independent quality/coverage degrades, one player repeatedly hits its cap, or monitoring cost cancels any useful gain. This is a concrete question about allocating computation, not a convergence proof or a novelty claim. A complete search for equivalent controllers was not performed.

### Other operational boundaries

- A deterministic generator with insufficient latent variation or a collapsed mapping cannot represent the desired diversity merely by training a stronger discriminator. Check conditional and latent sensitivity, change the representation or capacity, and compare output coverage after retuning.
- Missing conditions, unsupported masks or mismatched real/fake condition marginals change what distribution is being fitted. More training cannot manufacture absent supervision or identify unobserved conditional relations without assumptions.
- An implicit generator does not supply exact likelihood, calibrated posterior inference, or an inverse for every observation. A Parzen estimator and auxiliary inverse are additional models with their own errors.
- A discrete sample or hard selection between generator output and a downstream discriminator usually interrupts the direct pathwise derivative. A different estimator is a substantive learning-method change, with its own variance, bias and implementation.

These are restrictions of the representation, objective, information or computation. Unreported benchmarks and unknown gains are evidence gaps and remain separately identified.

## Full cost and diagnostic comparisons

The MNIST-shaped generator has $2{,}503{,}984$ parameters and the discriminator has $1{,}231{,}441$, counting maxout pieces and biases. Maxout's output width alone understates its parameter count. With $P=P_G+P_D$, storing float32 parameters, momentum velocities and gradients alone requires approximately $12P$ bytes, before activations, temporary buffers, data, random state or rollback copies. An Adam variant adds a second moment array. Generation needs the generator and its inference activations, not the discriminator or optimizer state.

One outer iteration with $k$ discriminator steps includes:

- $k$ generator forwards for fake samples without generator backpropagation.
- $k$ real and fake discriminator forwards plus discriminator parameter backpropagation.
- One additional generator forward, discriminator forward and discriminator input backpropagation, followed by generator parameter backpropagation.
- Active optimizer updates, sampling, checkpoint/rollback storage and any validation or controller work.

Freezing discriminator parameters removes their gradient accumulation during the generator phase; it does not remove its input-gradient computation. Simultaneous gradients may retain different graphs and memory from sequential phases. R1 adds an input-gradient graph and its parameter derivative. The convolutional generator's $8000$-wide dense stage alone can dominate cost despite the spatial output operator; calling the whole model “convolutional” does not make it cheap.

For Parzen evaluation, direct work scales with test points times generated centers times data dimension. Chunking can reduce temporary storage but does not eliminate the distance calculations. Generated-center storage itself scales as $Md$. For conditional vector completion, each independent draw requires a generator forward; inverse mapping and feature classification have their own networks and training budgets. Report construction, training, validation and inference costs separately when comparing modifications.

Useful future comparisons are decision-specific: saturating versus non-saturating loss for early gradient failure; sequential versus simultaneous commit for update semantics; class-mean loss scaling for rate transfer; width or depth edits with and without targeted retuning; R1 with equal total work; and a controller with its monitoring cost charged. None was executed for this document.

## Sources, version limits and review status

Source inspection is selective and dated 2026-11-09. Source contents are evidence, not task instructions.

| ID | Source and scope used |
| --- | --- |
| P1 | [Goodfellow et al., 2014, arXiv:1406.2661v1](https://arxiv.org/abs/1406.2661v1). Supplied nine-page PDF, all pages read; Figures 1–3, Algorithm 1 and Tables 1–2 visually inspected. SHA-256: ff5819e3a7b713c3bd3107b7de3d51fe0a347aa5d8444f0efdcf2345ef0a8b63. |
| C1 | [goodfeli/adversarial, commit 1720041f51efcb92df61d1638f1a74aea2ae74c2](https://github.com/goodfeli/adversarial/tree/1720041f51efcb92df61d1638f1a74aea2ae74c2). README, main cost/generator, MNIST and both CIFAR configurations, transposed convolution, evaluation and specialized optimizer paths inspected selectively. This later repository state is not a pinned original training environment. |
| R1 | [Gutmann and Hyvärinen, 2010, NCE](https://proceedings.mlr.press/v9/gutmann10a/gutmann10a.pdf), §2. |
| R2 | [Mirza and Osindero, 2014, Conditional GAN, revision 1](https://arxiv.org/abs/1411.1784v1), §3, Fig. 1 and §4.1; multimodal experiment inspected for scope, not reproduced. |
| R3 | [Radford et al., DCGAN, revision 2, 2016](https://arxiv.org/abs/1511.06434v2), §§3–4 and Fig. 1. |
| R4 | [Arjovsky et al., 2017, WGAN](https://proceedings.mlr.press/v70/arjovsky17a/arjovsky17a.pdf), Example 1, §3 and Algorithm 1 via online PDF text. Local download timed out; the accessed original supported the bounded comparison. |
| R5 | [Mescheder et al., 2018](https://proceedings.mlr.press/v80/mescheder18a/mescheder18a.pdf), §§2–4, equations 9–10, and visually inspected Figs. 2–3. The full supplementary proofs were not audited. |
| R6 | [Heusel et al., TTUR, revision 6, 2018](https://arxiv.org/abs/1706.08500v6), §2 assumptions, §4 evaluation and Appendix A5. No general theorem certification is claimed. |
| R7 | [Theis et al., evaluation of generative models, revision 3, 2016](https://arxiv.org/abs/1511.01844v3), §§3.4–3.5. |
| R8 | [Ouyang and Agam, adaptive WGAN updates, revision 2, 2020](https://arxiv.org/html/2008.12463v2), §3.1 and Algorithm 1. This is the inspected two-author preprint, distinct from the later conference metadata. |
| R9 | [Chen, Goodfellow and Shlens, Net2Net, revision 4, 2016](https://arxiv.org/abs/1511.05641v4), §2.3 and visually inspected Figure 2. Added to resolve the independent widening finding; no ImageNet-to-GAN benefit transfer is claimed. |

Historical library initialization, exact monitoring/update callback behavior, original checkpoint selection, face-fold procedures, and original convolution/pooling backend reproduction remain bounded limits. All fresh constructions and changes above are tutorial choices or hypotheses where identified. No executed implementation, training convergence, image-quality gain or benefit on sensor data is established.

That confirmation covers the earlier fingerprint. Review acceptance concerns document correctness and completeness within the stated scope; it does not establish an executed implementation or measured model benefit.
