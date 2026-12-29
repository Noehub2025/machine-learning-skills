# Method study: Denoising Diffusion Probabilistic Models

## Conclusion and scope

Denoising Diffusion Probabilistic Models (DDPM) train a shared network to predict Gaussian noise at many corruption levels, then use that prediction to construct a sequence of reverse Gaussian transitions. The useful engineering unit is the combination of the corruption schedule, prediction target, loss weighting, time-conditioned network and sampler. Predicting noise alone does not explain the reported improvement: the paper's own ablation finds similar Fréchet Inception Distance (FID) for mean and noise prediction under the variational objective, while the simplified noise objective produces substantially better samples.

This report reconstructs the unconditional image method, its likelihood-bound calculation, progressive generation and interpolation. It specifies the released CIFAR-10 configuration in detail and identifies differences in the large-image scripts. It gives implementable changes for sampling latency, network depth and conditional continuous measurements. The compression discussion remains a theoretical interpretation: the paper explicitly lacks a tractable high-dimensional coding procedure. No training, sampler execution, benchmark reproduction or measured improvement was performed here.

The supplied 25-page file is **arXiv:2006.11239v2, 16 December 2020**, including extended derivations, experimental details and Figures 1–19. Publication year is 2020. [P1: supplied paper](https://arxiv.org/abs/2006.11239v2).

## Method coverage

| Component | Coverage and output |
| --- | --- |
| Forward process and posterior | Closed-form corruption, posterior coefficients, explicit time indexing and terminal prior |
| Learning | Simplified noise loss; its relation to the variational objective; initialization, optimizer, averaging and recovery state |
| Network | Complete encoder, middle, decoder, skip stack, attention and time embedding; no architecture diagram is invented |
| Generation | Full reverse chain, released clipping policy, variance choices and last-step behavior; generated images |
| Evaluation | Discrete likelihood bound, quality-metric contract, checkpoint selection and complete costs |
| Progressive operations | Predicted-clean previews, branching from a noisy state and interpolation; distinct from a practical codec |
| Modifications | Fewer sampling evaluations, added residual block, changed noise schedule and a conditional continuous-vector model |
| Exclusion | No executable entropy coder is supplied by the paper; an exact historical distributed training trajectory is not reconstructed from the public scripts |

## Construction and development

Sohl-Dickstein et al. already proposed gradual corruption into a simple distribution and learning its reversal, including Gaussian mean/covariance prediction and a variational probability bound. DDPM inherits that construction rather than inventing reverse diffusion. [P2, §§2.1–2.4](https://proceedings.mlr.press/v37/sohl-dickstein15.pdf).

P1 connects the reverse mean to denoising score matching, replaces direct mean prediction with a noise target, changes the relative weighting of corruption levels, and combines these choices with a time-conditioned U-Net. Its comparison to noise-conditional score networks also changes the architecture, noise process and conditioning route; it is not an isolated test of the noise-prediction target. Group normalization and the U-Net backbone are inherited components. The innovations should be taught as a construction and an experimentally useful objective, not as a new theorem guaranteeing sample quality.

Later work changes two practical conclusions. Denoising Diffusion Implicit Models (DDIM) reuse the trained denoiser with different transitions and shorter time sequences; a 1,000-step training schedule does not force every useful sampler to make 1,000 evaluations. Its objective argument has qualifications about independently parameterized time functions; a shared finite network does not acquire identical optima for every weighting by theorem. [P3, §§3–4](https://ar5iv.labs.arxiv.org/html/2010.02502). Improved DDPM learns a structured variance with a hybrid objective and finds that the original linear schedule wastes useful allocation on its low-resolution settings. This contradicts interpreting P1's unstable variance experiment as evidence that variance should never be learned. [P4, §§3.1–3.2](https://proceedings.mlr.press/v139/nichol21a/nichol21a.pdf).

## What the diagrams establish

The figures were read visually, not inferred from extracted captions. Figure 2 on PDF page 2 separates forward corruption from reverse generation; the arrows do not describe backpropagation through a full training chain. Algorithms 1 and 2 on page 4 show one sampled corruption level per training example and a complete reverse sampling loop. Figures 1, 3 and 4 show generated image grids. They establish what was displayed, not distribution coverage or absence of memorization.

Figure 5 and Table 4 show the rate/distortion interpretation; Figure 6 shows predicted clean images during a reverse trajectory. The latter are estimates of the original image, not the noisy state itself. Figure 7 branches multiple stochastic continuations from a shared intermediate state. Figure 8 interpolates corrupted endpoints. The appendix expands these views: Figure 9 varies interpolation corruption time, Figure 10 plots progressive sampling quality, Figures 11 and 13 show samples, Figures 12 and 15 show nearest neighbors, Figure 14 shows progressive generation, and Figures 16–19 show LSUN samples. Tables 1–3 support the quality, objective-ablation and larger-image comparisons. Algorithms 3–4 describe a conceptual coding interface whose required coding primitive is not practical here. [P1, pp. 1–8, 13, 16–25].

There is no complete U-Net architecture diagram in P1. Appendix B and the official implementation jointly determine its construction. In particular, the released decoder uses one more residual block per resolution than the encoder, and the middle always contains attention. Reading only “two blocks per resolution” and “attention at 16” would omit both facts.

## Evidence and possible causes

| Evidence | Supported decision | What it does not establish |
| --- | --- | --- |
| Table 2: variational mean prediction FID 13.22; variational noise prediction 13.51; simplified noise prediction 3.17 | The target and weighting must be assessed together; noise prediction under the same objective is not the demonstrated gain | A universal advantage for predicting noise across architectures and datasets |
| Table 1: simplified objective test bound 3.75 bits/dimension versus 3.70 for the variational objective | Better displayed sample quality can trade against the likelihood bound | That FID and likelihood measure the same property |
| Table 1: FID 3.17 against training images, 5.24 against test images | Reference population is part of the metric | Interchangeability of the two numbers |
| Table 3: larger bedroom model improves FID from 6.36 to 4.90, while cited StyleGAN result is 2.65 | The larger reported run achieved lower FID; it used 1.15 million updates versus 2.4 million for the smaller run | That adding width alone, at fixed total cost, caused the whole improvement |
| Appendix B: final experiments use one training run each; checkpoints selected by lowest FID | Report selection and training uncertainty separately | That the reported Inception Score spread represents repeated-training uncertainty |

The loss reweighting reduces the emphasis on some small-noise reconstruction terms relative to the exact bound. A plausible explanation is better allocation of finite network capacity and optimization effort to perceptually consequential denoising. That is an interpretation supported by the ablation, not a unique causal proof. Architecture, augmentation, dropout, schedule and checkpoint selection remain competing contributors. The train/test likelihood gap and nearest-neighbor images provide limited checks; neither proves that memorization is absent. [P1, §§3.4–4, Appendix B].

## Implement the method

### 1. Define the data and time contract

For the reference configuration, use RGB byte images of shape $B\times32\times32\times3$, with channels last. Convert once by $x_0=u/127.5-1$. Draw an independent horizontal flip per image during training. Discard class labels: this is an unconditional model. Do not apply the representation-learning random crop or color-jitter pipeline from the preceding reports.

Use paper times $t\in\{1,\ldots,T\}$ with $T=1000$. Set $\beta_t=10^{-4}+(t-1)(0.02-10^{-4})/(T-1)$, $\alpha_t=1-\beta_t$, $\bar\alpha_t=\prod_{j=1}^{t}\alpha_j$, and $\bar\alpha_0=1$. Calculate the arrays in float64 and store usable float32 copies. Require strictly $0<\beta_t<1$, finite cumulative products and decreasing $\bar\alpha_t$. The code's array index and time embedding input are $t-1$, not $t$. A batch can contain different times; gather coefficients to shape $B\times1\times1\times1$.

The forward marginal and posterior are

$$
 x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
 \qquad \epsilon\sim\mathcal N(0,I),
$$

$$
 \tilde\beta_t=\beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t},\qquad
 \tilde\mu_t(x_t,x_0)=c_{1,t}x_0+c_{2,t}x_t,
 \quad c_{1,t}=\frac{\beta_t\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_t},\quad
 c_{2,t}=\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}.
$$

```text
schedule(T):                                      # paper indices 1..T
    require T >= 2; abar[0] = 1 in float64
    for t in [1,...,T]:
        beta[t] = 0.0001 + (t-1)*(0.02-0.0001)/(T-1)
        alpha[t] = 1-beta[t]; abar[t] = abar[t-1]*alpha[t]
        require 0 < beta[t] < 1 and 0 < abar[t] < abar[t-1]
        den = 1-abar[t]
        posterior_var[t] = beta[t]*(1-abar[t-1])/den
        c1[t] = beta[t]*sqrt(abar[t-1])/den
        c2[t] = sqrt(alpha[t])*(1-abar[t-1])/den
    posterior_var[1],c1[1],c2[1] = 0,1,0       # exact endpoint
    return validated arrays in the denoiser's working precision
```

At $t=1$, the posterior variance is zero and the posterior mean is exactly $x_0$. This boundary is handled by a decoder likelihood, not a Gaussian Kullback–Leibler divergence with zero variance. A prior sample is $x_T\sim\mathcal N(0,I)$; check that the chosen terminal corruption makes the prior mismatch small rather than assuming this for every shortened schedule. [P1, Eqs. 2–7].

### 2. Build the denoiser, including the hidden stack details

The output $\epsilon_\theta(x_t,t-1)$ has the same shape as the noisy input. It has no sigmoid or output clipping during training. For CIFAR-10 use base width 128, resolution widths $(128,256,256,256)$, two encoder residual blocks per resolution, and three decoder blocks per resolution. The four resolutions are 32, 16, 8 and 4. At resolution 16, place attention after each residual block in both paths. The middle is residual block, attention, residual block at resolution 4. This middle attention is present even though 4 is not in the configured attention-resolution list. [C1, `unet.py`, `run_cifar.py`].

Group normalization divides channels into 32 contiguous groups and computes each example's population mean/variance across spatial positions and channels within each group, with denominator $\sqrt{v+10^{-6}}$. Its learned channel scale starts at one and offset at zero. It has no running statistics or cross-example dependence. All chosen intermediate widths, including concatenated skips, must support the group count. Swish is $a\,\operatorname{sigmoid}(a)$. [L1, `group_norm`].

Embed integer $r=t-1$ with 64 frequencies $\omega_j=\exp[-\log(10000)j/63]$, $j=0,\ldots,63$. Concatenate the 64 sine values and then the 64 cosine values. Apply a dense map to width 512, Swish, and another dense map of width 512. Each residual block applies Swish to that shared embedding and a separate dense projection to its output channels before broadcasting over positions. This is not a learned lookup table and not an alternating sine/cosine layout.

```text
RESIDUAL(x, time_embedding, output_channels, training):
    h = Conv3x3(Swish(GroupNorm(x)), output_channels)
    h = h + broadcast(Dense(Swish(time_embedding), output_channels))
    h = Swish(GroupNorm(h))
    h = inverted_dropout(h, probability=0.1 if training else 0)
    h = SmallInitConv3x3(h, output_channels)
    shortcut = x if channels match else Conv1x1(x, output_channels)
    return shortcut + h

ATTENTION(x):
    h = GroupNorm(x); flatten spatial positions to a sequence
    q, k, v = three independent channel projections of h
    weights = row_softmax(q @ transpose(k) / sqrt(channel_count))
    return x + reshape(SmallInitProjection(weights @ v))

DENOISE(x, code_time, parameters, training):   # bind all layers below to this parameter set
    e = sinusoidal_time_then_two_dense_layers(code_time)
    h = Conv3x3(x, 128); skips = [h]
    for level from highest to lowest resolution:
        repeat two times:
            h = RESIDUAL(h, e, width[level], training)
            if resolution is 16: h = ATTENTION(h)
            append h to skips
        if not lowest level:
            h = stride_two_Conv3x3(h); append h to skips
    h = RESIDUAL(h, e, lowest_width, training)
    h = ATTENTION(h)
    h = RESIDUAL(h, e, lowest_width, training)
    for level from lowest to highest resolution:
        repeat three times:
            skip = pop skips; require equal spatial dimensions
            h = RESIDUAL(concat_channels(h, skip), e, width[level], training)
            if resolution is 16: h = ATTENTION(h)
        if not highest level: h = Conv3x3(nearest_neighbor_double(h))
    require skips empty
    return SmallInitConv3x3(Swish(GroupNorm(h)), 3)
```

Stride-one convolutions use one zero on each spatial side. For an even input, TensorFlow `SAME` stride-two convolution with a size-three kernel pads zero before and one after each spatial dimension; replacing it with symmetric padding changes alignment. Upsampling doubles each spatial axis by nearest neighbor before a stride-one convolution; the release specifies `align_corners=True`. Store the exact resize convention with a port. The reference input passes through three downsamplings; its skip stack has $1+4\cdot2+3=12$ entries, exactly consumed by $4\cdot3=12$ decoder blocks. Do not replace this with four stage-level skips.

For ordinary convolutions and dense projections use independent uniform weights with variance $1/f_{\mathrm{avg}}$, where $f_{\mathrm{avg}}=(f_{\mathrm{in}}+f_{\mathrm{out}})/2$ includes the convolution kernel area. Biases start at zero. The small-initialization projections instead use variance $10^{-10}/f_{\mathrm{avg}}$. The source's `scale=0` is internally changed to $10^{-10}$: these weights are very small, **not exactly zero**. Residual exits, attention exits and the final image-output convolution use this convention. Early gradients into preceding layers are attenuated but not identically blocked by an exactly zero output matrix. [C1, `nn.py`, `unet.py`].

### 3. Train one sampled corruption level per image

Define $D=HWC$. The released implementation minimizes the batch mean of the per-coordinate squared error,

$$
 \mathcal L_{\mathrm{simple}}=\frac{1}{BD}\sum_{b=1}^{B}
 \left\|\epsilon_b-\epsilon_\theta(x_{t_b},t_b-1)\right\|_2^2.
$$

P1 writes a squared norm without this coordinate averaging. Both have the same optimum under ideal optimization, but differ in gradient scale; do not keep the optimizer settings blindly after changing the reduction. Times are uniform and independent per example. Targets, corruption coefficients and input data carry no trainable gradients. The network receives gradients through the noise prediction only. A learned optimum estimates conditional expected noise; it cannot identify a unique sampled noise from an ambiguous noisy input.

For an unclipped reverse mean, noise prediction implies

$$
 \mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}
 \left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t-1)\right).
$$

For $t>1$, a fixed-variance variational term weights squared noise error by $\beta_t^2/[2\sigma_t^2\alpha_t(1-\bar\alpha_t)]$. Dropping that weight gives the simplified objective, not the exact likelihood bound. The $t=1$ simplified term is also not the exact discretized decoder likelihood. [P1, Eqs. 8–14; C1, `training_losses`].

The following is an explicit portable training policy, based on the released single-step settings. It does not claim bitwise identity with TensorFlow's historical cross-shard clipping or graph scheduling.

```text
Initialize online denoiser; copy its parameters into an inference average.
Initialize Adam first/second moments to zero; optimizer_counter = completed_updates = 0.
Validate initial online/average parameters, Adam moments, counters and schedule arrays.
Save this complete initial valid state, including data-iterator and random-generator positions.
For 800,000 successful updates:
    retain the last valid update boundary and its iterator/random state
    draw a global batch of 128 training images; normalize and randomly flip
    draw one uniform paper time and one Gaussian noise tensor per image
    for example i: x_t[i] = sqrt(abar[t[i]])*x0[i] + sqrt(1-abar[t[i]])*noise[i]
    eps_hat = DENOISE(x_t, t-1, online_parameters, training=true)
    loss = mean_over_images_positions_channels((noise-eps_hat)**2)
    average gradients over the full global batch, including accumulated microbatches
    validate finite loss, raw gradients and a stably computed gradient norm
    clip the complete averaged gradient to Euclidean norm at most 1
    validate the actual clipped gradient entries
    learning_rate = 0.0002 * min(completed_updates / 5000, 1)
    calculate candidate Adam moments and weights; do not expose them yet
    use beta1=0.9, beta2=0.999, epsilon=1e-8, no weight decay
    calculate candidate_average = 0.9999 * old_average + 0.0001 * candidate_online
    require finite candidate moments, weights and average; require valid Adam denominators
    on any failed check: restore the retained boundary and stop with numerical failure
    otherwise commit all candidates, iterator/random positions and increment the counter
    save and evaluate according to the predeclared checkpoint policy
```

The numerical checks form one candidate-update boundary: no checkpoint or evaluator can observe a partially committed update. Compute the gradient norm with scaled accumulation or a wider accumulator, then validate its value and the actual clipped entries. On the first numerical failure, stop, restore the last valid full state including iterator/random positions, and return that state with the failing operation and a failure status. Do not retry the same random draw indefinitely or report the interrupted run as completed. For example, finite raw gradients followed by an overflowing norm stop before either Adam moments or the average change. Sampling similarly validates predicted means, reconstructed states and square-root coefficients; a nonfinite state terminates that sample with a failure, never an image artifact. These checks do not guarantee validity for every future input.

This zero-based warm-up has a zero learning rate on the first attempted successful update: Adam moments can change while parameters do not. The source also uses a special first-step averaging decay near zero; the portable policy instead starts from a full copy and fixes the ordering after the optimizer. The exponential moving average (EMA) is **only an inference parameter average**, unlike the learned-target networks in BYOL or MoCo. It supplies neither the noise target nor a second training forward pass.

The source divides the clipping threshold by replica count and clips gradients before the cross-shard application. Its EMA operation is created before the dependency group containing the optimizer. These details require runtime-specific analysis for exact historical execution; the ordered global-gradient policy above is a documented port, not a claim that the source guarantees the same ordering. The paper provides the 800,000-step horizon; the training runner itself has a very large default termination count. [C1, `utils.py`, `tpu_utils.py`, `run_cifar.py`].

For exact continuation of this portable procedure save online and averaged parameters, both Adam moments, optimizer counter, completed-update counter, corruption arrays, architecture/preprocessing configuration, dataset iterator and all random-generator states. Checkpoint only after all updates for a step finish. A rollback restores the whole tuple. A changed architecture or schedule starts a declared new stage with new optimizer and averaging state; it is not a seamless resume. Group normalization has no hidden moving-statistic buffers.

### 4. Sample and expose the actual final output

The release ordinarily reconstructs a clean estimate, clips it, and then applies posterior coefficients:

$$
 \hat x_0=\operatorname{clip}\!\left(
 \frac{x_t-\sqrt{1-\bar\alpha_t}\epsilon_\theta(x_t,t-1)}{\sqrt{\bar\alpha_t}},-1,1\right),
 \qquad \mu=c_{1,t}\hat x_0+c_{2,t}x_t.
$$

This changes the direct mean formula whenever clipping activates. Do not clip the noisy state itself. CIFAR's `GaussianDiffusion2` default uses fixed-large variance: $\sigma_t^2=\beta_t$ for $t>1$. The LSUN and CelebA-HQ scripts use the older `GaussianDiffusion` with $\sigma_t^2=\tilde\beta_t$. Both are reported choices in P1; they are not identical samplers. This report's reference output uses the CIFAR fixed-large choice.

```text
SAMPLE(averaged_parameters, initial_noise, generator_state, variance_kind=fixed_large):
    disable dropout and parameter gradients
    x = initial_noise                        # caller supplies a standard Gaussian draw
    require variance_kind in [fixed_large,fixed_small]
    for t = length(beta) down to 1:           # T entries indexed from 1
        eps_hat = DENOISE(x, t-1, averaged_parameters, training=false)
        x0_hat = clip((x-sqrt(1-abar[t])*eps_hat)/sqrt(abar[t]),-1,1)
        mean = c1[t]*x0_hat + c2[t]*x
        if t > 1:
            var = beta[t] if variance_kind==fixed_large else posterior_var[t]
            x = mean + sqrt(var)*standard_gaussian(shape(x),generator_state)
        else:
            x = mean
    return x, updated_generator_state
```

The last step adds no noise, as in Algorithm 2. This displayed-sample policy is not an exact draw from the discrete pixel decoder used to calculate the likelihood bound. Return the floating image and its seed/configuration. For a display artifact, an explicit new-port conversion is $\operatorname{round}(127.5(x+1))$ clipped to byte range; archive float outputs for metrics and record any evaluator conversion. The source's image-grid casting and metric preprocessing need not use the same rounding. The source's `dummy_noise` argument supplies a shape, not a reusable initial-noise value; common-noise comparisons need an explicit injected latent as above.

A boundary trace with $T=2$ starts at $x_2$, predicts and clips $\hat x_0$, draws noise only for the transition to $x_1$, then returns the second clean estimate because $c_{1,1}=1$ and $c_{2,1}=0$. Never call the denoiser at paper time zero. Such a two-step trace checks bookkeeping; it is not a recommendation to train the original model with two steps.

For a hand trace with $T=2$, the linear endpoints give $\bar\alpha_1=0.9999$ and $\bar\alpha_2=0.979902$. With scalar $x_2=0$ and predicted noise zero, both clean estimate and mean are zero. A unit reverse-noise draw then gives $x_1=\sqrt{0.02}$ under fixed-large variance. The fixed-small branch instead gives $x_1=\sqrt{0.02(1-0.9999)/(1-0.979902)}$. At the final step neither branch draws noise. [C1 at 1e0dceb, `GaussianDiffusion2.q_sample`, `p_mean_variance`, `p_sample`, and `training_losses`](https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py)

### 5. Compute the bound and choose a checkpoint

Define the negative variational bound

$$
 L= L_T+\sum_{t=2}^{T}\mathbb E_q K_t+\mathbb E_q L_0,
 \quad L_T=D_{\mathrm{KL}}(q(x_T\mid x_0)\|\mathcal N(0,I)),
 \quad K_t=D_{\mathrm{KL}}(q(x_{t-1}\mid x_t,x_0)\|p_\theta(x_{t-1}\mid x_t)).
$$

For diagonal Gaussian coordinates with posterior mean $m_q$ and variance $v_q$, and model mean $m_p$ and positive variance $v_p$, sum $\tfrac12[\log(v_p/v_q)+(v_q+(m_q-m_p)^2)/v_p-1]$. At each $t>1$, draw a fresh $x_t$ directly conditional on the observed $x_0$, not by generating an unconditional reverse trajectory. For the prior term substitute mean $\sqrt{\bar\alpha_T}x_0$, variance $1-\bar\alpha_T$, and standard-normal comparison. Divide the total by $D\log 2$ to obtain bits per dimension. Averaging repeated corruption draws reduces estimator noise; a single estimate is not the exact marginal likelihood.

At $t=1$, evaluate negative log pixel-bin mass. With half-bin width $\delta=1/255$, mean $\mu$ and decoder standard deviation $\sigma$, interior mass is $\Phi((x_0+\delta-\mu)/\sigma)-\Phi((x_0-\delta-\mu)/\sigma)$. Use the lower infinite tail for the lowest byte and upper infinite tail for the highest. There is no continuous-density Jacobian to add to a discrete bin probability. Compute stable log differences; the release uses an approximate Gaussian cumulative distribution function and a probability floor of $10^{-12}$. For the CIFAR decoder, `GaussianDiffusion2` substitutes $\tilde\beta_2$ as the first log-variance value to avoid zero, including in fixed-large mode. This matters for the bound even though last-step sample noise is suppressed. The old large-image helper instead floors the zero posterior variance at $10^{-20}$; do not silently mix these likelihood conventions.

```text
KL(mq,vq,mp,vp) = 0.5*(log(vp/vq)+(vq+(mq-mp)**2)/vp-1)  # elementwise
bound_bits(bytes, averaged_parameters, variance_kind, decoder_convention):
    x0 = bytes/127.5-1; D = number_of_coordinates(x0)
    total = sum(KL(sqrt(abar[T])*x0,1-abar[T],0,1))
    for t in [1,...,T]:
        xt = sqrt(abar[t])*x0 + sqrt(1-abar[t])*fresh_standard_gaussian(shape(x0))
        eps = DENOISE(xt,t-1,averaged_parameters,training=false)
        clean = clip((xt-sqrt(1-abar[t])*eps)/sqrt(abar[t]),-1,1)
        mp = c1[t]*clean + c2[t]*xt
        if t>1:
            mq = c1[t]*x0+c2[t]*xt; vq = posterior_var[t]
            vp = beta[t] if variance_kind==fixed_large else vq
            total += sum(KL(mq,vq,mp,vp))
        else:
            sigma = sqrt(posterior_var[2] if decoder_convention==CIFAR else 1e-20)
            for coordinate i:
                lo = (x0[i]-1/255-mp[i])/sigma; hi = (x0[i]+1/255-mp[i])/sigma
                if bytes[i]==0: logmass = normal_logcdf(hi)
                else if bytes[i]==255: logmass = normal_logcdf(-lo)
                else if lo>0: logmass = logdiffexp(normal_logcdf(-lo),normal_logcdf(-hi))
                else: logmass = logdiffexp(normal_logcdf(hi),normal_logcdf(lo))
                total -= logmass
    return total/(D*log(2))
# logdiffexp(a,b) = a+log(-expm1(b-a)) for b<a; use sufficient tail precision.

records = []
for averaged_checkpoint at predeclared 50000-update boundaries or final update:
    images = SAMPLE repeatedly with the same 50000 declared seed streams
    score = FID(frozen_feature_extractor,images,fixed_reference_features)
    if finite(score): records.append((score,completed_updates,checkpoint))
if empty(records): return failed_evaluation
selected = lexicographic_min(records by score then completed_updates).checkpoint
return selected, selection_scores, mean(bound_bits(image,selected,...) over held-out images)
```

The lowest byte uses all Gaussian mass below its upper bin edge even when its center is exactly $-1$. The terminal prior contributes once per image. This portable calculation uses stable normal tails. The released CIFAR helper approximates the normal cumulative distribution and floors probabilities. Its time-sampled variational training reduction also differs from this full sum. [Author code, `GaussianDiffusion2._vb_terms_bpd` and `calc_bpd_loop`](https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py)

For a concrete new reproduction, predeclare EMA checkpoints every 50,000 updates and at the final update. Generate 50,000 samples per candidate with a fixed list of latent/noise seeds. Use one frozen FID extractor, reference split, preprocessing and covariance convention across candidates; use the paper's original CIFAR Inception Score and TTUR FID implementations if claiming numeric comparability, not an arbitrary newer evaluator. Select the lowest finite FID; ties go to the earlier update. If all candidates fail, return a failed evaluation, not a “best” unscored model. Report the chosen checkpoint, all selection scores, held-out bound and a fresh-seed quality assessment separately. A training-reference selection score is not independent validation. P1's actual checkpoint cadence was not this proposed fixed cadence.

P1 uses 50,000 generated images and minimum-FID checkpoint selection. The public evaluator's real-data loader drops incomplete batches, and its default feature pipeline need not be the exact final reporting pipeline; record actual reference count and feature version. Include incomplete evaluation batches in a new full-reference evaluator. The optional Inception Score is based on class-distribution divergence and is not reconstruction accuracy. FID measures Gaussian feature-statistic discrepancy, not a proof of diversity or calibrated likelihood. [P1, Appendix B; C1, datasets and evaluator].

### 6. Implement the secondary operations without inventing a codec

For a progressive preview, save $(t,x_t,\hat x_0)$ during sampling, with explicit time labels. For branching, save one intermediate $x_t$ and run the remaining reverse steps with independent generator states. Shared prefixes preserve a state, not an identical future. Storing every image state costs $O(TBD)$; streaming selected previews needs only the live state and selected outputs.

For interpolation choose two normalized images, a corruption time $t_*$, and two fixed independent Gaussian endpoint noises. Construct their noisy states with the same forward schedule, then form $\bar x_{t_*}=(1-\lambda)x_{t_*}^{(a)}+\lambda x_{t_*}^{(b)}$. Run the reverse sampler from $t_*$ down to 1. Hold endpoint noises and the reverse-noise sequence fixed across interpolation weights if the purpose is to compare the effect of $\lambda$. P1 §4.4 prints clean endpoints in this mixing expression, but its preceding description, figures and released `interpolate` method mix the noisy endpoints. The released endpoint noises are independent. Their mixture has variance proportional to $(1-\lambda)^2+\lambda^2$, so this is not a constant-variance path; using shared noise is a distinct variant. Endpoints are stochastic reconstructions, not guaranteed exact originals.

For Algorithms 3–4, the encoder would transmit a terminal latent and successively encoded posterior samples under reverse-model distributions; the decoder would recover those states and output the corresponding clean estimate, optionally refining to lossless pixels. A real implementation needs the shared coding scheme, finite-precision representation, randomness synchronization and tractable high-dimensional message construction. P1 page 13 explicitly says its required minimal-random-coding-style primitive is not tractable here. The report therefore supports bound estimates and previews, **not an actual compressed bitstream or achieved bitrate**. Table 4's clock is $T-t+1$, while Figure 5 labels $T-t$; retain their definitions when reading values.

### 7. Account for costs

Training uses one noisy level per example, so the denoising-chain length does not multiply each training update. Memory includes network activations and all encoder skips, parameters, gradients, two Adam moment arrays and a separate parameter average. Float32 persistent parameter-related storage is roughly five parameter arrays when gradients are retained, before temporary copies or framework overhead. Transactional candidates and a retained rollback boundary require additional parameter/state copies or an equivalent reversible update strategy; budget those separately. Sampling uses one live denoiser evaluation at a time, but 1,000 sequential evaluations per sample; likelihood-bound evaluation also uses 1,000 evaluations per image. Attention at a spatial size $h\times w$ constructs a score matrix of size $(hw)^2$ per example. Increasing resolution can dominate memory even when channel count is unchanged.

The proposed 16 checkpoint evaluations each generating 50,000 images cost 800 million denoiser evaluations at 1,000 steps, before final fresh-seed assessment and likelihood evaluation. Budget this separately from 800,000 training updates. P1's throughput and wall times are historical TPU measurements, not forecasts for a different device. Group normalization permits microbatch accumulation without changing cross-example normalization, but dropout draws, loss reduction and global clipping still need consistent handling.

## Use and adapt the method

Use DDPM when a distribution of plausible continuous outputs is needed and repeated denoiser calls are affordable. Its Gaussian corruption is a design choice for real-valued coordinates, not a direct categorical or graph-topology model. A data-efficient supervised predictor, a compressed representation and a fast generator are different objectives. The following changes specify implementable procedures; their benefit remains conditional and unmeasured here.

### Fewer sampling evaluations, with unchanged trained weights

Reuse the EMA denoiser, original time embedding and original cumulative schedule. Choose $S$ distinct integer times ending at $T$, append zero as the terminal destination, and traverse them in reverse. For a source time $t$ and next smaller time $s$, define

$$
 \sigma_{t,s}=\eta\sqrt{\frac{1-\bar\alpha_s}{1-\bar\alpha_t}
 \left(1-\frac{\bar\alpha_t}{\bar\alpha_s}\right)},\qquad
 x_s=\sqrt{\bar\alpha_s}\hat x_0+
 \sqrt{1-\bar\alpha_s-\sigma_{t,s}^2}\,\hat\epsilon+\sigma_{t,s}z.
$$

This is the DDIM-family update, written in P1's cumulative-alpha notation. The author's generalized sampler reconstructs an **unclipped** $\hat x_0$ and retains the network's $\hat\epsilon$. Use that as the explicit baseline policy; if adding clean-image clipping, declare whether the implied noise is recomputed, and compare that change separately. At $s=0$ the two noise terms vanish. Keep the network's original time $t-1$, never the ordinal position in the shorter list. [P3, Eq. 12 and Appendix C.1; C2, `generalized_steps`].

An implementable search uses $S\in\{50,100,250,1000\}$ and $\eta\in\{0,1\}$, restricted by the inference budget; construct each list by rounded evenly spaced times from 1 through 1000 and reject duplicates. The deterministic choice has $\eta=0$. The $\eta=1$ coarse update uses posterior-type variance, not P1 CIFAR's fixed-large policy. No weights, optimizer or training schedule change. Compare against the full original sampler using the same initial latents, independent assessment seeds, total denoiser-call counts, FID and task-specific diversity checks. Select lowest finite FID under the latency limit, then fewer calls on a tie; if none is acceptable, retain the original sampler or report the unmet budget. This is a controlled inference change, not evidence that skipping loop iterations with the old coefficients is valid.

### Add a residual block without changing the skip contract

To increase middle capacity, insert a same-width residual block **after** the existing middle sequence, outside the skip push/pop logic. Start every modified and unchanged continuation from the same selected EMA weights, copied into the new online model; discard the corresponding old online weights and optimizer state for this new stage. The immediate-preservation control is that selected EMA predictor. Reuse all its old weights. Initialize the new block's internal layers by the reference ordinary rule, but its final convolution and bias to **exactly zero** as an explicit new-stage choice. Its shortcut is identity. Before adaptation, the denoiser function is unchanged for every input in evaluation mode. The new final convolution can receive gradients immediately; the new internal convolution and time projection initially receive zero task gradient through that zero exit, then receive gradients once the exit moves. This differs from P1's very small nonzero initialization.

Start new Adam moments at zero and a new EMA copied from the modified network. Train all old and new parameters; no freeze is required. Keep corruption, per-coordinate loss, batch size and dropout fixed. For a budgeted continuation of 50,000 updates, compare peak rates $2\times10^{-5}$ and $10^{-4}$, each with 1,000-update linear warm-up followed by a constant rate and global norm clipping at 1. These are proposed candidates, not established optima. Apply the same continuation budgets to the unchanged model. Include the unmodified checkpoint, unchanged model continued under the old rate, and modified model under that rate to separate immediate preservation, direct adoption and retuned benefit. Inspect per-time noise error, new-exit updates and old-layer update norms. If the exit changes while the interior remains inactive, inspect saturation and gradient routing before increasing learning rate. Select by the same validation contract and charge all continuation/selection costs. Do not claim that function preservation at insertion preserves the later trajectory or final FID.

### Change the corruption allocation

A schedule edit changes the input distribution associated with every time index. Do not attach a different schedule to the same denoiser and assume calibration survives. A concrete fresh-training comparison is the original schedule versus the cosine construction $f(t)=\cos^2(\frac{t/T+a}{1+a}\frac{\pi}{2})$, $a=0.008$, with $\beta_t=\min(1-f(t)/f(t-1),0.999)$. Recompute actual cumulative products after clipping. Keep $T$, architecture, initialization distribution and total budget fixed initially; initialize each model freshly, including Adam and EMA. Check terminal prior mismatch and per-time gradient/error profiles. Compare both at the original learning rate and under equal retuning effort before attributing a gain to the schedule. The offset and cap come from Improved DDPM, not a universal rule. [P4, §3.2].

### Transfer to conditional continuous measurements

Consider a concrete new task: draw plausible complete fixed-length vectors given a subset of observed coordinates, with complete training vectors available. This is an engineering proposal, not a result claimed by P1. Split by subject or acquisition session before fitting preprocessing. For each coordinate fit training-set mean and standard deviation, floor the latter at $10^{-6}$, and store both. Do not clip standardized values to the image range. Require a fixed coordinate meaning and reject missing training targets; variable schemas need a separate alignment design.

Let the standardized target be $x_0\in\mathbb R^d$, an observed-coordinate mask be $m\in\{0,1\}^d$, and condition be $c=(m,m\odot x_0)$. Training masks must represent deployment missingness; for an explicit starting experiment sample each observed flag independently with probability one half, rejecting all-observed and all-missing masks. That experiment supports only this mask family. For $d<2$ it is undefined. Corrupt the complete target with the same Gaussian formula, concatenate $[x_t,m,m\odot x_0]$, and predict its full $d$-dimensional noise. The clean observed values are deliberate conditioning information; unobserved clean values must not enter the condition.

Use a fresh multilayer perceptron: input linear map to width 256, then four same-width residual blocks, each `LayerNorm -> Swish -> Linear`, add a projected 128-dimensional sinusoidal time embedding, then `LayerNorm -> Swish -> Linear`, and add the shortcut. Layer normalization uses population variance over features, epsilon $10^{-6}$, scale one and bias zero. Use the reference uniform initialization and very small residual exits; finish with normalization, Swish and a small-initialization linear map to $d$. No image weights or spatial attention are reused. Dropout is zero. The time embedding follows the same frequency convention and two dense maps, now with output width 128. All block time projections are independent. The input is width $3d$; the mask prevents a genuine standardized zero from being confused with an unobserved value.

Train with the full-coordinate mean noise loss, uniform times and fresh noise. A concrete initial budget is 100,000 updates, global batch 128, Adam as above, 5,000-step warm-up, norm clipping at 1 and EMA 0.9999. Compare peak rates $2\times10^{-5}$ and $2\times10^{-4}$ with equal budgets. Condition on the same mask/values during every reverse step; use posterior means reconstructed **without image clipping**, fixed-large variance and a noiseless final step. Return multiple independent generated vectors after inverse standardization; replace observed coordinates with their supplied exact values only at the final output as an explicit consistency rule. This last replacement does not prove exact conditional sampling and is inappropriate for noisy observations without a measurement-noise model.

At checkpoints every 10,000 updates, use a fixed held-out set of masks and 32 samples per condition. Rank candidates by the mean energy score on unobserved standardized coordinates: $J^{-1}\sum_j\|y_j-y\|_2-(2J^2)^{-1}\sum_{j,k}\|y_j-y_k\|_2$, with $J=32$. Also report mean-prediction error and interval coverage by mask size and session. Break score ties by earlier checkpoint, then lower candidate learning rate; reject nonfinite candidates. If none has a valid score, return a failed selection and the last valid training state as a diagnostic artifact. Otherwise deliver the selected checkpoint’s EMA parameters, rather than the last checkpoint, together with the sample set, preprocessing, condition schema and sampler configuration. A low noise loss alone cannot establish calibrated conditional uncertainty. Correlated missingness, noisy observations and an altered coordinate schema require new conditions and validation rather than an image-model hyperparameter transplant.

## Specific limits and candidate improvements

| Concrete limitation | Mechanism and implementable response | Decision signal |
| --- | --- | --- |
| Sequential sampling latency | Replace transitions with the specified shorter DDIM-family sampler; retain original corruption calibration | Quality/diversity at a measured call and latency budget |
| Fixed reverse variance | A noise-only mean-squared loss has no variance gradient. A learned variance requires an additional likelihood term and a defined positive parameterization | Bound and sampling behavior, separately from noise error |
| Finite multiscale capacity | Add the specified identity-initialized middle block without changing skip counts; account for increased per-step cost | Same-budget gains after checking first gradients and unchanged-model continuation |
| Resolution-specific noise allocation | Train the explicit alternate schedule; compare terminal mismatch and per-time errors | Performance under equal tuning and training effort |
| Unconditional image assumptions | Replace spatial network, preprocessing and condition interface as specified for fixed continuous vectors | Conditional sample quality and calibration on the deployment mask family |
| Conceptual compression lacks a usable coding primitive | Develop a finite-precision shared coder and tractable posterior-message scheme before claiming a codec | Actual decoded equality/distortion and emitted bits, not an estimated bound |

For a concrete learned-variance extension, append a second output $v$ of image shape. Define the upper log-variance endpoint $u_t=\log\beta_t$ at every time, and the lower endpoint $\ell_1=\log\tilde\beta_2$ and $\ell_t=\log\tilde\beta_t$ for $t>1$. Then use $\log\sigma_\theta^2=v u_t+(1-v)\ell_t$. Only the lower endpoint receives the first-step replacement; the fixed-large decoder's separate exception is not copied into both endpoints. Thus the first-step variance generally depends on $v$ and its decoder loss can train that output. Initialize the new output weights and bias to zero, giving direct $v=0$; preserve the old noise head. Above time one this starts from posterior variance, so it does not preserve the old fixed-large sampling distribution, even though its noise prediction is unchanged.

Use the same selected EMA weights as the common starting online weights for modified and fixed-variance controls. Train a hybrid mean-noise loss plus a scaled sampled-time bound term; detach the predicted mean only on that bound path. The variance head can receive gradients immediately, while its zero exit initially blocks the additional variance gradient into its input features. The shared trunk still receives the ordinary noise-loss gradient. P4 uses coefficient 0.001 and unconstrained $v$. The current official implementation maps a raw output by $v=(\mathrm{raw}+1)/2$, so its zero raw output gives a midpoint rather than this proposal's lower endpoint. Neither affine mapping constrains the output to an interval. [P4, §3.1; C3, learned-range branch].

To make that extension an auditable new-stage experiment, estimate the summed bound by multiplying a uniformly sampled decoder/divergence term by $T$, using bits per dimension consistently, and add 0.001 times that estimate to the mean-noise loss. Keep unclipped mean reconstruction on the training bound path, as in the original variational helper; use the declared clipping policy in evaluation. Reset Adam and EMA, reuse the 50,000-update continuation comparison and its two peak rates above, and compare fixed-variance and learned-variance models under the same added budget. Monitor minimum/maximum predicted log variance, nonfinite terms and bound components. With unrestricted $v$, extreme variances are possible. Before a dependent loss or sampling step, require finite predicted log variances, finite strictly positive exponentiated variances and standard deviations, finite means, and finite decoder/divergence terms. Underflow to zero is a failure, not a valid small variance. Apply the candidate-update checks and first-failure stop/restore policy above; a sampling failure returns no generated sample. Changing to bounded $v$ would be another method variant. At inference use the learned variance for steps above 1 and still suppress final noise. This fully specified candidate is not an exact reproduction of P4's complete experimental recipe, which also changes other settings.

## Remaining gaps and sources

The selected source record is sufficient for a complete original CIFAR method and the declared portable procedures. It does not recover private training seeds, every historical metric artifact, exact cross-shard numerical behavior or a practical coding system. Appendix B says flips were omitted for LSUN Bedroom, whereas the released LSUN defaults enable flips and its example Cat command disables them. Follow an explicitly selected configuration; do not label the public command defaults an exact reconstruction of all paper runs. The 256-million-parameter bedroom variant is described by filter-count expansion but not reconstructed here as a released named configuration. Core conclusions do not depend on that variant.

- **P1:** [Ho, Jain and Abbeel, supplied arXiv v2](https://arxiv.org/abs/2006.11239v2), all 25 pages; main equations, Algorithms 1–4, Tables 1–4 and Figures 1–19 inspected.
- **P2:** [Sohl-Dickstein et al., 2015](https://proceedings.mlr.press/v37/sohl-dickstein15.pdf), original forward/reverse construction and variational bound, §§2.1–2.4.
- **P3:** [Song, Meng and Ermon, DDIM](https://ar5iv.labs.arxiv.org/html/2010.02502), objective qualification, generalized transitions and reduced trajectories, §§3–4 and Appendix C.1.
- **P4:** [Nichol and Dhariwal, Improved DDPM](https://proceedings.mlr.press/v139/nichol21a/nichol21a.pdf), variance parameterization, hybrid loss and schedule, §§3.1–3.2.
- **C1:** [Official DDPM source at commit 1e0dceb3b3495bbe19116a5e1b3596cd0706c543](https://github.com/hojonathanho/diffusion/tree/1e0dceb3b3495bbe19116a5e1b3596cd0706c543). Exact inspected paths and scope are in the source manifest; downloaded files are not presented as executed.
- **C2:** [Official DDIM generalized sampler](https://github.com/ermongroup/ddim/blob/main/functions/denoising.py), read on 2026-11-10; content fingerprint recorded because the URL is mutable.
- **C3:** [Official Improved DDPM variance branches](https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/gaussian_diffusion.py), selected first-step endpoints and raw-output mapping read on 2026-11-10; content fingerprint recorded.
- **L1:** [TensorFlow 1.15 group normalization](https://github.com/tensorflow/tensorflow/blob/v1.15.0/tensorflow/contrib/layers/python/layers/normalization.py), selected inherited defaults only.

Existing representation-learning reports informed the contrast between an inference parameter average and a learned target network; their evidence was not reused to assert diffusion performance. Proposed adaptation settings are labeled proposals and do not claim empirical confirmation. The batch does not modify the extractor or any skill.

## Review status

Document review and notation checks do not establish an executed implementation or model effectiveness.
