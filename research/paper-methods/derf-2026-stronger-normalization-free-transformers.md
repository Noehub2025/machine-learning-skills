# Dynamic erf in Stronger Normalization-Free Transformers

**Decision.** Dynamic erf (Derf) is a candidate for training a Transformer when a smooth, element-wise replacement for layer normalization is acceptable. Chen and colleagues reported 82.8% ImageNet top-1 accuracy for a base Vision Transformer (ViT), compared with 82.5% for Dynamic Tanh (DyT) and 82.3% for layer normalization (LN). Their 124-million-parameter language model tied LN at a validation loss of 2.94 after tuning the input scale. These experiments support trying a different layer during training. They do not establish that substituting it in a trained model preserves predictions or shortens a complete training run. [Conference paper, §§4–7, Tables 7–16][paper]

## What the new layer learns

LN transforms each token using that token's channel mean and variance, including at inference. Root mean square normalization (RMSNorm) uses a token-wide root mean square without subtracting the mean. DyT instead applies a learned scalar input scale, a hyperbolic tangent and a channel-specific gain and bias. Derf inherits the per-site scale, element-wise operation and outer affine map. It replaces the hyperbolic tangent with the error function and learns a scalar shift **inside** that function. Its other contribution is an empirical comparison of candidate shapes. No new attention mechanism, labels or task loss are required. [DyT, §§2–4](https://arxiv.org/html/2503.10622v1) · [Maintained DyT reconstruction](dyt-2025-transformers-without-normalization.md) · [Derf, Eqs. 8–10][paper]

For channel $c$, with parameters belonging to one module,
$$
u=\alpha x+s,\qquad y=\gamma_c\operatorname{erf}(u)+\beta_c,\qquad
\operatorname{erf}(u)=\frac{2}{\sqrt{\pi}}\int_0^u e^{-t^2}\,dt .
$$
When $\alpha\ne 0$, the steepest part lies at $x=-s/\alpha$. Moving $s$ changes which magnitudes the layer distinguishes. Changing $\beta_c$ translates the output without moving that region. The inner response approaches $-1$ and $1$ in the tails. A learned gain, conditional scale or residual addition can enlarge the final activation. Zero initial shift makes the initial inner curve odd. It does not force the empirical activation mean to zero. [Main paper, §5][paper]

## Put it in a working model

The pseudocode uses finite, last-axis channel vectors. A site receives any shape ending in $C$, including an image batch after pooling. A separate module owns each ordinary site. If a host deliberately calls the same module twice, both calls read the same parameters and add gradients. For channel-first image maps identify the channel axis explicitly before broadcasting. The released ViT converter makes fresh parameters. It does not read a trained normalizer's gain or bias. The code below covers the release's ordinary base and large ViTs with fixed-size images, all patches present and one prefix token. [Author layer and converter][vit-layer] · [Model construction][vit-main] · [Parent vision implementation][timm]

```text
new_site(C, a0, affine):
    require C > 0 and finite(a0)
    p = {a: trainable(a0), s: trainable(0), channels: C, shape: erf, probe: none}
    if affine: p.g, p.b = trainable(ones(C)), trainable(zeros(C))
    return p

derf(X, p):
    require last_dim(X) == p.channels
    for each element i in X:
        c = i.last
        shift = p.s[c] if p.s is a channel vector else p.s
        u = p.a * X[i] + shift
        z = erf(u) if p.shape == erf and p.probe == none else response(u, p.shape, p.probe)
        Y[i] = p.g[c] * z + p.b[c] if p has g,b else z
    return Y

fresh_vit(host):                          # release's average-pool ViT
    for block in host.blocks:
        block.n1 = new_site(host.C, 0.5, true)
        block.n2 = new_site(host.C, 0.5, true)
    host.after_pool = new_site(host.C, 0.5, true)
    return host

logits(images, host, mode):
    H = host.patch_and_position_embedding_with_prefix(images, mode)
    for block in host.blocks:
        A = block.attention(derf(H, block.n1))
        H = H + block.residual_transform1(A, mode)
        M = block.feedforward(derf(H, block.n2))
        H = H + block.residual_transform2(M, mode)
    require count(patch positions) > 0
    P = mean(H[:, 1:, :], axis=patch_position)     # exclude prefix
    V = derf(P, host.after_pool)
    return host.class_head(host.head_dropout(V, mode))
```

The host's residual transforms include its layer scale and stochastic depth where configured. All prediction paths call the same site. For a one-channel final site with gain 1, bias and shift 0, $\alpha=0.5$ and patch values 0 and 2, the head receives $\operatorname{erf}(0.5)\approx0.5205$. Applying Derf before pooling would give $\operatorname{erf}(1)/2\approx0.4214$. A prefix value of 100 may have influenced the patches through attention, but contributes no direct summand to this pool. [Author's average-pooling choice][vit-main] · [Parent `Block.forward`, `global_pool_nlc`, `VisionTransformer.forward_head`][timm]

For each scalar output with upstream gradient $h_i$, let $r_i=2e^{-u_i^2}/\sqrt{\pi}$ and take $g_i=\gamma_{c(i)}$ or $1$ for a bare site. The input gradient is $h_i g_i r_i\alpha$. Contributions to $\alpha$ and $s$ are $h_i g_i r_i x_i$ and $h_i g_i r_i$ summed over **all** elements and uses of that site. Contributions to $\gamma_c$ and $\beta_c$ are $h_i\operatorname{erf}(u_i)$ and $h_i$ summed only over matching channels. At the default initialization, one input equal to zero with unit upstream gradient contributes zero to gain and scale, one to bias, $2/\sqrt{\pi}$ to shift and $1/\sqrt{\pi}$ to the input. Nonzero inputs can move every parameter on the first update. Cancellation across tokens or a closed upstream gate can change this. Large $|u|$ suppresses the local input and inner-parameter gradients. Evaluate the product in a suitable precision and inspect nonfinite inputs, parameters and updates even though the inner response is bounded.

```text
vit_update(host, batches, optimizer, averaged, decay, rate):
    # Batches constitute one update. Each target row is a probability distribution.
    count = sum(number_of_images(batch) for batch in batches)
    require count > 0
    optimizer.clear_gradients()
    for images, targets in batches:
        Z = logits(images, host, train)
        L = -sum(targets * log_softmax(Z, axis=class)) / count
        accumulate_gradients(L, host.trainable_parameters)
    optimizer.step(rate)                  # one AdamW update after accumulation
    for each parameter name k:
        averaged[k] = decay * averaged[k] + (1-decay) * host[k]

predict(images, chosen_host):
    Z = logits(images, chosen_host, eval)  # no labels or running statistics
    return [first_argmax(row) for row in Z]

fit_loss(training_images_with_hard_labels, chosen_host):
    total, n = 0, 0
    for images, labels in center_cropped_normalized_batches(training_images_with_hard_labels):
        Z = logits(images, chosen_host, eval)
        total -= sum(log_softmax(Z, axis=class)[i, labels[i]] for i in rows(Z))
        n += number_of_images(images)
    require n > 0
    return total / n
```

Initialize the exponential moving average (EMA) from the model, and choose the same checkpoint policy for each comparison. The pseudocode generalizes the release to unequal microbatch sizes. The release uses fixed-size, drop-last training batches, divides each batch mean by the accumulation count and evaluates EMA at the update boundary. Its schedule indexes iterations. Its mixed-precision loop also calls EMA at that boundary without checking the scaler’s step result. The pseudocode shows a successful ordinary-precision update. Freeze parameters by excluding them from the optimizer. Retain gradients through a frozen operation when inputs must learn. For a portable mixed-precision implementation that skips an invalid update, skip the optimizer, EMA and accepted-step schedule together. For reproducible resume, also restore model, EMA, optimizer moments, schedule position, data and random state, plus the precision scaler if used. Derf itself has no running statistics to refresh in evaluation or activation recomputation. Two batches with one and three images contribute four equally weighted rows. Equal weighting of the two batch means would change the gradient. The fitting diagnostic disables label smoothing, mixup, cutmix, stochastic depth and training augmentation. Use validation top-1 on held-out images to compare classification quality. [Training and evaluation loops][vit-engine] · [Conference supplement, §§C and E][supp]

The published ViT recipe used Adam with decoupled weight decay (AdamW), peak rate 0.004, batch 4,096, 20 warmup epochs, cosine decay and 300 epochs. Weight decay was 0.05 on eligible parameters. The release excludes one-dimensional parameters, including the two scalars stored as length-one arrays and both channel vectors. EMA decay was 0.9999. For a new host, first compare LN, unshifted DyT, shifted tanh, unshifted erf and Derf with common data, duration and recipe. Then allow each the same number of rate, warmup and initial-scale trials. Monitor the distribution of $u$, its derivative and the actual parameter updates per site. If gradients at deep sites vanish while $|u|$ is large from step one, smaller initial $|\alpha|$ is a testable change. A large update after warmup with central inputs calls for a rate or warmup control instead. Retain both fixed-recipe and tuned results. [Supplement, Table 18][supp] · [Optimizer parameter groups][optim]

## Conditional use in a diffusion Transformer

The authors' Diffusion Transformer (DiT) replaces non-affine LN with **bare** Derf. The time step and class still supply per-example channel shifts, scales and residual gates. A learnable scalar inside erf and a conditioning vector outside it have different jobs. For arrays shaped $[B,T,C]$, each conditioning vector has shape $[B,C]$ and broadcasts over patch position. The denoiser packs its predictions into the single channel-first array that both the training loss and reverse process expect. `S` contains the fixed host schedule, `model_time` maps a schedule index to its original model step, and arrays indexed by step broadcast across each example. The Gaussian divergence and discretized log probability below are the existing diffusion distribution primitives. The post-step model average uses the weighted update in `vit_update`. Patch order matches the input lattice. [Layer variant][dit-layer] · [DiT blocks, final layer and unpatchify][dit-model] · [Training caller][dit-train]

```text
fresh_dit(host, size):                    # after native initialization, before optimizer
    a = 1 if size == XL else 0.5
    for block in host.blocks:
        block.n1 = new_site(host.C, a, false)
        block.n2 = new_site(host.C, a, false)
    host.final_site = new_site(host.C, a, false)
    return host

denoiser(noisy_latents, time, class_id, model, mode):
    H = model.patch_embedding(noisy_latents) + model.position_embedding
    cond = model.time_embedding(time) + model.class_embedding(class_id, mode)
    for block in model.blocks:
        q1, k1, gate1, q2, k2, gate2 = split_last_axis(block.modulation(cond), 6)
        V = derf(H, block.n1) * (1 + k1[:,None,:]) + q1[:,None,:]
        H = H + gate1[:,None,:] * block.attention(V)
        V = derf(H, block.n2) * (1 + k2[:,None,:]) + q2[:,None,:]
        H = H + gate2[:,None,:] * block.feedforward(V)
    q, k = split_last_axis(model.final_modulation(cond), 2)
    V = derf(H, model.final_site) * (1 + k[:,None,:]) + q[:,None,:]
    return model.unpatchify(model.output_projection(V))    # ONE [B,2D,H,W] tensor

read_prediction(packed, xt, t, S, variance_loss):
    D = xt.shape[1]
    require packed.shape == (xt.shape[0], 2*D, xt.shape[2], xt.shape[3])
    eps, v = packed[:, :D], packed[:, D:]
    e = stop_gradient(eps) if variance_loss else eps
    xhat = (xt - sqrt(1 - S.abar[t]) * e) / sqrt(S.abar[t])
    mu = S.post1[t] * xhat + S.post2[t] * xt
    w = (v + 1) / 2                         # no clamp in released learned-range code
    logvar = w * log(S.beta[t]) + (1 - w) * S.clipped_post_logvar[t]
    return eps, mu, logvar

diffusion_update(clean_scaled_latents, labels, model, S, optimizer, averaged):
    x0 = clean_scaled_latents
    t = independent_uniform_integer(0, S.steps-1, per_example=true)
    noise = standard_normal_like(x0)
    xt = sqrt(S.abar[t]) * x0 + sqrt(1-S.abar[t]) * noise
    out = denoiser(xt, S.model_time[t], labels, model, train)
    eps, mu, logvar = read_prediction(out, xt, t, S, variance_loss=true)
    truth = S.post1[t] * x0 + S.post2[t] * xt
    per_element_vb = where(t == 0, -host_discretized_normal_logprob(x0, mu, logvar/2),
                            gaussian_KL(truth, S.clipped_post_logvar[t], mu, logvar))
    L = mean_over_examples_and_latent_elements((noise-eps)^2 + per_element_vb/log(2))
    optimizer.clear_gradients()
    backward(L)
    optimizer.step()
    for each parameter name k: averaged[k] = 0.9999 * averaged[k] + 0.0001 * model[k]

generate(labels, latent_shape, model_average, S, decoder):   # guidance scale 1
    xt = standard_normal(latent_shape)
    for t from S.steps-1 down to 0:
        out = denoiser(xt, broadcast_batch(S.model_time[t]), labels, model_average, eval)
        _, mu, logvar = read_prediction(out, xt, t, S, variance_loss=false)
        xt = mu if t == 0 else mu + exp(logvar/2) * standard_normal_like(xt)
    return decoder(xt / 0.18215)
```

Here the host supplies a diffusion schedule with at least two steps. Its arrays are indexed by step and broadcast separately over each example's latent channels and spatial positions. For step noise variance $b_t$, $A_t=\prod_{j=0}^t(1-b_j)$ is `abar[t]` and $A_{-1}=1$. The posterior mean weights are $b_t\sqrt{A_{t-1}}/(1-A_t)$ and $(1-A_{t-1})\sqrt{1-b_t}/(1-A_t)$. The posterior log variance is the logarithm of $b_t(1-A_{t-1})/(1-A_t)$, with step zero using step one's variance to avoid the logarithm of zero. Sampling with a shorter schedule uses its own coefficients and maps its step to the corresponding original model time. The loss uses the host's Gaussian Kullback–Leibler divergence (arguments are means and **log variances**) and its discretized Gaussian log probability (last argument is **log standard deviation**). The latter uses Gaussian mass over a bin of half-width $1/255$ with tail handling. Both are inherited diffusion primitives. The EMA update uses the same post-step weighted average as the ViT example with decay 0.9999. The latent codec and diffusion schedule remain those of the host. [Diffusion loss and posterior][diff-loss] · [Host probability calculations](https://github.com/zlab-princeton/Derf/blob/2d068e910da7cd1938b3371f7132c42c6ea24e3d/DiT/diffusion/diffusion_utils.py) · [Sampling caller][sample]

For one latent channel, a predicted tensor with two channels goes back to the diffusion routine as a **single array**. If the second channel is $-1$, it selects the lower log-variance endpoint; $+1$ selects the upper endpoint. The noise-error loss reads channel one even when channel two changes. The variance loss can train channel two and the shared trunk, while its path through the predicted noise value is detached. At reverse step zero the sampler returns the posterior mean with no fresh noise, then the decoder turns the rescaled latent into an image. The released training caller obtains each clean scaled latent by sampling the pretrained image encoder and multiplying by 0.18215. [Training code][dit-train] · [Diffusion routines][diff-loss]

Here $C$ denotes the host’s hidden width and $D$ denotes the number of channels in an input latent. At construction install independent bare sites at both branches and the final layer with $s=0$. The release uses $\alpha=0.5$ for B and L, and 1 for XL. First it initializes linear weights with Xavier uniform and biases to zero. It then zeros the last block modulation linear for LN at every size and for **all** base variants. It also zeros the final modulation and output projection only for LN. Thus in Derf-B the initial residual block copies $H$ even for a nonzero attention result. Its two local Derf modules get zero data gradient from those gated branches. The gate rows can receive gradient from a nonzero incoming signal; the final bare site can learn immediately through the unzeroed head. In L and XL the residual gates need not start closed. In LN the zero final head initially blocks data gradient to its input, while the projection can learn. The supplement's general statement about removing zero initialization needs this size-dependent qualification. An ablation that crosses initialization with the replacement would help distinguish their effects. [Initialization and block calls][dit-model] · [Scale selection][dit-train] · [Supplement, §C][supp]

## What the search and comparisons establish

Figure 1 highlights an entire channel vector for LN and one element for Derf; the bypass arrow carries the original residual forward. Figures 2–5 show scalar input and output, including a displaced center, a flat interval, unbounded tails and reordering of large inputs. They show candidate shapes, not histograms of learned activations. Supplementary Figures 6–8 plot training loss over 300 epochs. Differences under small shifts are slight, with one inset enlarging late-epoch differences for a flat central interval. Figures 9–12 show the original and transformed curves. Among the tested choices, clipping a linear function made a failed unbounded run trainable; slowly growing unbounded functions also trained. A monotone decreasing erf reached 82.5%. The four properties guided a search in one recipe. They do not supply a necessary-and-sufficient convergence test. [Figures 1–5 and Tables 1–6][paper] · [Supplementary Figures 6–12][supp]

The authors screened candidates with approximately centered, bounded, monotone shapes responsive near zero. The following scalar formulas reconstruct Table 7. The four property probes change where or how the curve responds; they are not active when fitting the shifted search candidates. They tested 16 point-wise entries in Table 7, separately from LN. To reconstruct the experimental decision, the following pseudocode consumes the *finished* records, so a failed or missing training job cannot silently win. Candidate sets include natural and transformed functions. For example, saturated sine uses the sine of an input clipped to the interval from $-\pi/2$ to $\pi/2$. The reported clipped inverse hyperbolic sine means $\operatorname{clip}(\operatorname{asinh}(u),-1,1)$ according to Figure 11 and Table 7. The released choices and supplement Table 17 list clipped smoothsign in its place. Treat these entries separately. [Search, §§3–4][paper] · [Supplement, §B][supp] · [Released candidate switches][vit-main]

```text
curve(x, f):
    a = abs(x)
    sign = sign_of(x)                      # zero at x=0
    if f == erf:        return erf(x)
    if f == tanh:       return tanh(x)
    if f == satursin:   return sin(clip(x, -pi/2, pi/2))
    if f == asinhclip:  return clip(asinh(x), -1, 1)
    if f == arctan:     return (2/pi) * atan(x)
    if f == smoothsign: return x / (1 + a)
    if f == exproot:    return sign * (1 - exp(-sqrt(a)))
    if f == logsignclip: return clip(sign * log1p(a), -1, 1)
    if f == relsign:    return x / (sqrt(x*x + 1) + 1)
    if f == isru:       return x / sqrt(x*x + 1)
    if f == linearclip: return clip(x, -1, 1)
    if f == expsign:    return sign * (1 - exp(-a))
    if f == logquadclip: return clip(sign * log1p(x*x), -1, 1)
    if f == power23clip: return clip(sign * a^(2/3), -1, 1)
    if f == saturlog:   return sign * log1p(a) / (1 + log1p(a))
    if f == cubsign:    return x^3 / (1 + a^3)
    # Additional bases used only in the property studies.
    if f == asinh:      return asinh(x)
    if f == logsign:    return sign * log1p(a)
    if f == logquad:    return sign * log1p(x*x)
    if f == power23:    return sign * a^(2/3)
    if f == identity:   return x
    if f == sine:       return sin(x)
    if f == dampx:      return 2*x / (1+x*x)
    if f == dampexp:    return 2.72*x * exp(-a)

response(u, f, probe):
    if probe == none: return curve(u, f)
    if probe.kind == inner_shift: return curve(u + probe.amount, f)
    if probe.kind == outer_shift: return curve(u, f) + probe.amount
    if probe.kind == flat_center:
        return curve(sign_of(u) * max(abs(u)-probe.radius, 0), f)
    if probe.kind == clip_output: return clip(curve(u,f), -probe.radius, probe.radius)
    if probe.kind == linear_mix: return (1-probe.amount)*curve(u,f) + probe.amount*u
    if probe.kind == negate: return -curve(u,f)

configure_candidate(fresh_host, f, probe, learn_shift):
    for p in all_pointwise_sites(fresh_host):  # n1,n2 and post-pool/final site
        p.shape, p.probe = f, probe
        p.s = trainable(0) if learn_shift else frozen(0)
    return fresh_host                        # the host above calls derf at each site
```

For Table 7, use the first 16 `curve` branches (erf through cubsign) with no probe. The remaining bases implement the separate property comparisons. A ViT starts with `configure_candidate(fresh_vit(host), f, none, true)`, trains with `vit_update` and counts correct top-1 predictions on ImageNet-1K validation images. A DiT starts with `configure_candidate(fresh_dit(host,size), f, none, true)`, trains with `diffusion_update`, then uses `generate` and the released reference-image evaluator to obtain FID. The published rankings do not identify each trial or every winning rate. At each learning rate use a fresh model, optimizer and EMA. The search readout below may instead take the finite aggregate cells already published in Table 7, indexed by its function and column. The unshifted DyT baseline fixes the tanh site's inner shift to zero. For every property study including the unmodified or non-monotone controls, pass false for the learnable shift and use the paper's respective base function; the clip-output study also applied the standard primitive functions asinh, signed log and identity before clipping. A finite-radius flat center yields exactly zero inside it for odd base functions. For instance, with radius 1 and input 0.5, the output is zero; merely subtracting 1 gives a negative output. Record how derivatives at nonsmooth points are implemented for new trials. The paper does not supply a universal subgradient convention.

```text
search_readout(candidates, completed_records):
    tasks = {ViT_Base_top1: maximize, DiT_B_FID: minimize, DiT_L_FID: minimize}
    for task, direction in tasks:
        for f in candidates:
            valid = finite completed scores of (f, task) at the allowed settings
            best[f] = best_in_direction(valid, direction) if valid is nonempty else missing
        require at least one nonmissing score
        winning_value = best_in_direction(nonmissing(best), direction)
        winners[task] = {f for f in candidates if best[f] equals winning_value}
    return winners, intersection_of_all(winners.values())
```

This joint readout is a reconstruction. A tie in one task keeps both candidates, and an empty intersection means no common winner. There is no arithmetic mean of classification accuracy and Fréchet Inception Distance (FID). Shifted erf leads all three reported columns, including DiT-B/4 FID 63.23 and DiT-L/4 FID 43.94. The authors selected the best of three constant DiT learning rates for each comparison, 0.0001, 0.0002 and 0.0004, with batch 256 for 80 epochs. Baselines received this search too. The best of several candidates on the same validation sets can overstate future gains. The principal tables do not give seed dispersion. [Tables 7 and 9][paper] · [Supplement, Table 19][supp]

| Task and measurement | Published result and consequential detail |
| --- | --- |
| Image classification | ViT-L, ImageNet-1K top-1, LN 83.1%, DyT 83.6%, Derf 83.8%. In the base model, unshifted erf reached 82.6%, shifted tanh 82.6%, unshifted tanh 82.5%, and shifted erf 82.8%. Both factors mattered under this recipe. |
| Image generation | For DiT-XL/2, LN, DyT and Derf reached FID 19.94, 20.83 and 18.92. Lower is better. Model initialization also differs. The release's sampling example uses guidance scale 1 and the default sample count is 50,000. |
| Speech pretraining | LibriSpeech validation losses were 1.95, 1.95, 1.93 for base wav2vec 2.0 and 1.92, 1.91, 1.90 for large. The paper retains frontend group normalization and post-extractor LN and reports full-precision comparisons. The speech patch also sets the base encoder to pre-normalization. These are representation losses. |
| Sequence classification | GenomicBenchmarks mean accuracy went from 85.2% (native LN) to 85.7% for Hyena and from 86.9% (native RMSNorm) to 87.3% for Caduceus. These aggregate classification endpoints do not establish a common effect for each subtask. |
| Language pretraining | On OpenWebText, GPT-2 achieved 2.94, 2.97 and 2.94 for LN, DyT and Derf. The authors searched attention and other site scales. The release separately exposes pre-attention, pre-feed-forward and final scales, and multiplies token plus position embeddings by a trainable scalar initialized to the square root of width on both point-wise paths. The released configuration has an initialization defect documented in the source record. |

[Tables 8–16][paper] · [Supplement, §§C–D][supp] · [Language patch][gpt] · [Model sampling][sample]

In Table 13 the normalized models reach the lowest evaluation-mode training loss in all ten rows, followed by Derf and then DyT. For ViT-B the values are 0.2623, 0.2681 and 0.2714. DiT uses a mean squared error diagnostic over the first 100 training batches with random horizontal flips, distinct from its full training objective. The ViT diagnostic uses the whole training set. Lower held-out loss or better downstream quality alongside higher attained training loss is consistent with implicit regularization. It does not identify a unique cause or measure maximum fitting capacity. Optimization, the shape and location of gradients, learning-rate selection and diffusion initialization all offer competing explanations. Compare the four shape/shift combinations at equal tuning budget, cross the initialization policies, then compare validation results at matched training loss and at matched cost across independent seeds. [§6.1 and Tables 13–16][paper] · [Supplement, §E][supp]

## Reuse, limits and a testable adaptation

A fresh vision classifier has patch features, site widths, class targets and a head that can relearn its weights. A conditional diffusion model has noisy latents, time and class information, and external modulation that must remain. In a deployed normalized classifier, exact prediction preservation is a different requirement. For the two tokens $(1,1)$ and $(1,3)$, channel one's raw input stays 1. With gain 1, bias 0 and any positive numerical stabilizer, LN returns 0 there for the first token and a negative value for the second. Every fixed Derf gives the same value there. Matching gain and bias cannot recreate the two normalized feature vectors. Heimersheim instead adapted a pretrained GPT-2 while removing input-dependent scale with continued training. That separate result supplies a comparison for weight reuse, not evidence for an immediate Derf conversion. [Predecessor scope](dyt-2025-transformers-without-normalization.md) · [Heimersheim, §2](https://arxiv.org/html/2409.13710v1)

**If a trained Derf classifier loses sensitivity in particular channels**, a more limited modification is to expand the inner shift in selected sites into a channel vector. Start every entry at the trained scalar. The resulting module initially has exactly the same real-arithmetic response at every position, including its tails. A separate shift can subsequently recenter one channel without changing its neighbors. The published vector-shift ablation tied scalar erf at 82.8% on ViT-B. This is a reason to retain the scalar unless channel-specific saturation or held-out performance justifies the extra freedom. The following is a proposed post-training experiment for an ordinary affine ViT. It requires labeled adaptation data and disjoint selection data. [Table 15][paper]

```text
try_channel_shifts(original, selected_sites, train_batches, validation, rates, steps):
    # Inputs: frozen checkpoint, nonempty labeled data, positive rates and step count.
    require steps > 0 and rates nonempty and selected_sites nonempty
    baseline = frozen_eval_copy(original)       # kept alive for recovery and return
    best = baseline
    base_logits = logits(validation.images, baseline, eval)
    require all_finite(base_logits) and all selected shifts finite
    require all adaptation batches and validation have at least one labeled image
    best_score = top1(first_argmax_per_row(base_logits), validation.labels)
    for arm in [scalar, vector]:               # strict comparison prefers simpler ties
        for rate in rates:                     # same start, data, steps and grid in both arms
            trial = deep_copy_preserving_shared_modules(baseline)
            freeze_all_parameters(trial)
            for p in distinct_modules(selected_sites mapped into trial):
                require p.s is scalar
                p.s = trainable(value(p.s)) if arm == scalar else trainable_vector(p.channels, fill=value(p.s))
            shifts = distinct_trainable_parameters(trial)
            opt = AdamW(shifts, learning_rate=rate, weight_decay=0)   # fresh moments
            valid_trial = true
            for j in 1..steps:
                images, labels = train_batches[j]
                L = mean(hard_label_cross_entropy(logits(images, trial, eval), labels))
                opt.clear_gradients()
                backward(L)
                if any_nonfinite(L, gradients(shifts)): valid_trial = false; break
                opt.step()
                if any_nonfinite(shifts, opt.moments): valid_trial = false; break
            if valid_trial:
                Z = logits(validation.images, trial, eval)
                if all_finite(Z):
                    score = top1(first_argmax_per_row(Z), validation.labels)
                    if score > best_score: best, best_score = frozen_eval_copy(trial), score
    return best                              # return baseline on no strict improvement
```

Here top-1 is the fraction of correctly classified images; prediction breaks class ties by the first index. Check the baseline is finite and that every rate has the same number of nonempty batches. Expanded shifts share each channel across images, tokens and all original module aliases. Other weights, buffers and the original model remain fixed. Evaluation mode makes dropout and stochastic depth deterministic while still allowing gradients. For a zero-input two-channel site with trained shift zero and gains one, upstream signals $+1,-1$ cancel for the shared shift. The two new gradients have opposite signs and can move on the first step. If channel gradients are identical they remain symmetric under identical optimizer states. The $C-1$ additional parameters per expanded site add corresponding gradient and optimizer storage. No broadcast expansion requires a token-specific parameter. Warmup, peak rate and allowed updates should be identical across a scalar-shift-only control and the vector trials. Start with conservative rates that keep the measured change in the erf argument small relative to its responsive region. Full-network retraining requires a separate comparison. Prefer the scalar control if it matches validation results at the same cost; confirm any selected change on untouched data.

When native erf is costly, one alternative is $\tanh(1.205u)$, which multiplies the input before applying tanh. The authors fitted that coefficient by minimizing integrated absolute curve error and measured 82.7% on ViT-B versus 82.6% for unscaled shifted tanh and 82.8% for Derf. A free input scale can absorb such a coefficient in function space when the inner shift is zero, or when the shift is also free to rescale. It still changes initialization and the optimizer's parameterization. Matching a local slope cannot match both functions globally. A measured speed advantage on the intended backend would be needed to prefer this approximation. [§7.2 and Table 16][paper]

For $N$ input elements and $C$ channels, Derf performs $O(N)$ forward work and stores $2C+2$ trainable values per ordinary site, or two scalars for bare DiT sites. Backpropagation needs element-wise derivatives and reductions for shared parameters. A conventional unfused implementation may materialize the argument and result; fusion and recomputation change memory traffic. Validation uses a full forward pass. The figure in **arXiv v2 Appendix F**, absent from the supplied conference supplement, times one fused layer as hidden width varies. At width 15,000, it reports 0.42 ms forward for all three layers and 0.73 ms backward for Derf and DyT versus 0.74 ms for LN. A full optimizer update, memory peak, distributed traffic, validation sweep, sampling run or throughput on a different device cannot be inferred from those numbers. Account for trial count, checkpoint/EMA state and full task evaluation when deciding whether to switch. [Version 2, Fig. 13 and Table 27](https://arxiv.org/html/2512.10938v2#A6)

No model training, checkpoint conversion or timing reproduction was performed for this report.

[paper]: https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Stronger_Normalization-Free_Transformers_CVPR_2026_paper.pdf
[supp]: https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_Stronger_Normalization-Free_Transformers_CVPR_2026_supplemental.pdf
[vit-layer]: https://github.com/zlab-princeton/Derf/blob/2d068e910da7cd1938b3371f7132c42c6ea24e3d/ViT/dynamic_erf.py
[vit-main]: https://github.com/zlab-princeton/Derf/blob/2d068e910da7cd1938b3371f7132c42c6ea24e3d/ViT/main.py
[timm]: https://github.com/huggingface/pytorch-image-models/blob/v1.0.15/timm/models/vision_transformer.py
[vit-engine]: https://github.com/zlab-princeton/Derf/blob/2d068e910da7cd1938b3371f7132c42c6ea24e3d/ViT/engine.py
[optim]: https://github.com/zlab-princeton/Derf/blob/2d068e910da7cd1938b3371f7132c42c6ea24e3d/ViT/optim_factory.py
[dit-layer]: https://github.com/zlab-princeton/Derf/blob/2d068e910da7cd1938b3371f7132c42c6ea24e3d/DiT/dynamic_erf.py
[dit-model]: https://github.com/zlab-princeton/Derf/blob/2d068e910da7cd1938b3371f7132c42c6ea24e3d/DiT/models.py
[dit-train]: https://github.com/zlab-princeton/Derf/blob/2d068e910da7cd1938b3371f7132c42c6ea24e3d/DiT/train.py
[diff-loss]: https://github.com/zlab-princeton/Derf/blob/2d068e910da7cd1938b3371f7132c42c6ea24e3d/DiT/diffusion/gaussian_diffusion.py
[sample]: https://github.com/zlab-princeton/Derf/blob/2d068e910da7cd1938b3371f7132c42c6ea24e3d/DiT/sample_ddp.py
[gpt]: https://github.com/zlab-princeton/Derf/blob/2d068e910da7cd1938b3371f7132c42c6ea24e3d/language%20model/model_derf.patch
