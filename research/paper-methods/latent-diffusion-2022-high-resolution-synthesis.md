# Latent Diffusion: compress once, denoise spatial latents, decode once

## Conclusion and scope

Latent Diffusion Models (LDMs) move repeated denoising from image pixels into a smaller spatial representation learned by an autoencoder. The useful engineering idea is a division of labor: train a perceptual compressor, freeze it, and train a time-conditioned generative model in its continuous latent coordinates. Moderate compression reduces repeated computation while retaining more detail than the heavily compressed representations used by some earlier autoregressive generators. Cross-attention adds non-spatial conditions; channel concatenation supplies aligned spatial conditions.

The compressor is part of the model's information boundary. It can discard details that no amount of subsequent denoising restores faithfully. Its normalization, posterior sampling and decoder must remain consistent with the diffusion checkpoint. A visually convincing output is not evidence of pixel accuracy or recovery of a uniquely correct missing region. This distinction matters for superresolution, scientific imagery and constrained reconstruction.

This report reconstructs the supplied **45-page arXiv 2112.10752v2, 13 April 2022**, published at CVPR 2022, including Appendices A–H. It teaches a concrete KL-regularized implementation, the vector-quantized alternative, conditional training and complete sampling, then implementable adaptations. The principal tutorial follows a named historical code variant where paper and code differ and explicitly corrects sampler indexing. It is not a reconstruction of later Stable Diffusion defaults.

## Method coverage

| Unit | Treatment and consequence |
| --- | --- |
| Perceptual compressor | Encoder, decoder, posterior/codebook, reconstruction, perceptual and adversarial losses, initialization and two-optimizer state are explicit. |
| Frozen latent coordinates | Posterior sampling, scalar calibration, detachment, cache identity and inverse scaling are part of the interface. |
| Diffusion and conditioning | Noise schedule, objective, time embeddings, complete U-Net, condition encoder and attention order are reconstructed together. |
| Inference | Conditional/unconditional mixture, selected-time update, clean endpoint, decoder and final image are explicit. |
| Spatial tasks | Superresolution and inpainting specify alignment, mask polarity, observed information and output compositing. |
| Structural changes | Compression, conditions, resolution, network capacity and sampling changes include weights, first gradients, training and diagnostics. |
| Historical variants | VQ decoding and image-energy guidance are taught. The older auxiliary-classifier-guided ImageNet variant is distinguished but not reconstructed: it additionally requires training a noise-conditioned classifier and differentiating its scores during sampling. Exact task checkpoints and every degradation parameter are not recovered. |

A **latent** is the encoder's continuous spatial tensor. **KL** is Kullback–Leibler divergence; here it weakly regularizes a Gaussian posterior. **VQ** means vector quantization, replacing each latent vector by a nearest learned code during autoencoder reconstruction. **Classifier-free guidance** combines denoiser outputs with and without a condition; it is different from differentiating a separate classifier or image error.

## Construction and development

The [maintained DDPM study](ddpm-2020-denoising-diffusion.md) supplies the inherited forward noise process, noise-prediction objective and reverse sampling. The [Taming Transformers work](https://arxiv.org/abs/2012.09841) had already combined convolutional perceptual/adversarial compression with a generative prior over image codes. LDM replaces its autoregressive code generation with continuous spatial denoising and can therefore choose less aggressive spatial compression.

Latent score models also predate LDM. [Vahdat et al.'s LSGM](https://arxiv.org/abs/2106.05931) jointly trains a variational autoencoder and score-based latent prior, with its own objective and variance-reduction design. LDM instead freezes a separately trained, weakly regularized perceptual representation. It removes joint adaptation between compressor and prior, but does not eliminate the compressor's reconstruction-versus-regularization tradeoff or prove that separate training always wins.

Cross-attention is inherited attention machinery. LDM's contribution is its integration at several levels of a spatial denoiser, alongside a shared compression strategy across tasks. The supplied revision also adds larger-model and larger-batch results and classifier-free guidance; Appendix A explicitly records these changes. They should not be attributed to compression alone.

## What the diagrams establish

Figure 3, page 4, separates the image encoder, forward corruption, repeatedly applied U-Net and final decoder. Its query arrows originate inside the U-Net; key/value arrows originate in the condition encoder. The decoder runs after latent denoising, not after every step. Internal U-Net skip connections do not carry the original image around the generative bottleneck.

Figures 1–2 motivate preserving useful details while discarding expensive image variation. Figure 1's displayed reconstructions are from DIV2K, while its numerical reconstruction metrics use ImageNet validation. Figure 2 reuses a DDPM rate–distortion illustration; it does not measure a universal boundary between “perceptual” and “semantic” information.

Figures 6 and 17 plot training progress against steps and converted GPU-days respectively. Figure 7 plots **log** Fréchet Inception Distance (FID, lower is better) against sampling throughput; markers change the number of denoising steps. Figures 14–15 show that larger-resolution sampling can lose global structure and that latent scaling changes the outcome. Figure 14's column labels put guided samples in the middle and unguided samples on the right, contrary to one caption reference. Appendix galleries include both direct resolution extrapolation and resolution fine-tuning; these are different interventions.

## Evidence and possible causes

The strongest support for LDM is an efficiency–fidelity tradeoff under the tested image distributions, not a claim of lossless generation:

- **Compression sweep:** Section 4.1 and Tables 13–14 compare spatial factors from one through thirty-two with similar parameter counts. Factors four and eight generally perform well. However, batches, learning rates and channel hierarchies differ; Appendix E.3.5 says rates were maximized subject to stable training. Two million steps therefore do not imply equal examples or identical tuning. Figure 17 supplies a resource-based view, but the comparisons still include changed representations and architectures.
- **Reconstruction:** Table 8 gives reconstruction FID of $0.58$ for one VQ factor-four compressor and $0.90$ for the KL factor-eight compressor, evaluated on ImageNet validation after first-stage training on OpenImages. Those numbers concern reconstructions, not generated samples or a theorem bounding generated FID. KL can reconstruct better while VQ sometimes supports better generated samples; latent geometry and prior difficulty are competing explanations.
- **Guidance:** Table 3's ImageNet factor-four model changes from FID $10.56$ without guidance to $3.60$ at guidance $1.5$, while recall falls from $0.62$ to $0.48$. Both use 250 DDIM steps and the same trained model. This supports a fidelity–coverage tradeoff, not improved compression. Table 2's text model similarly changes from $23.31$ to $12.63$ FID on 30,000 COCO validation examples.
- **Spatial tasks:** Table 6 reports inpainting training throughput $0.11$ versus $0.32$–$0.35$ samples/second for pixel versus latent variants, with lower validation FID after six epochs. Table 7's larger model improves further after half an epoch of resolution fine-tuning. Table 5's superresolution FID also depends on whether reference features use the training or validation split. The lower-error regression baseline is blurrier; realism and measurement fidelity are separate objectives.
- **Cost accounting:** Table 18 lists first-stage training separately and converts A100 time to V100-days using an assumed speed ratio. Some cells disagree, including bedrooms generator/overall compute. Do not use these rows as a precise modern hardware forecast. A reusable compressor amortizes its cost only across actual subsequent uses.

The author's account—move expensive, less useful variation out of diffusion—is plausible and supported by these tradeoffs. Other contributors include convolutional inductive bias, adversarial/perceptual shaping of the representation, larger effective batches, separately tuned learning rates and guidance. A useful comparison holds the compressor fixed while changing the prior, then holds the prior budget and evaluation pipeline fixed while changing compression. Compare both unchanged recipes and equal-budget retuning; persistent degradation alone does not identify the mechanism.

Later [noise-schedule research](https://arxiv.org/html/2305.08891v4) identifies terminal-signal and sampling-start mismatch in Stable Diffusion. This supplies an additional diagnostic, not a retrospective explanation of all original LDM results. Later [ControlNet](https://arxiv.org/abs/2302.05543) demonstrates frozen pretrained diffusion with zero-initialized conditional connections; it supports considering protected adaptation paths rather than assuming joint fine-tuning is always necessary.

## Implement the method

### 1. Declare coordinates and a concrete variant

Use channel-first images $x\in[-1,1]^{B\times3\times H\times W}$ with a fixed RGB conversion, crop policy and range. Split data before constructing derived pairs. Apply spatial transforms jointly to images, masks, maps and boxes. For the worked KL variant, choose $f=8$, latent channels $c=4$, and training images of $256\times256$, so $u\in\mathbb R^{B\times4\times32\times32}$. Here $u$ is the raw encoder sample and $z_0=a u$ is the scaled diffusion target; $a>0$ is frozen.

The code reference is [CompVis commit 8381e5e](https://github.com/CompVis/latent-diffusion/tree/8381e5e557a4d8cc1e878f84f6938930e0eb51b4), dated 8 April 2022. Its text evaluation configuration has U-Net base width 320, multipliers $(1,2,4,4)$, two residual blocks per level, eight heads, condition width 1280, one spatial-transformer block per insertion and a 32-layer text conditioner. It stores $a=0.18215$ and disables exponential moving averages (EMA). These are **checkpoint-specific settings**. A newly trained compressor requires its own calibration; a smaller proposed model changes the capacity claim.

For a new implementation, store a manifest containing every architecture size, attention level, normalization, padding convention, tokenizer, loss reduction, latent scale, posterior policy, schedule array, parameter groups and selection rule. Validate divisibility by the compressor and U-Net downsampling factors before executing them. For this four-level U-Net, latent dimensions must be divisible by eight. Explicit padding is possible for deployment, but record its crop-back coordinates and treat its boundary effect as a changed input.

### 2. Construct and train the compressor

The worked encoder uses widths $(128,256,512,512)$, two residual blocks per level and three downsampling operations. A residual block applies GroupNorm, SiLU, a padded $3\times3$ convolution, GroupNorm, SiLU and another padded $3\times3$ convolution, then adds an identity or $1\times1$ projection of its input. SiLU is $v\,\operatorname{sigmoid}(v)$. GroupNorm uses 32 channel groups with learned affine parameters and positive numerical epsilon; it normalizes over channels within each group and spatial positions per image. It has no running statistics.

The first $3\times3$ convolution maps RGB to width 128. Between levels, pad the right and bottom by one, then use a $3\times3$, stride-two convolution without additional padding, as in the compressor code. At the bottleneck use residual block, single-head spatial self-attention, residual block. Even an empty list of stage attention resolutions leaves this bottleneck attention in the inspected default. Attention normalizes features, projects queries/keys/values with $1\times1$ convolutions, computes row-softmax scaled dot products over all spatial positions, projects the result and adds the input. Finish with GroupNorm, SiLU, a $3\times3$ convolution from 512 to eight channels and a $1\times1$ moment projection from eight to eight channels.

Split those channels into mean $\mu(x)$ and log variance $\ell(x)$, each with four channels. The released posterior clamps $\ell$ to $[-30,20]$. Sample

$$
u=\mu(x)+\exp\!\left(\frac{\ell(x)}2\right)\odot\xi,
\qquad \xi\sim\mathcal N(0,I),
\qquad
L_{\mathrm{KL}}=\frac1{2B}\sum_{b,c,i,j}
\left(\mu_{bcij}^2+\exp(\ell_{bcij})-1-\ell_{bcij}\right).
$$

The decoder applies a $1\times1$ latent projection from four channels to four, a $3\times3$ convolution to width 512, the same three bottleneck operations, then traverses the widths in reverse with **three** residual blocks per level. Between levels, nearest-neighbor upsampling by two followed by a padded $3\times3$ convolution restores resolution. GroupNorm, SiLU and a final RGB convolution produce $\hat x$. There are no image encoder–decoder skips and no output tanh in this variant. Do not clamp the reconstruction before its training loss.

The learned perceptual image patch similarity loss (LPIPS) compares fixed pretrained VGG features after its prescribed input scaling. At each selected layer, normalize feature vectors across channels, square the difference, apply the fixed learned channel weighting, average over spatial positions and sum layers. Freeze both feature and weighting parameters and keep their evaluation mode; retain gradients with respect to $\hat x$. The required perceptual weights are an implementation dependency, not a reason to infer their values from the paper.

Let $P_b$ be that per-image perceptual error, and broadcast it across RGB pixels. The inspected KL loss uses

$$
L_{\mathrm{rec}}
=\frac1B\sum_{b,k,i,j}
\left(\lvert x_{bkij}-\hat x_{bkij}\rvert+\lambda_P P_b\right).
$$

This is a sum per image, then a batch mean. Replacing it by a global pixel mean while retaining the same KL weight changes the tradeoff. The code contains an output log-variance scalar but excludes it from the autoencoder optimizer; this tutorial explicitly fixes it to zero. Use $\lambda_P=1$ and $\lambda_{\mathrm{KL}}=10^{-6}$ only as the inspected KL recipe's starting values with these reductions.

The discriminator returns a grid of unbounded real/fake scores. The inspected PatchGAN uses $4\times4$ convolutions with padding one: three stride-two layers with widths 64, 128, 256, then a stride-one layer at width 512 and a final stride-one scalar-score convolution. Hidden layers use leaky ReLU with slope $0.2$; all except the first use BatchNorm. Its moving mean/variance therefore belong to training state. Use mean over all examples and output patches in

$$
L_{\mathrm{adv}}=-\operatorname{mean}D_\psi(\hat x),\qquad
L_D=\tfrac12\operatorname{mean}\max(0,1-D_\psi(x))
 +\tfrac12\operatorname{mean}\max(0,1+D_\psi(\operatorname{sg}(\hat x))).
$$

Here $\operatorname{sg}$ stops gradients. With $W$ the last decoder convolution's weight, set

$$
\lambda_A
=\lambda_D\,\operatorname{sg}\!\left[
\operatorname{clip}\left(
\frac{\|\nabla_W L_{\mathrm{rec}}\|_2}
{\|\nabla_W L_{\mathrm{adv}}\|_2+10^{-4}},\,0,\,10^4\right)\right],
\qquad
L_A=L_{\mathrm{rec}}+\lambda_{\mathrm{KL}}L_{\mathrm{KL}}
 +g_k\lambda_A L_{\mathrm{adv}}.
$$

The coefficient is detached; do not differentiate through its gradient norms. The gate $g_k$ enables adversarial training after a recorded number of successful autoencoder updates. The published configuration starts the discriminator at 50,001 and uses $\lambda_D=0.5$; it does not establish a universal warm-start duration. Before that point, skip discriminator forwards and updates entirely in this tutorial. During generator updates, freeze discriminator parameters, use current batch statistics and suppress changes to its running statistics. During discriminator updates, use training mode and commit its running statistics with its optimizer state. This explicit state policy removes framework-hook ambiguity; it is not a claim of byte-identical historical training.

Initialize ordinary compressor convolutions with independent fan-in-scaled random weights and zero biases; normalization affine scales start at one and offsets at zero. This is a declared portable initialization, rather than an inferred historical seed. The inspected discriminator initializes convolution weights from a zero-mean Gaussian of standard deviation $0.02$, and BatchNorm scales near one. Never initialize the entire compressor to zero. Use separate Adam optimizers for autoencoder and discriminator; the inspected betas are $(0.5,0.9)$, with no weight decay. Record numerical epsilon and the actual effective learning rate; a YAML base rate may be multiplied by batch/device/accumulation settings.

~~~text
For each effective training batch:
    if KL:
        mu,logv = split_channels(moment_projection(encoder(x))); logv=clip(logv,-30,20)
        u=mu+exp(.5*logv)*normal_like(mu); reconstruction=decoder(post_quant_projection(u))
        regularizer=kl_weight*sum(mu^2+exp(logv)-1-logv)/(2*batch_size)
        logvar_reconstruction=0   # fixed in this tutorial, excluded from the optimizer
        per_pixel=abs(x-reconstruction)+perceptual_weight*LPIPS(x,reconstruction)[:,None,None,None]
        rec=sum(per_pixel*exp(-logvar_reconstruction)+logvar_reconstruction)/batch_size
    else:
        u=prequantization_projection(encoder(x))
        q=codebook[first_argmin_r(sum_channels((u-codebook[r])^2))]
        reconstruction=decoder(post_quant_projection(u+stop_gradient(q-u)))
        fit=mean((q-stop_gradient(u))^2); commit=mean((stop_gradient(q)-u)^2)
        regularizer=beta*fit+commit if legacy else fit+beta*commit
        rec=mean(abs(x-reconstruction)+perceptual_weight*LPIPS(x,reconstruction)[:,None,None,None])
    If adversarial training is active:
        Freeze discriminator weights and running-statistic writes.
        Evaluate fake scores while preserving gradients to reconstruction.
        adv=-mean(discriminator(reconstruction))
        coeff=stop_gradient(disc_weight*clip(norm(grad(rec,last_decoder_weight)) /
                           (norm(grad(adv,last_decoder_weight))+1e-4),0,1e4))
    L_autoencoder=rec+regularizer+(coeff*adv if adversarial_active else 0)
    Accumulate autoencoder gradients with the declared batch reduction.
    Validate and commit one autoencoder update, or reject it.
    If that update succeeded and adversarial training is active:
        Recompute a reconstruction with the committed autoencoder; detach it.
        real=discriminator_train(x); fake=discriminator_train(stop_gradient(reconstruction))
        L_disc=(mean(max(0,1-real))+mean(max(0,1+fake)))/2
        Validate and commit discriminator weights, moments and running state together.
    Record separate successful-update counts; never advance a failed optimizer.
Return the selected encoder/decoder and the manifest, not the discriminator.
~~~

The shared checked-update policy is specified below. If the autoencoder update succeeds but the discriminator update fails, retain the valid autoencoder update and the old discriminator state, record the imbalance and stop after the declared failure limit. A resumed run must not repeat a partly committed batch as though neither update occurred.

**VQ alternative.** Produce deterministic raw vectors $u_{bij}\in\mathbb R^c$. For code vectors $e_r$, choose the smallest index attaining $\min_r\|u_{bij}-e_r\|_2^2$, gather $q_{bij}=e_r$, and feed $u+\operatorname{sg}(q-u)$ to the decoder. Reconstruction gradients flow to the encoder through this straight-through expression, while the explicit codebook loss updates the selected embeddings. A conventional loss is $\operatorname{mean}\|q-\operatorname{sg}(u)\|^2+\beta_{\mathrm{VQ}}\operatorname{mean}\|\operatorname{sg}(q)-u\|^2$. The inherited [quantizer's legacy mode](https://github.com/CompVis/taming-transformers/blob/24268930bf1dce879235a7fddd0b2355b84d7ea6/taming/modules/vqvae/quantize.py) instead puts $\beta_{\mathrm{VQ}}$ on the codebook term. Preserve the checkpoint's choice; the LDM wrapper requests $\beta_{\mathrm{VQ}}=0.25$. The VQ loss also uses a mean reconstruction reduction, unlike the KL sum. Code vectors start independently in $[-1/K,1/K]$ for $K$ entries and join the autoencoder optimizer. In diffusion training extract **prequantization** $u$; during final decoding, quantize once before the decoder. Do not corrupt integer indices or quantize each reverse step by default.

### 3. Freeze the latent interface

Select the compressor using held-out reconstruction and task-critical detail, not only aggregate perceptual scores. For the image tutorial, choose the lowest held-out LPIPS among checkpoints satisfying declared pixel/task-error limits; break ties by the earlier update, and return no eligible compressor if none passes. Freeze encoder, decoder, codebook and their modes before diffusion training. KL training uses fresh posterior samples; deterministic posterior means are a different target distribution. If caching, storing posterior means and log variances allows fresh sampling, while caching one sampled tensor fixes that draw and changes the training distribution.

For a new KL calibration, collect a declared representative batch, sample $u$ in the chosen posterior convention and compute a **single global** mean and population standard deviation over batch, channels and spatial positions. Set $a=1/\hat\sigma$, but do not subtract the mean from $u$. Reject nonfinite or effectively zero standard deviation before committing the scale. Appendix G uses this population formula; historical code uses a flattened standard-deviation call with its own estimator correction. On distributed training, aggregate sums, squared sums and counts globally, then broadcast and store one scale. Do not recompute it on resume.

The resulting variance contribution at diffusion time $t$ is

$$
\operatorname{SNR}_t
=\frac{\bar\alpha_t\,a^2\operatorname{Var}(u)}
{1-\bar\alpha_t}.
$$

The mean also matters: variance normalization does not make a non-Gaussian aggregate posterior standard normal. VQ latents are approximately unit-scale in the authors' examples, not by mathematical necessity. Reusing a checkpoint requires its exact stored $a$, posterior policy and decoder; do not replace them with a newly estimated scale. Cache keys include compressor fingerprint, preprocessing, scale and posterior policy.

### 4. Build the conditional denoiser

Use $T=1000$ training noise levels for the concrete text variant. Define mathematical times $t\in\{1,\ldots,T\}$ and a separate clean boundary $\bar\alpha_0=1$. With the released schedule name “linear,”

$$
\beta_t=\left(\sqrt{\beta_{\min}}+
\frac{t-1}{T-1}(\sqrt{\beta_{\max}}-\sqrt{\beta_{\min}})\right)^2,\quad
\alpha_t=1-\beta_t,\quad
\bar\alpha_t=\prod_{j=1}^{t}\alpha_j.
$$

The text configuration uses endpoints $0.00085$ and $0.012$. This is not linear interpolation of $\beta_t$ itself. Accumulate products stably, store the arrays, and require finite $0<\bar\alpha_T<\cdots<\bar\alpha_1<1$ for this epsilon-prediction tutorial. A zero-terminal-signal extension is handled separately. Draw independent Gaussian $\epsilon$ and form

$$
z_t=\sqrt{\bar\alpha_t}z_0+\sqrt{1-\bar\alpha_t}\epsilon,
\qquad
L_{\mathrm{diff}}=
\frac1{Bchw}\sum_{b,c,i,j}
\left(\epsilon_{bcij}-\epsilon_\theta(z_t,t,\tau_\phi(y))_{bcij}\right)^2.
$$

Draw one time per image uniformly; broadcast its coefficients across channels and space. First-stage parameters and $z_0$ are detached. Gradients reach both the denoiser and a trainable conditioner. This simplified mean squared loss is not exact pixel-space likelihood training. The released inpainting configuration instead uses an absolute-error loss; do not silently transfer its recipe to this squared-loss tutorial.

The U-Net begins with a padded $3\times3$ input convolution. Its time embedding uses sinusoidal frequencies: for even base width $C_0$, concatenate $\cos(\tau\omega_i)$ and $\sin(\tau\omega_i)$, where $\omega_i=\exp[-\log(10000)i/(C_0/2)]$ and **$\tau=t-1$ for the historical network's zero-based embedding**. Apply dense layer, SiLU, dense layer to width $4C_0$.

A denoiser residual block applies GroupNorm, SiLU and a $3\times3$ image convolution. Separately, it applies **another SiLU to the shared time embedding**, then its own dense projection to the block's output width, broadcasts this vector across spatial positions and adds it to the first convolution's result. Continue with GroupNorm, SiLU, dropout and a zero-initialized $3\times3$ convolution, then add an identity or $1\times1$ shortcut. The shared time-embedding network and these per-block SiLU/projection operations are distinct. This is the additive-time variant, not an unannounced scale-and-shift variant. Use two blocks per down level and three per up level; save the initial feature, every down block output and each downsample output on a stack. Downsampling here uses a stride-two padded convolution; it need not match the compressor's asymmetric convention.

At the bottleneck apply residual block, spatial transformer, residual block. On the up path, pop one same-resolution saved feature **before every residual block**, concatenate it with the current feature along channels, then process it. After the last block of each nonfinal up level, nearest-neighbor upsample and convolve. Insert spatial transformers after blocks at the declared downsampling factors; the text configuration uses factors one, two and four relative to the latent input, plus the bottleneck. End with GroupNorm, SiLU and a zero-initialized $3\times3$ convolution to $c$ predicted-noise channels. Input concatenation can increase input channels but must not increase output noise channels.

For an image feature $F\in\mathbb R^{B\times C\times h_i\times w_i}$, the released spatial transformer applies spatial GroupNorm and a $1\times1$ projection, then flattens to $X\in\mathbb R^{B\times N\times D}$ with $N=h_iw_i$. In each token block:

~~~text
X = X + self_attention(layer_norm(X))
Q=split_heads(layer_norm(X) @ Wq); K=split_heads(condition_tokens @ Wk); V=split_heads(condition_tokens @ Wv)
S=(Q @ transpose_last_two(K))/sqrt(head_width)
keys=all_77_context_positions if checkpoint_fixed_text else supplied_valid_key_mask
require each example has at least one allowed key
S=where(keys[:,None,None,:],S,-infinity)
A=softmax(S,axis=condition_key); X=X+dropout(output_affine(merge_heads(A @ V)))
X = X + gated_feedforward(layer_norm(X))
Reshape X to the image grid.
Return F + zero_initialized_output_projection(X).
~~~

Each normalization has separate learned parameters. The feedforward block projects to two vectors of width $4D$, multiplies one by GELU of the other, applies declared dropout and projects back to $D$. For one head of width $d$, with condition matrix $C_y\in\mathbb R^{M\times d_y}$ and token matrix $X\in\mathbb R^{N\times D}$, use

$$
Q=XW_Q,\quad K=C_yW_K,\quad V=C_yW_V,\qquad
W_Q\in\mathbb R^{D\times d},\quad
W_K,W_V\in\mathbb R^{d_y\times d},\qquad
O=\operatorname{softmax}_{\text{keys}}\!\left(\frac{QK^\top}{\sqrt d}\right)V.
$$

Concatenate heads and apply their output projection. Use rowwise maximum subtraction before exponentiation. If a chosen implementation masks padding keys, ensure at least one valid key per example. The inspected text path uses all 77 fixed-length token positions and no padding attention mask; switching to masked padding changes a reused checkpoint's function. The paper's printed projection shapes contain a swap, and Table 16 lists a different feedforward/cross-attention order and normalization. The tutorial follows the released sequence above.

For text, the original system uses a BERT tokenizer, learned token and position embeddings, bidirectional self-attention transformer blocks and final LayerNorm. The tokenizer's pretrained vocabulary does **not** mean the conditioner is a pretrained BERT or CLIP model. A portable implementation uses pre-normalized self-attention and a positionwise two-layer GELU feedforward with residual additions; choose and record its expansion ratio. Match the inspected 32-layer, width-1280 conditioner for that capacity; a different inherited transformer implementation is not automatically checkpoint compatible. Truncate/pad to 77 tokens including special tokens and record truncation. For a class label, a learned embedding produces one token. Layout conditioning needs a declared quantization of normalized box coordinates, class tokens, ordering and padding; the paper's representation does not justify inventing an exact released vocabulary.

Initialize ordinary denoiser/conditioner projections with independent fan-in-scaled random weights, norm scales one and offsets zero; initialize only the named residual exits and final noise projection to zero. Thus the initial prediction is zero. Initially the final projection receives task gradients, while preceding layers receive zero task gradients through it. Once it changes, residual exits can learn; their upstream branches learn after those exits open. Do not zero every internal matrix or copy identical attention heads if distinct behavior is intended.

### 5. Train, validate and return a complete model

For classifier-free guidance, replace the complete condition with a trained null condition for a recorded fraction of examples. An empty tokenized prompt still has tokens; a missing context argument may instead invoke self-attention and is not equivalent. A new run can start with dropout probability $0.1$ as an explicit candidate and compare alternatives using held-out conditional fidelity and diversity; the exact LDM run probability was not recovered. Never apply guidance using an untrained null path. This construction follows [Ho and Salimans, Algorithm 1](https://arxiv.org/pdf/2207.12598).

~~~text
Initialize or load frozen compressor, scale, noise arrays and trainable networks.
For each optimizer window:
    count=global_sum(number_of_real_latent_scalars in all planned window microbatches)
    require count>0; zero_gradients(trainable_denoiser_and_conditioner)
    For each local microbatch:
        images,conditions=paired_geometric_transform(microbatch)
        if KL:
            mu,ell=frozen_posterior(images); u=mu+exp(.5*clip(ell,-30,20))*normal_like(mu)
        else: u=frozen_prequantization_encoder(images)
        z0=stop_gradient(saved_scale*u)
        chosen[b]=null_condition if uniform01()<condition_drop_probability else conditions[b]
        if cross_attention: tokens=conditioner(chosen)  # input to all conditional attention blocks
        if spatial_concat: aligned_condition=conditioner_or_fixed_spatial_adapter(chosen)
        t[b]=randint(1,T); eps=normal_like(z0); zt=sqrt(abar[t])*z0+sqrt(1-abar[t])*eps
        input = concat_channels(zt,aligned_condition) if spatial_concat else zt
        prediction = UNet(input,time=t-1,context=tokens if cross_attention else none)
        local_loss=sum((prediction-eps)^2)/count
        backward(local_loss) into denoiser and any trainable conditioner
    g=sum_workers(local_gradients)                # denominator already covers the whole window
    params_next,moments_next=AdamW_candidate(live_params,old_moments,g,rate[step])
    if paired_EMA: shadow_next=rho*old_shadow+(1-rho)*params_next  # both trainable networks
    ok=finite(all losses,g,params_next,moments_next) and (not paired_EMA or finite(shadow_next))
    if all_workers_agree(ok): commit(params_next,moments_next,optional_shadow_next,step+1)
    else: retain committed state, discard candidates and log failure
At fixed checkpoints: evaluate held-out conditions and the complete sampler.
Return the best eligible complete checkpoint under the declared selection rule.
~~~

When a distributed library averages gradients over $R$ workers, scale each worker's local error sum by $R$ divided by the global count. With equal shapes this reproduces the stated mean; averaging unequal microbatch means does not. Stage-one adaptive adversarial coefficients and discriminator BatchNorm make arbitrary microbatch regrouping **non-equivalent** to a larger physical batch. Keep physical batch size in its recipe; do not promise exact equivalence from accumulation alone.

The inspected diffusion optimizer is AdamW. For a new portable run, explicitly specify moment decays $(0.9,0.999)$, epsilon $10^{-8}$ and decay $0.01$ on matrices/convolutions, excluding biases and normalization parameters; this grouping is a proposed recipe, not recovered historical membership. The paper's text-model rate is $10^{-4}$ with effective batch 680; the evaluation YAML's base rate differs. Start a smaller run from a rate search bounded by finite activations, updates and held-out loss, rather than linearly copying the rate by model size.

Write each group's rate as $\eta_g(k)=m_g\eta_{\mathrm{peak}}s(k)$, where $k$ counts **successful optimizer updates**, $m_g$ is its multiplier and $s$ specifies warmup, plateau/decay and endpoint. A concrete proposed schedule linearly warms from zero to peak over $K_w$ updates, then cosine-decays to a declared fraction $r$ by total budget $K$; set $K_w=0$ for the constant-start comparison. Choose $K_w$ from observed early update transients, and record it in updates and examples. Shortening training requires a new endpoint, not merely truncating a long schedule. New condition parameters and a reused backbone can use separate multipliers, selected by their gradient and update scales. There is no universal new-layer multiplier.

For every optimizer, compute tentative first/second moments, bias corrections, update denominators, parameter increments and new parameters in checked precision. Require all to be finite, second moments nonnegative, denominators positive, and any norm/clipping intermediates finite. Validate derived posterior scales or noise arrays before use. Commit optimizer state and associated BatchNorm buffers atomically. Do not “repair” a nonfinite tensor by replacing values with zero. Consume failed input/random draws under the recorded attempt policy; leave the successful-update schedule unchanged. Stop at the declared attempt/failure limit and return the last eligible checkpoint, or an explicit no-valid-model result.

If EMA is used, initialize shadows from the live parameters and update only after successful commits. The historical wrapper averages the denoiser, not its separate trainable conditioner; the text evaluation config disables EMA. A new run should explicitly average both trainable networks together or neither, and save that choice. Validation uses matching live/live or EMA/EMA states, then restores live training weights. Activation recomputation must replay dropout without resampling data, latent noise or condition dropout.

Checkpoint the compressor fingerprint, live and shadow weights, scale, noise arrays, optimizers, per-group ages, scheduler, mixed-precision scaler if any, random generators, data cursor, successful and attempted counts, tokenizer/condition metadata and validation selector. A latent cache is derived data and must be invalidated on interface changes.

Choose the lowest fixed-protocol validation FID among checkpoints meeting declared reconstruction, condition-adherence and resource requirements; break equal scores by earlier successful update. Report recall/diversity and task-specific errors alongside it. Keep preprocessing, reference split, generated sample count and sampler fixed during checkpoint selection. No eligible checkpoint means no selected model. FID, training loss and image-energy scores are not calibrated probabilities for ranking arbitrary prompts.

### 6. Sample in original noise coordinates and decode

~~~text
# Reuse the checkpoint's frozen scale a. For a new KL fit a=1/std_population(all calibration samples).
abar[0]=1
for t in 1..T:
    beta=(sqrt(beta_min)+(t-1)/(T-1)*(sqrt(beta_max)-sqrt(beta_min)))^2
    abar[t]=abar[t-1]*(1-beta)
z = normal(latent_shape); C,Cnull=encode_conditions(condition,null_condition)
for (t,s) in adjacent_pairs(descending_training_times_followed_by_zero):
    e0=denoiser(z,t-1,Cnull); e1=denoiser(z,t-1,C); e=e0+w*(e1-e0)
    clean=(z-sqrt(1-abar[t])*e)/sqrt(abar[t])
    if s==0: z=clean
    else:
        sigma=eta*sqrt((1-abar[s])/(1-abar[t])*(1-abar[t]/abar[s]))
        z=sqrt(abar[s])*clean+sqrt_checked(1-abar[s]-sigma^2)*e+sigma*normal_like(z)
    require finite(z) before reuse
u=z/a; require finite(u)
if VQ: u=codebook[first_argmin_r(sum_channels((u-codebook[r])^2))]
image=decoder(post_quant_projection(u)); require finite(image); return image
~~~

Choose a strictly descending list of distinct mathematical training times
$T=t_S>t_{S-1}>\cdots>t_1\ge1$, append clean time $t_0=0$, and store the exact list. For example, round an evenly spaced list between 1 and $T$, reject duplicates and reverse it. Start $z_T\sim\mathcal N(0,I)$; the historical schedule leaves small residual training signal, so this prior is an approximation.

Evaluate the conditioner once in evaluation mode and reuse its tokens across steps. With scale $w$, mix

$$
\hat\epsilon=\epsilon_{\mathrm{null}}+
w(\epsilon_{\mathrm{cond}}-\epsilon_{\mathrm{null}}).
$$

Here $w=1$ is ordinary conditional sampling, and $w=0$ follows the null model. Values above one extrapolate; they are not the same parameter convention as formulas using an additional conditional multiplier. Two passes, or a doubled batch, are required when both predictions are used.

For a jump from $t$ to $s<t$, define the denoising diffusion implicit model (DDIM) update:

$$
\hat z_0=\frac{z_t-\sqrt{1-\bar\alpha_t}\hat\epsilon}{\sqrt{\bar\alpha_t}},
\qquad
\sigma_{t,s}=\eta
\sqrt{\frac{1-\bar\alpha_s}{1-\bar\alpha_t}
\left(1-\frac{\bar\alpha_t}{\bar\alpha_s}\right)},
$$

$$
z_s=\sqrt{\bar\alpha_s}\hat z_0+
\sqrt{1-\bar\alpha_s-\sigma_{t,s}^2}\hat\epsilon+
\sigma_{t,s}\xi,\qquad \xi\sim\mathcal N(0,I).
$$

Use $0\le\eta\le1$ here. Validate radicands; clamp only small negative roundoff within a declared tolerance, otherwise reject the schedule. At $s=0$, the noise and direction terms vanish and return $\hat z_0$. Feed $t-1$ to the network, never the ordinal reverse-loop index. Do not clip latent $\hat z_0$ to the image range or quantize it between steps. After the final step, calculate $u=z_0/a$, then decode; VQ decoding first maps $u$ to the nearest code. Convert the decoded image to $[0,1]$ and clamp only for the declared display/export contract. Record seeds, sampler, scale, output crop and raw-versus-display output.

Check that the condition, noise predictions, clean estimates, each proposed reverse state and final decoder output are finite before storing or using them. On failure return an invalid-sample record with the seed, failing time and last finite state, without a completed image. Do not hide invalid values through display clipping. The historical helper adds one to selected zero-based indices and uses the first noisy cumulative alpha as its final boundary; it can also exceed the array for a full-step request. The tutorial deliberately fixes these conventions. Exact replay of historical samples would require preserving that distinct implementation and its checkpoint. Shorter sampling lists do not change the trained objective or recover details lost in the compressor.

**Boundary trace.** A batch of two $256\times256$ images produces posterior parameters of shape $2\times8\times32\times32$, raw samples $2\times4\times32\times32$ and four-channel noise predictions. For a jump $t=1000$ to $s=500$, use stored cumulative coefficients for those times and network time 999. For the final jump to zero, set $\bar\alpha_0=1$; adding fresh noise then is an error. If $a$ is halved without retraining or coordinate conversion, target variance becomes one quarter and the denoiser sees a different signal-to-noise ratio; dividing by the new scale only at decode does not fix its reverse process.

**Optional image-error guidance.** For a differentiable decoder and transformation $A$, define
$E(z_t)=\tfrac12\|y-A(D(\hat z_0(z_t)/a))\|^2$ with a declared sum or mean. Since the score is $-\epsilon_\theta/\sqrt{1-\bar\alpha_t}$, an energy preference $\exp(-\lambda E)$ requires
$\hat\epsilon=\epsilon_\theta+\lambda\sqrt{1-\bar\alpha_t}\nabla_{z_t}E$.
Differentiate through the clean-latent estimate, denoiser and decoder while freezing their weights; do not execute this path under a blanket no-gradient context. Use the corrected epsilon in the same sampling update. The plus sign before a **log-likelihood** gradient in the paper's Equation 16 conflicts with this relation: log likelihood equals negative energy. In a scalar identity-decoder example with zero base noise prediction, $z_t/\sqrt{\bar\alpha_t}>y$ gives a positive energy gradient, increases predicted noise and lowers the clean estimate as intended. The opposite sign moves away from the target.

This is a plug-in image-energy heuristic, not an exact noisy-latent conditional likelihood. For a hard VQ lookup, the true gradient is zero almost everywhere. A straight-through derivative is a declared surrogate; the taught KL path differentiates its chosen energy exactly through the computational graph. Guidance adds decoder and backward work at every guided step, eliminating the usual decode-once cost advantage. Tune its strength against data consistency and hallucination, not only FID.

## Use and adapt the method

### A. Map conditions to the information actually available

**Superresolution.** With factor-four compression, a high-resolution image of $256\times256$ has a $64\times64$ latent grid. A $64\times64$ RGB observation can be concatenated directly to that grid: the denoiser receives $c+3$ channels and predicts $c$ noise channels. Produce the low-resolution observation from the declared degradation before joint crops; do not use a target-resolution feature unavailable at deployment. The original bicubic task and its later diverse-degradation variant train different conditional distributions. Matching array size is insufficient when pixel centers, crop offsets or degradation kernels differ.

**Inpainting.** Require a binary mask $m\in\{0,1\}^{B\times1\times H\times W}$, broadcast across RGB, where $m=1$ denotes unknown pixels; let $x_{01}\in[0,1]$ be the observed image array. Reject soft masks or explicitly threshold them first; the released script uses $0.5$. Validate known pixels and fill unknown entries with zero before any encoder or normalization operation, using indexed assignment if missing entries contain nonfinite placeholders. For finite image arrays, replacing unknown pixels by black before normalization is
$x_{\mathrm{masked}}=2[(1-m)\odot x_{01}]-1$.
Encode only that image for the condition, not the intact target. For the released factor-four VQ interface, concatenate its three raw latent channels with a nearest-neighbor resized signed mask $2m-1$, then concatenate the resulting four channels with the three noisy target channels. Output remains three channels. Train on the intact image's latent target with independently generated masks and the same condition construction used at inference. The masked-image path cannot reveal hidden target pixels through normalization or encoder receptive fields.

After denoising and decoding, return
$x_{\mathrm{out}}=(1-m)\odot x_{01}+m\odot\hat x_{01}$.
This final pixel compositing preserves known pixels; latent replacement alone does not, because encoder/decoder receptive fields cross mask boundaries. For an all-zero mask return the observed image directly; for an all-one mask the model must have seen comparable missingness or its result is an extrapolation. The inspected release performs this compositing and mask normalization in its sampling script. A KL replacement must separately declare whether masked-condition posteriors use means or samples and apply that policy in both training and inference.

**Cross-domain use.** Spatial sensor fields or microscopy can use the same two-stage architecture if compression preserves task-relevant structures and conditioning uses only available observations. Replace RGB normalization, VGG perceptual features and discriminator judgments with domain-appropriate quantities; train a new compressor if needed, then calibrate and train its prior. This is architecture reuse, not pretrained-weight validity. For exact symbol strings, calibrated physical measurements or unordered molecular graphs, treating arbitrary arrays as RGB and trusting perceptual realism is an invalid mapping. Preserve topology, units or discrete identities explicitly; an image autoencoder cannot guarantee them.

For a concrete proposed **single-channel field completion** task, use fully observed training fields $q\in\mathbb R^{B\times1\times H\times W}$ and a known physical grid spacing. Split by independent site or time interval before fitting one training-set mean $\mu_q$ and positive standard deviation $\sigma_q$. Normalize to $x=(q-\mu_q)/\sigma_q$ without image clipping. Train a new one-channel encoder/decoder with the same factor-eight, four-latent-channel construction. Replace LPIPS/adversarial terms by mean absolute reconstruction error plus a declared weight on finite-difference gradient error, and mean per-coordinate KL. Compute horizontal and vertical differences divided by their physical spacing on valid adjacent pairs, excluding padded boundaries. Choose weights using held-out physical-value and gradient tolerances; the image recipe's sum-based KL coefficient does not transfer unchanged.

Initialize this compressor and denoiser independently; reuse no RGB weights or optimizer state. Select the lowest held-out value error among compressors satisfying the gradient limit, using the earlier-update tie and no-eligible-compressor rules, then freeze it and calibrate its latent scale. Create binary missingness masks from a declared deployment-relevant distribution; fill missing normalized values with zero before encoding. Use the scaled posterior **mean** of the masked field as a deterministic four-channel condition. For the default factor-eight compressor and four-level U-Net, require image height and width divisible by 64 so that the latent grid also supports three factor-two downsampling stages. Use the same crop origin for fields and masks. Average each aligned, nonoverlapping eight-by-eight mask block to obtain a one-channel missing-fraction map in $[0,1]$ on the $H/8\times W/8$ grid. Append this map to the four-channel condition and four-channel noisy target latent: the input is $B\times9\times H/8\times W/8$ and the noise output is $B\times4\times H/8\times W/8$. This fraction records even small holes but loses their within-block locations; it does not describe the encoder's full receptive-field coverage. Retain the original full-grid binary mask separately. Clean targets still use fresh posterior samples. Train this condition path with the same squared diffusion loss and successful-update policy, with its own rate/warmup selection. Sample, decode, invert the physical normalization and restore observed values exactly by indexed assignment; do not apply RGB range clipping.

Replace the image FID selector with the following field-specific rule. Before comparing denoiser checkpoints, fix held-out site/time fields, deployment-relevant masks, four sampling seeds per field-mask pair, the sampler/time list and all guidance settings. Every validation mask must contain a missing cell; regenerate empty masks before freezing the validation set. For each generated draw, compute mean absolute error in physical units over missing cells, then average equally over the four draws, masks per field and fields. Score the individual draws, not their mean or the best draw. Eligibility requires all draws to be finite, exact restoration of known values, and a predeclared bound on physical-gradient error over valid adjacent pairs with at least one missing cell; average those errors with the same hierarchy. Require at least one such pair per validation mask. Select the eligible checkpoint with the lowest missing-value error, break exact ties toward the earlier successful update, and return its complete checkpoint plus the fixed evaluation specification. Reject empty validation sets; if no checkpoint qualifies, return no eligible field model with the failed conditions. This overrides the image-only denoiser selector, including when EMA weights are evaluated. Keep the test sites/times separate. Compare the selected model against interpolation and compressor reconstruction on the same held-out masks. Four draws are a proposed fixed comparison budget, not a sufficiency claim; changing it requires rescoring all candidates. This defines a usable experiment, not evidence of calibrated uncertainty or recovery of the true missing field.

### B. Change compression or latent channels

Choose compression from a **reconstruction-first** comparison on target data: inspect small objects, text, boundaries and domain measurements, then measure full denoising cost. Changing from $f=8$ to $f=4$ at fixed latent channels quadruples spatial positions; full attention at a corresponding level can require sixteen times the score storage. Latent channel changes alter projection cost and the distribution as well.

A concrete new-compressor procedure copies only shape-compatible encoder/decoder layers as an initialization, changes the stage count or moment/output projections, initializes new layers independently and resets compressor optimizer state. Retrain its complete reconstruction objective, recalibrate $a$, invalidate caches, then train a new latent prior. The copied weights do not preserve the image reconstruction function or latent coordinates. Random final compressor projections allow gradients into upstream layers immediately; a zero whole encoder would not.

If adapting an old denoiser, retain compatible internal weights only as initialization and replace its input/output projections for changed channels with independent random weights. Reset denoiser optimizer/EMA state because its target coordinates changed; do not claim a continuation of the old objective. Start with reconstruction stability, then latent variance/noise statistics, then denoiser peak rate and warmup, then duration/regularization. Compare old compressor plus old prior, new compressor plus a fresh prior, and the proposed warm start at equal total cost. Better reconstructions with worse generations can indicate a harder latent prior, insufficient prior training or recipe mismatch.

### C. Add an aligned condition while preserving the initial denoiser

For a trained unconditional denoiser, extend its first convolution from $c$ to $c+r$ input channels. Copy the old channel weights and bias; set only the new condition-channel kernels to zero. Preserve all remaining operations, modes, scale and schedule. The prediction is initially identical for every condition:

$$
F_{\mathrm{in}}=W_z*z_t+W_y*y+b,\qquad
W_y=0,\qquad
\nabla_{W_y}L=(\nabla_{F_{\mathrm{in}}}L)*y.
$$

The last expression denotes the convolution weight-gradient correlation. It is generally nonzero for informative $y$ and a trained downstream network. If $y$ comes from a new learned encoder, that encoder receives zero task gradient on the first update because $W_y=0$; it can learn after the condition kernels change. Initialize its internal weights independently, rather than zeroing both sides permanently.

Preserve old parameter moments for the old input slices and unchanged layers. For unambiguous bias-correction ages, represent the old and new convolutions as two summed modules with one shared old bias, give the new module a fresh optimizer group and initialize its EMA shadow to zero. Start by freezing old parameters and learning the new path, then optionally unfreeze with a lower backbone rate and a new warmup. Exact initial preservation does not imply preserved trajectories or final quality. Compare the frozen unconditioned model, the zero-path conversion before updates, condition-only adaptation and equal-budget joint fine-tuning. Check condition shuffling and missing-condition handling to detect a model that ignores the new input.

For new text-token information, adding projected tokens directly to an old softmax changes its denominator immediately and is **not** function preserving. To preserve the initial prediction, retain the old attention path and add a separate cross-attention branch with random internal weights and a zero output projection and bias. At the first step only the new exit projection receives task gradients; its internal projections can learn after it opens. With only one condition token, however, the attention weight is identically one: query/key projections receive no task gradient from that attention operation, while the value path can learn class-dependent offsets. Multiple tokens are needed for learned selection among keys. The separate branch adds attention cost. ControlNet is a relevant larger alternative with its own frozen/copied structure; this proposal does not reproduce it.

### D. Change image resolution, depth, width or attention placement

**Resolution:** retain convolutional weights and the same latent scaling; choose padded dimensions satisfying all downsampling stages and transform conditions on the same coordinates. No learned spatial position table needs interpolation in the named U-Net, but text positions remain fixed. GroupNorm, global attention and receptive-field coverage change with image size, so output consistency is not guaranteed. Fine-tune on the new crop distribution if needed, preserve optimizer state only for a true continuation, and shorten/extend the schedule by an explicit new budget. Recheck physical batch size, gradient accumulation, memory and the ratio of feature updates to feature magnitude. Compare direct extrapolation, equal-budget resolution fine-tuning and a matched smaller-image baseline. The paper's fine-tuned inpainting result supports this distinction.

**Depth:** insert a residual block at a same-width, same-resolution position with an identity shortcut, random internal projections and zero last projection. This preserves its local forward map; a new block in the U-Net skip stack requires a matching decoder design and does not preserve the full network automatically. A safe proposed insertion is inside an existing sequential block without changing the saved-feature stack. New exit weights learn first; earlier weights follow. Keep old moments, add fresh state, then check residual magnitudes, peak rate and warmup. Removing a nonzero learned block is not the inverse of this initialization and needs recovery training or distillation.

**Width/heads:** a new head partition changes which coordinates share a softmax even when total width is constant. Wider residual channels also change GroupNorm groups and fan-in. For a concrete retraining candidate, choose widths divisible by normalization groups and head count, build the full architecture, initialize changed projections independently, copy only unaffected modules and reset moments for changed modules. Hold compression fixed so that representation changes do not confound the capacity test. Recheck rate, regularization and training length; compare unchanged-recipe and equally tuned candidates. There is no general function-preserving conversion for this combination of normalization, attention and gated feedforward.

**Attention placement:** to save memory, remove selected high-resolution attention modules and leave their residual identity paths. Copy surviving weights, remove deleted states and fine-tune; their learned contribution is lost immediately. Alternatively substitute an exact attention implementation using the [FlashAttention study](flashattention-2022-io-aware-attention.md) while preserving scale, masks and dropout semantics. That changes execution, not the mathematical attention function, subject to floating-point behavior. Compare total updates and decoded generation latency, not just the attention kernel.

### E. Change sampling budget or train for a different noise endpoint

Shorten the selected-time list while keeping original time embeddings, scale, guidance and training coefficients. Reuse weights unchanged and compare the same starting noises at several step counts, including condition fidelity and diversity. Re-tune guidance and $\eta$ separately from the list; jointly changing all three hides the cause. This is an immediate inference change with no optimizer migration, not a guarantee that fewer evaluations retain quality.

For a newly trained zero-terminal-signal candidate, let $b_t=\sqrt{\bar\alpha_t}$ and set $b'_t=(b_t-b_T)b_1/(b_1-b_T)$ for noisy levels, with a separate clean boundary $b'_0=1$. Use $v_t=b'_t\epsilon-\sqrt{1-(b'_t)^2}z_0$ as the target; recover
$\hat z_0=b'_t z_t-\sqrt{1-(b'_t)^2}\hat v$ and
$\hat\epsilon=\sqrt{1-(b'_t)^2}z_t+b'_t\hat v$.
At the terminal level the target is **$-z_0$**, following the defining equation, not the positive sign in the later paper's adjacent prose. These identities avoid division by zero in the original clean estimate. Use them in the same DDIM transition and begin at the terminal level. This follows [Lin et al., Sections 3.1–3.3](https://arxiv.org/html/2305.08891v4).

This proposal changes both training targets and schedule. Retain a compatible backbone only as initialization; replace and independently initialize the output head, reset all denoiser/conditioner optimizer and EMA state, and retrain or fine-tune with the new objective. The random head sends task gradients into the reused backbone from the first update. Recheck rate/warmup, noise-level loss, brightness range and guidance sensitivity. Do not simply relabel an epsilon checkpoint as a velocity predictor or apply an exactly zero endpoint to a formula that divides by its signal coefficient. Compare separately changing the sampler start, schedule and target under equal fine-tuning budgets.

## Specific limits and candidate improvements

**Lost detail and incompatible distortion.** The compressor learns what its objective rewards; small text, metrology marks or thin boundaries can be lost even with good average perceptual scores. A smaller spatial factor is the nearest direct remedy but raises every denoising step's cost. A concrete proposed alternative freezes the encoder, prior and old decoder, then adds a residual decoder branch $R_\rho(u)$ to predict corrections:
$D'(u)=D(u)+R_\rho(u)$.
First nearest-neighbor upsample raw $u$ by the compressor's spatial factor $f$, using the decoder's output origin and crop coordinates. On that image grid, apply a padded $3\times3$ convolution from $c$ channels to a declared hidden width $r$, SiLU, then a padded $3\times3$ convolution to three RGB channels. An explicit starting candidate is $r=32$, random fan-in-scaled first weights, and **zero final weights and bias**. In the worked case, the shapes are $B\times4\times32\times32$, then $B\times4\times256\times256$, then $B\times32\times256\times256$, then $B\times3\times256\times256$, matching $D(u)$. Crop both branches identically before addition.

Train the new branch on paired reconstruction residuals using pixel and task-critical error, with decoded generated latents included only if a valid supervision protocol exists. The zero exit preserves the old decoder initially. Its weights and bias receive the first task gradients; the first convolution learns after the exit becomes nonzero. Use fresh branch optimizer state and warmup, keep the old networks fixed, and compare reconstruction and generation separately. The added convolutions cost $O(BHW(9cr+27r))$ arithmetic and image-grid activations proportional to $BHW(c+r)$, plus their backward pass during training; they run once after ordinary denoising. This cannot recover information absent from $u$; reject it if it only sharpens plausible but incorrect detail. A decoder-only change can also amplify prior-generated latent errors.

**Observed-data consistency versus plausibility.** A conditional model need not exactly match its observations after downsampling. For a known linear measurement operator $A$ and a full-row-rank system, a concrete output correction is
$x'=x+A^\top(AA^\top)^{-1}(y-Ax)$, implemented by solving the smaller system rather than forming an inverse. It preserves the measured constraint in exact arithmetic, but can introduce artifacts, leave the image range or be unsuitable for noisy observations. Full row rank alone does not guarantee numerical conditioning: check the solve, correction and output for finite values and verify $\|Ax'-y\|$ against a declared absolute/relative tolerance before accepting. If checks fail, return the original candidate labeled uncorrected and the failure, not an exact-consistency claim.

For simple disjoint block averages, add the block's **full mean residual to every pixel**. For example, a four-pixel block with current mean $0.2$ and target mean $0.5$ receives $0.3$ at each pixel, making its new mean $0.5$; dividing that residual by four would undercorrect. Do not clamp afterward and still claim exact equality. No weights or training state change; compare measurement error, perceptual quality and boundary artifacts against image-energy guidance and matched lower-compression models. For unknown blur/degradation, the missing operator is a real dependency: estimate or specify it before making an exact-consistency claim.

**Global structure and memory at larger resolution.** Convolutional execution permits bigger arrays but does not guarantee coherent object counts or composition. Tiling the denoiser or decoder can reduce peak storage but changes global attention and spatial normalization. A concrete approximate decoder-only tiling scheme divides the final latent into overlapping tiles with a halo, decodes each tile, discards the halo's output margin, and blends remaining overlapping pixels using nonnegative weights normalized by their sum. Require nonzero weight coverage everywhere and identical latent coordinates; do not draw independent latent noise per decoder tile. Keep weights fixed initially and compare against full decode on sizes where it fits. A finite halo cannot reproduce global GroupNorm or attention exactly, so reject this approximation when seams or global contrast matter. Attention-free first stages in the paper reduce one source of global dependence but retain normalization effects.

**Sequential denoising cost.** Even compressed generation needs multiple U-Net evaluations. The inherited DDIM method already offers fewer evaluations; stronger compression is not the only option. Consider a smaller denoiser or later distillation only with its additional objective and teacher cost explicitly included. This report provides no distillation recipe because it is a separate method, not a required repair of LDM.

For latent positions $N=HW/f^2$, convolutional work scales with $N$ times channel/kernel costs; self-attention stores scores proportional to $N_i^2$ at each level, while cross-attention scores scale with $N_iM$. Full training adds backward activations, optimizer moments, optional shadows, a frozen encoder forward and possibly cached latents. First-stage training also needs discriminator and perceptual-network computation. Ordinary sampling needs one or two denoiser evaluations per selected time, one conditioner evaluation and one final decode. Image-energy guidance adds decoder/backward work per guided step. Report end-to-end latency, peak memory, cache size and first-stage amortization alongside these asymptotic terms.

## Remaining gaps and sources

The supplied paper and historical release support the main two-stage method, but not an exact replay of every reported result. Remaining historical gaps include full training manifests, effective optimizer/scheduler defaults, null-condition training probability, exact dependency revisions and checkpoint identities behind conflicting table/gallery values. The tutorial makes its replacement conventions explicit. The layout vocabulary and full blind-degradation distribution would need their original configurations before claiming those exact task reproductions.

No training data, pretrained weights or numerical experiments were used here. Initialization, conversion and gradient statements are analytical explanations; proposed performance and stability remain untested. Frozen perceptual weights, a compatible compressor and actual paired conditions remain real dependencies for implementation. Their absence in this reporting environment does not invalidate the written reconstruction.

Primary sources and code locators:

- [Supplied LDM revision](https://arxiv.org/abs/2112.10752v2): Sections 3–5; Figures 1–17; Tables 3, 5–8, 12–18; Appendices A–H.
- [Historical LDM code](https://github.com/CompVis/latent-diffusion/tree/8381e5e557a4d8cc1e878f84f6938930e0eb51b4): autoencoder and diffusion models, attention, distributions, losses, text configuration and inpainting script.
- [Historical first-stage dependencies](https://github.com/CompVis/taming-transformers/tree/24268930bf1dce879235a7fddd0b2355b84d7ea6): quantizer, PatchGAN and perceptual metric.
- [Taming Transformers](https://arxiv.org/abs/2012.09841) and [LSGM](https://arxiv.org/abs/2106.05931): predecessor boundaries.
- [Classifier-Free Diffusion Guidance](https://arxiv.org/pdf/2207.12598): Algorithms 1–2; July 2022 extended version of the cited 2021 workshop paper.
- [Noise schedules and sample steps](https://arxiv.org/html/2305.08891v4): later endpoint/start diagnostics and coupled target change.
- [ControlNet](https://arxiv.org/abs/2302.05543): later protected conditional adaptation, not attributed to LDM.

## Review status

Document review does not establish implementation execution, reproduced benchmark results or measured model benefit.
