# Finite scalar quantization for discrete autoencoders

Finite scalar quantization (FSQ) lets an encoder emit one integer per spatial position without learning a dictionary of vectors. It projects each position to a few real coordinates, rounds each coordinate onto a fixed grid, and numbers the grid points. A decoder consumes the coordinates. A separate model can predict their numbers and feed the resulting grid back to the same decoder. This is useful when a task needs discrete symbols and can afford to train a tokenizer for them. Existing token numbers from another tokenizer carry no transferable meaning by themselves. [Mentzer et al., §§3–4](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=4)

The authors obtained 100% validation vocabulary coverage on ImageNet-256, against 81% for their learned vector quantizer, with similar generated-image quality. A fixed grid removes unused *learned parameters*. It cannot force an encoder to visit every grid point, guarantee balanced frequencies, or ensure the next model can predict the codes. The practical decision is how much information each position should retain at the cost the next model can afford. [Figures 3–4](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=5)

## What changed

In the vector-quantized variational autoencoder (VQ-VAE), an encoder emits $v$. It selects the learned dictionary row $e_k$ with the smallest squared Euclidean distance to $v$. The decoder sees that row. During training, $v+\operatorname{stop}(e_k-v)$ sends reconstruction gradients to the encoder. A separate squared-distance loss moves the selected row toward the detached encoder output, while a commitment loss moves the encoder toward the detached row. The original paper also describes a moving-average alternative for updating rows. In FSQ the encoder learns where to put a representation in a *fixed* grid. The codebook and commitment losses, row updates and row recovery disappear. Learned layers on both sides still matter. [Van den Oord et al., §§3.1–3.2, Eq. 3](https://arxiv.org/pdf/1711.00937#page=3) · [FSQ, §§2–3](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=3)

Bounded scalar quantization predates this work. For example, Mentzer et al. used finite scalar centers and a learned conditional probability model to trade distortion against coded length. The 2024 paper combines a small fixed grid, an explicit bijection to one vocabulary item per position, and a two-stage generative or predictive model. The straight-through gradient and the use of a second model on discrete representations were inherited. A later video application, NVIDIA's Cosmos Tokenizer, uses FSQ with a causal spatiotemporal encoder and decoder. That demonstrates another mapping of data to the grid. Its speed and reconstruction results include those architectural changes. [Mentzer et al. 2018, §§3.1–3.5](https://arxiv.org/pdf/1801.04260#page=3) · [Cosmos Tokenizer, architecture](https://research.nvidia.com/labs/cosmos-lab/cosmos-tokenizer/)

## Encode, number and invert a grid point

Let $L=(L_0,\ldots,L_{d-1})$ be the **ordered** list of levels and $K=\prod_j L_j$ the actual vocabulary size. At each position the encoder supplies $d$ real numbers. Shapes can be $[B,H,W,d]$ for coordinates and $[B,H,W]$ for IDs. No mixing across positions occurs here. The reference uses $\epsilon=10^{-3}$, nearest-even rounding on half ties, and the ordinary tangent for the even-level shift. The supplement and released notebook both say `tan`. Substituting an inverse hyperbolic tangent changes some assignments. [Supplement A.1, printed p. 13](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Supplementary-Conference.pdf#page=1) · [Author notebook, `round_ste` and `FSQ` lines 62–134](https://github.com/google-research/google-research/blob/2ae5194e25eac10e0ac556cfef5921eeebe774ab/fsq/fsq.ipynb#L62-L134) · [JAX rounding](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.round.html)

```text
# All subscripts and IDs start at zero. stop(x) has value x and derivative zero.
# Integer operations below are exact. Use a checked wide integer for products and IDs.
grid(L):
    require d = len(L) > 0; require each L[j] is integral and >= 2
    eps = 0.001
    K = 1
    for j = 0 .. d-1:
        require eps * (L[j] - 1) < 1       # both extreme bins have nonzero width
        basis[j] = K
        K = checked_product(K, L[j])
        m[j] = L[j] // 2
        a[j] = (L[j] - 1) * (1 - eps) / 2
        o[j] = 0 if L[j] is odd else 0.5
        s[j] = tan(o[j] / a[j])
    return L, basis, K, m, a, o, s          # immutable, shared by all positions

encode(z, grid):                           # z[...,d], finite; loops preserve leading indices
    for each leading index p:
        id[p] = 0
        for j = 0 .. d-1:
            u = a[j] * tanh(z[p,j] + s[j]) - o[j]
            r = round_nearest_even(u)
            q[p,j] = (u + stop(r - u)) / m[j]
            digit = integer(stop(r)) + m[j]
            require 0 <= digit < L[j]
            id[p] += digit * basis[j]
    return q, id                           # differentiable decoder input and detached labels

unpack(id, grid):                          # validate the whole input before decoding
    require each id is an integer satisfying 0 <= id < K
    for each leading index p, channel j:
        digit = (id[p] // basis[j]) % L[j]
        q[p,j] = (digit - m[j]) / m[j]
    return q                               # same position and channel order as encode
```

The first coordinate changes fastest. The digit is a nonnegative position within a channel, while $q_j$ is the signed decoder input. An odd channel with $L_j=5$ has outputs $-1,-0.5,0,0.5,1$. An even channel with $L_j=4$ has $-1,-0.5,0,0.5$. Applying a symmetric four-level mapping changes what the decoder receives. The paper's prose numbers items from one, whereas its code starts at zero. The notebook computes digits back from normalized $q$ then sums in floating point and casts to `uint32`. Retaining the rounded integers prevents that detour. A stored ID must carry the same grid order, rounding convention, spatial ordering and tokenizer version on reload. The notebook eagerly constructs a $K\times d$ table for inspection. Neither conversion needs that table. [Paper §3.1](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=4) · [Author notebook, constructor and conversions](https://github.com/google-research/google-research/blob/2ae5194e25eac10e0ac556cfef5921eeebe774ab/fsq/fsq.ipynb#L71-L134)

**Trace to reconstruction.** For $L=(3,4)$ and $z=(0.6,-1)$, the bounded values are about $(0.537,-1.360)$. Rounding gives $(1,-1)$, so the decoder receives $(1,-0.5)$. Digits $(2,1)$ and bases $(1,3)$ yield ID $5$. Unpacking $5$ reproduces the same decoder input. A toy decoder $D(q)=q_0+2q_1$ returns zero on either route. For the even channel, $z=-0.3468$ falls on opposite sides of the $-0.5$ threshold under the published tangent and an inverse hyperbolic tangent. The former gives $q_1=-0.5$, the latter $q_1=0$. A reserved mask token or ID $12$ must be rejected before decoding this grid.

## Train the tokenizer, then learn to predict its IDs

$E,P,Q,D$ below are the encoder trunk, learned input projection, learned decoder-side projection, and decoder trunk. The projections may be the host's last and first layers. They act at each position. The target $y$ can be an image, a depth field, a segmentation, or another reconstructable output. The optional side input $c$ must be available to the decoder in deployment when that model uses it. For MaskGIT, the tokenizer reconstructs the image without a class input. For UViM, a tokenizer can encode target labels with image context. The second model always receives the task input for UViM. [FSQ §§4.1–4.4](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=5) · [UViM, Fig. 1 and §3](https://arxiv.org/pdf/2205.10337#page=2)

```text
# Shapes: E produces [B,H,W,C]; P maps C to d; Q maps d to decoder width.
# host_loss is the chosen host's scalar reconstruction/training criterion, including its
# native perceptual or adversarial generator terms if present. The grid has no loss terms.
tokenizer_step(y, c):
    z = P(E(y, c))
    q, ids = encode(z, grid)
    q_decoder = q                            # differentiable, IDs do not depend on dropout
    if host_uses_random_code_dropout:             # UViM stage-I training option
        for example b:
            threshold = uniform(0, 1)
            keep = [1 - (t+1)/(S+1) > threshold for t = 0 .. S-1]
            shuffle keep uniformly within this example
            multiply every coordinate at each spatial position of q_decoder[b] by keep[t]
    pred = D(Q(q_decoder), c)
    loss = host_loss(pred, y)
    update E, P, Q, D with their gradients of loss using the host optimizer
    return pred, loss                      # GAN hosts also keep their discriminator update

# Every stage-II routine uses the same frozen E,P,Q,D in inference mode.
# All examples here have the same nonempty H x W grid. Flatten and restore in row-major order.
labels(y, c):
    _, ids = encode(P(E(y, c)), grid)
    return flatten_spatial(ids)            # [B,S], S = H*W

render(ids_flat, c):
    ids = reshape_spatial(ids_flat, H, W)
    return D(Q(unpack(ids, grid)), c)

# UViM-style autoregressive caller. BOS is a separate input symbol, never a target.
train_causal_prior(y, task_image, c):
    ids = labels(y, c)
    history = concat_columns(BOS for each example, ids[:,:S-1])
    logits = causal_prior(task_image, history)          # [B,S,K], no future-token access
    update only prior on mean over (b,t) of -log_softmax(logits[b,t])[ids[b,t]]

predict_dense(task_image, c):
    history = [BOS] for each example
    for t = 0 .. S-1:
        logits = causal_prior(task_image, history)[:,-1,:]
        append one categorical draw from softmax(logits) to each example's history
    return render(history[:,1:], c)
```

The original UViM depth and panoptic configurations use random code dropout. For two positions with a threshold of 0.5, exactly one vector survives, selected by the permutation. The dropped site's decoder input becomes zero; its reconstruction gradient to the encoder is zero on that step. Its original ID remains the stage-II label. For validation or inference, run the full grid without dropout. UViM's VQ trunk standardizes each vector before dictionary lookup. That host code predates FSQ; the released quantizer alone does not show precisely which upstream preprocessing the FSQ experiment retained. Preserve the actual checkpoint's encoder path when exchanging cached IDs. [UViM source, encoder](https://github.com/google-research/big_vision/blob/0127fb6b337ee2a27bf4e54dea79cff176527356/big_vision/models/proj/uvim/vit.py#L221-L228) · [Decoder mask before projection](https://github.com/google-research/big_vision/blob/0127fb6b337ee2a27bf4e54dea79cff176527356/big_vision/models/proj/uvim/vit.py#L275-L295) · [Panoptic configuration](https://github.com/google-research/big_vision/blob/0127fb6b337ee2a27bf4e54dea79cff176527356/big_vision/configs/proj/uvim/vqvae_coco_panoptic.py#L75-L81) · [Depth configuration](https://github.com/google-research/big_vision/blob/0127fb6b337ee2a27bf4e54dea79cff176527356/big_vision/configs/proj/uvim/vqvae_nyu_depth.py#L84-L91)

The straight-through estimator makes the derivative of the rounding operation one. It leaves both the bound and the decoder normalization in the backward path. For upstream derivative $g_j=\partial\mathcal L/\partial q_j$, the surrogate gradient to $z_j$ is $g_j(a_j/m_j)[1-\tanh^2(z_j+s_j)]$. In the example above, take $D(q)$ as defined and loss $(D(q)-1)^2/2$. Then $g=(-1,-2)$, giving encoder-output gradients about $(-0.711,-1.005)$. Packing and unpacking the IDs *during tokenizer training* would give the same forward prediction while cutting this gradient. High saturation can also make it tiny. After freezing the tokenizer, reconstructing from IDs is exactly the intended route. With a one-position target ID $5$, the causal prior learns class $5$ from the start symbol and image. At prediction time a draw of $5$ gives the same zero-valued toy reconstruction without seeing the target. [Supplement A.1](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Supplementary-Conference.pdf#page=1)

**Masked image generation.** MaskGIT trains a bidirectional prior on missing ID positions. The FSQ experiment raises the minimum fraction masked and adds classifier-free guidance, which combines conditional and unconditional logits during sampling. The blocks below show the reported fraction and guidance equation with the reference MaskGIT confidence-sampling rule. For training, the published host configuration uses label smoothing 0.1, and its weighted-loss helper averages within each example before averaging examples. It smooths over the number of classes actually passed to the loss. The FSQ trainer that connected the two was not released in the inspected notebook. The port below uses the host loss with $C=K$ image classes; a host that trains on the full joint vocabulary must use its actual $C$ to reproduce that objective. For sampling, the released host explicitly slices to the first $K$ image classes. `MASK` and the class condition cannot be predicted as image IDs. [Host configuration](https://github.com/google-research/maskgit/blob/d7c8ec06cb8e13525bf68c61b928320d3bf4d3f7/maskgit/configs/maskgit_class_cond_config.py#L41-L46) · [Weighted sequence loss](https://github.com/google-research/maskgit/blob/d7c8ec06cb8e13525bf68c61b928320d3bf4d3f7/maskgit/libml/losses.py#L258-L280) · [Full host vocabulary and inference slice](https://github.com/google-research/maskgit/blob/d7c8ec06cb8e13525bf68c61b928320d3bf4d3f7/maskgit/inference.py#L45-L95) [FSQ §4.3](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=6) · [Supplement A.4.2–3](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Supplementary-Conference.pdf#page=6) · [MaskGIT `decode`, lines 123–170](https://github.com/google-research/maskgit/blob/d7c8ec06cb8e13525bf68c61b928320d3bf4d3f7/maskgit/libml/parallel_decode.py#L123-L170)

```text
train_masked_prior(images, classes):
    ids = labels(images, no_context)
    for each example b:
        r = max(uniform(0,1), 1 - 2*acos(0.45)/pi)
        n = ceil(S * cos(pi*(1-r)/2))
        M[b] = choose n distinct spatial positions uniformly
        inp[b] = ids[b] with positions M[b] replaced by MASK
        cond[b] = missing_class with probability 0.1, else classes[b]
    logits = masked_prior(inp, cond)          # image positions, C training classes (K in this port)
    for each example b:
        for t in M[b]:
            logp = log_softmax(logits[b,t])   # normalization includes every training class
            term[t] = -0.9*logp[ids[b,t]] - 0.1*mean(logp over the C classes)
        example_loss[b] = sum(term[t] for t in M[b]) / len(M[b])
    loss = mean(example_loss)
    update only masked_prior on loss

sample_image(cls, T, alpha, choice_temperature):       # one example, T >= 1, S >= 1
    ids = [MASK] * S
    for step = 1 .. T:
        J = positions where ids == MASK
        lc = masked_prior(ids, cls); lu = masked_prior(ids, missing_class)
        dist = softmax_over_K(lc[...,:K] + alpha * (lc[...,:K] - lu[...,:K]))
        proposal = copy(ids)
        for t in J:
            proposal[t] = categorical(dist[t])
            score[t] = log(dist[t,proposal[t]]) + choice_temperature*(1-step/T)*gumbel()
        if step == T: return render(proposal, no_context)  # before any re-masking
        n = max(1, min(len(J)-1, floor(S*cos(pi*step/(2*T)))))
        ids = proposal with the n lowest-scoring positions in J replaced by MASK
        # Break exact ties by smaller spatial position (portable choice).
```

For two positions and two steps, suppose both initially draw $[5,9]$ and the first has lower confidence. Only the first returns to `MASK`. If it draws $2$ next, the decoder receives $[2,9]$, preserving position two. The released caller prepends a known class position. Even when just one image position remains unknown, the prefix supplies an infinite-confidence position and the unknown can be masked again. The portable rule selects exactly the specified number, while the source compares confidences strictly below a ranked threshold and can select fewer on ties. The class prefix is removed before decoding. Reading the final *proposal* prevents a mask from reaching the decoder. The paper uses 12 generation steps for its main result. Positive guidance amplifies the conditional-minus-unconditional difference in the equation, despite prose below the equation describing a pull toward the unconditional prediction. [FSQ §§4.3–4.4](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=6)

## Choosing the grid and interpreting the evidence

Figure 1 shows a three-channel, three-level grid with 27 points. Its right panel draws a different operation, selecting an entire learned row. Figure 2 overlays a continuous bounding curve and five rounded plateaus for one coordinate. Neither diagram specifies the even-level shift, the ID radix, or how a prior learns to generate valid scenes. [Figures 1–2](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=2)

| Comparison | What the evidence supports |
|---|---|
| MaskGIT on 128-pixel ImageNet, 100 tokenizer epochs and 200 prior epochs | Across Figures 3a–d, larger FSQ grids improve reconstruction Fréchet Inception Distance (FID, lower is better). The gain in sampling FID flattens around $2^{12}$; compression cost continues rising. The VQ comparator includes an entropy penalty and loses active codes at large sizes. The usage panel plots **count**, whereas reported percentage coverage divides the count by the actual $K$. |
| MaskGIT on 256-pixel ImageNet, 1M tokenizer updates at batch 512 and 2.5M prior updates at batch 256 | FSQ with $8\cdot5^3=1000$ codes gives sampling FID 4.534 at guidance 0.2, precision 0.864, recall 0.453. The authors' VQ with 1,024 codes gives 4.509 at 0.1, precision 0.860, recall 0.465. Figure 4 sweeps guidance, Figure 5 shows examples. The two best FIDs use different inference settings and have no displayed uncertainty. |
| UViM, three independently trained second-stage predictors per task | With FSQ versus VQ, NYU Depth v2 root mean squared error is $0.473\pm0.012$ versus $0.468\pm0.012$. COCO panoptic quality is 43.2 versus 43.4 (higher is better). ImageNet colorization FID on 5,000 examples is 17.55 versus 16.90. Depth usage is 99% for both, and VQ without splitting drops to 0.78% with error 0.490. Without tokenizer image context, panoptic quality falls to 40.2 for FSQ and 39.0 for VQ. Figure 6 shows jagged depth edges in the no-splitting example. |

The public MaskGIT configuration specifies 2M prior updates. For the FSQ experiment, the main paper explicitly reports 2.5M. Reconstructing its training budget therefore requires the paper as well as the inherited host configuration. [MaskGIT reference config](https://github.com/google-research/maskgit/blob/d7c8ec06cb8e13525bf68c61b928320d3bf4d3f7/maskgit/configs/maskgit_class_cond_config.py#L29-L42) · [FSQ §4.3](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=6)

The FID comparison uses the authors' stated evaluation pipeline. Reconstruction FID evaluates 50,000 reconstructed validation images against training-set statistics. Sampling FID evaluates generated images. Coverage counts a code once even if it occurs millions of times. None measures conditional coding cost directly. For validation symbols $i_t$ with shared coding order and histories $h_t$, the ideal model-based length averages $-\log_2 p(i_t\mid h_t)$. A real bitstream additionally requires a synchronized entropy model, ordering, coder and format. For their masked-prior cost the authors use a deterministic reveal schedule from *Masking Transformers Twice*. Both endpoints can determine each next group using already decoded groups. All symbols in one group use probabilities computed before any symbol in that group is revealed. The stochastic sample-and-remask loop above requires different information. [FSQ §4.2](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=6) · [M2T, §4 and Figure 5](https://openaccess.thecvf.com/content/ICCV2023/papers/Mentzer_M2T_Masking_Transformers_Twice_for_Faster_Decoding_ICCV_2023_paper.pdf#page=5) For example, fixed-width packing takes 13 bits for each UViM FSQ ID versus 12 bits for its VQ comparator, even though the two were compared at the same nominal target. Raw integer storage, fixed-width packing at $\lceil\log_2 K\rceil$ bits per token, and an entropy-coded bitstream have different costs. [FSQ §§4.2, 5.1, Figures 3–6 and Table 2](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=5)

To match a reference model, hold the number and order of positions fixed, choose an actual product near its vocabulary size, then compare held-out reconstruction, occupancy, prior log loss and the final task metric. Table 1 and Appendix A.4.4 give $[7,5,5,5,5]$ or 4,375 IDs for the UViM 4,096 target; the shorter tuple in the appendix's sweep table would yield just 875. The authors favor at least five levels per coordinate at typical budgets. Their smallest sweep uses $[5,3]$ for a 16-code target, and Figure 13 varies several settings together. Compare alternative level factorizations at similar $K$ before generalizing this preference. Measure the fraction of highly saturated channels and the marginal counts **as well as** joint coverage. An encoder that always outputs zero uses one code even on an enormous grid. [Main Table 1 and §4.4](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=4) · [Supplement A.4, Fig. 13](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Supplementary-Conference.pdf#page=6)

A fixed grid point cannot drift away from encoder outputs, and there is no competition to update an unvisited row. The encoder and decoder can learn a nonlinear map around a simple grid. Both facts make the authors' account plausible. The comparisons also change latent width, losses, actual vocabulary size and often projection parameters. To distinguish grid geometry from poor VQ optimization, compare a tuned low-dimensional learned dictionary with matched outer networks, token budget, positions, prior and training budget. Report it alongside the original entropy-regularized or split VQ and FSQ. The depth split ablation tests row recovery for one VQ system. It does not isolate every change in FSQ. [FSQ §§3.3, 4.4, 5](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=7)

## Where it transfers and what it costs

- **Reconstruct or generate images.** Train the two stages on aligned positions. When changing a pretrained VQ tokenizer to FSQ, reuse compatible trunks as initial weights if desired. Resize or replace the two bottleneck projections, discard learned codebook state, retrain the tokenizer, and re-encode targets. A pretrained prior tied to the old IDs requires a verified vocabulary mapping or retraining. Matching $K$ alone cannot establish such a mapping.
- **Predict dense labels from images.** The tokenizer can use target labels during training. At inference the predictor sees the available image and the decoder sees only allowed context plus predicted IDs. Directly encoding the true test depth map would assume the answer is available. A decoder dependent on unavailable context needs to be retrained under the new information restriction. [UViM Fig. 1](https://arxiv.org/pdf/2205.10337#page=2)
- **Represent video.** A causal video tokenizer can assign one number to each position in a compressed space-time grid. Prediction and reconstruction must respect temporal order, and the chosen encoder receptive field controls when a token becomes available. Image checkpoints and their measured quality do not transfer automatically. [Cosmos Tokenizer](https://research.nvidia.com/labs/cosmos-lab/cosmos-tokenizer/)

For $N$ positions, grid arithmetic costs order $Nd$ in forward and backward. Brute-force VQ distances cost order $NKD_v$ for row width $D_v$, although lookup from a known ID is cheap. FSQ removes $KD_v$ trainable scalars, their optimizer state, and any row-recovery statistics. It still pays for the projections, trunk activations, their gradients and optimizer updates. An eager inspection table costs order $Kd$ once. Frozen label encoding can be cached as $N$ IDs if the preprocessing, spatial layout, and tokenizer checkpoint match. A flat prior with hidden width $h$ still needs order $hK$ output weights and order $NhK$ projection work per full pass, plus logits, normalization and backward storage in training. Both priors also pay for their input embeddings. Masked sampling calls the prior repeatedly, and conditional guidance evaluates two conditions per step. Validation must include encoding, real reconstruction and prior-driven decoding. The supplement measured **678 ms for each complete sampler** for eight images, 16 iterations, one TPUv3 core, mean of ten trials. A cheaper quantizer alone did not speed up that benchmark. [FSQ §3.3](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Paper-Conference.pdf#page=4) · [Supplement A.5, Table 3](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2dd53601de57c773343a7cdf09fae1c-Supplementary-Conference.pdf#page=7)

## A smaller prediction head for a frozen FSQ tokenizer

**Proposed modification.** Consider this when the flat vocabulary projection or its logits demonstrably constrain memory or latency. Keep the exact tokenizer, input embeddings, previous-ID history, causal transformer and decoder. Replace its single $K$-class output layer with one categorical head per digit. Their product assumes within-position conditional independence given the same hidden state. The following conversion gives a deterministic starting point from a pretrained *affine* flat head, including its biases. It projects the old **logits**, not the old probabilities, onto additive digit effects under uniformly weighted grid points. It is exact in distribution only when the old logits are additive over digits up to a class-independent constant. A later neighboring method, FQGAN, uses learned sub-codebooks and an autoregressive head that can condition a subcode on earlier ones. Their FAR-Large model at guidance 1.75 gave generation FID 5.19 with independent linear heads versus 4.37 with the sequential head at top-4,096 sampling. At top-8,192 the values were 6.90 and 3.74. This comparison supports testing the sequential alternative when dependence matters. Its learned tokenizer and training differ from this frozen-FSQ conversion. [Bai et al., §3 and Table 4](https://arxiv.org/html/2411.16681v1#S4.T4)

```text
# A[k] = old flat head's row [weights..., bias]; feature x = [hidden..., 1].
# Leave the original K-row input embedding in place, including when it was tied to A.
convert_head(A, grid):
    overall = mean(A[k] over k = 0 .. K-1)
    for j = 0 .. d-1, v = 0 .. L[j]-1:
        rows = {k: (k // basis[j]) % L[j] == v}
        V[j,v] = mean(A[k] over rows) - overall
    return new independent trainable rows V              # fresh optimizer moments

train_digits(ids, task_image):                          # frozen tokenizer and prior trunk
    history = concat_columns(BOS for each example, ids[:,:S-1])
    h = frozen_causal_trunk(task_image, history)         # [B,S,h], frozen inference state
    for each (b,t), j:
        v = (ids[b,t] // basis[j]) % L[j]
        x = concat(h[b,t], 1)
        logits = V[j] @ x
        term[b,t,j] = -log_softmax(logits)[v]
    loss = sum(term) / (B*S)                            # joint negative log likelihood per ID
    update only V on loss

flat_refit_control(A):                        # check mean held-out loss with both heads at step zero
    flat = independent_copy(A)                # copy row weights AND biases, including tied weights
    freeze the original input embedding and trunk in inference mode
    fit flat on the same batches by minimizing mean over (b,t) of -log_softmax(flat @ x[b,t])[ids[b,t]]
    # x[b,t] = concat(frozen_causal_trunk(task_image, shifted_history)[b,t], 1), as above
    return flat                               # compare with the original deployed flat model too

predict_digits(task_image, c):
    history = [BOS] for each example
    for t = 0 .. S-1:
        x = append_feature_one(frozen_causal_trunk(task_image, history)[:,-1,:])
        id = zero for each example
        for j = 0 .. d-1:
            v = one independent categorical draw per example from softmax(V[j] @ x)
            id += v * basis[j]
        append id to each example's history
    return render(history[:,1:], c)
```

For a two-digit binary vocabulary and old bias-only rows $(0,1,2,3)$, the centered heads are $(-0.5,0.5)$ and $(-1,1)$. Their summed logits equal the original logits minus $1.5$ at every ID. Drawing digits $(1,0)$ yields ID $1$, which is fed back and decoded in the old order. Conversely, if IDs $0$ and $3$ are equally likely and off-diagonal pairs have negligible probability for one context, each digit is individually almost uniform. The independent heads then put about half their joint mass on off-diagonal pairs. An expressive conditioning trunk cannot resolve dependence that remains for the *same* context. Under fixed labels and a fixed grid, encoding and deterministic ID-to-output reconstruction are preserved for any weights. Generated distributions and histories can change on the very first predicted ID.

Each head row receives the usual softmax residual times its input, $(p_v-\mathbf1[v=v_{\rm target}])x/(BS)$ per position. Even equal initial rows can separate on the first update when their conditional target counts or features differ. Balanced contradictory examples can cancel. Frozen shared weights, normalization buffers, tokenizer and input embeddings receive no update; the old output-only parameters and their optimizer slots leave the active model. Save the old checkpoint and a new head configuration. Resume the converted model with its own weights, optimizer, schedule and random state. Copying old moments into an averaged row has no established justification.

Start by comparing conversion at zero steps on identical cached targets. Next use the original prior's optimizer, batch, peak rate, warmup, decay and update count for both a flat head refit and the digit-head refit with the same frozen trunk. Initialize fresh optimizer state for both. This tests behavior under the unchanged recipe. For a budgeted retune, bracket the existing head peak rate with half and twice that rate for both heads, use identical validation intervals and example budgets, and retain the same warmup and decay fractions initially. If the first updates cause abrupt validation loss spikes, test a smaller peak or longer warmup within that budget. Report training time, complete sampling latency, peak memory, held-out joint bits per ID and downstream quality. The flat head emits $K$ logits per position and the digit heads emit $\sum_j L_j$. These counts coincide for a single coordinate or a pair of binary coordinates. With an originally untied flat head, its output weights shrink as well when $\sum_j L_j<K$. With a tied head, the old weights still serve as input embeddings, and the new independent digit weights can *increase* deployed parameter memory. Count unique storage against the original tied deployment and training memory against the independently trainable flat control. The two comparisons answer different questions. Conversion can accumulate all digit-group sums in one pass per old row, in order $Kdh$ work. Reject the change if the measured full-system savings miss the deployment target or the agreed quality/bit budget fails. Compare a conditional digit head under the same budget to test whether joint dependence explains a loss. A failed learning-rate sweep alone cannot distinguish lost dependence from a badly fitted head.

## Evidence and review

The attached paper, conference supplement and pinned demonstration establish the quantizer. The authors' notebook includes single-vector and spatial round-trip examples. It does not supply a frozen FSQ checkpoint or the complete training changes for both host systems. Figures 7–12 illustrate what the model decodes, including mixed spatial codes, marginal samples and local texture edits; these examples cannot establish a fixed meaning for each ID. The hand calculations and head conversion above are analytical. No implementation was executed and no transfer or speedup was measured for this study. Source inspection
