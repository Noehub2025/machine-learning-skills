# Linear Attention: Transformers as Recurrent Networks

## Conclusion and scope

Linear Attention replaces softmax attention with a finite positive feature kernel. Associativity then removes the matrix of all token pairs. For causal generation, each head retains a matrix of key–value associations and a normalizing vector, updates them once per input token, and reads them with the current query. This reduces attention work per generated token to a quantity independent of the preceding sequence length. It does **not** preserve a pretrained softmax model's function, make all training memory constant, or guarantee better accuracy.

The supplied paper is Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020, arXiv revision 3 dated 31 August 2020, 17 pages including appendices. All pages and all nine figures, five tables and Algorithm 1 were inspected. The engineering reconstruction distinguishes the paper, the September 2020 experiment release, a March 2023 library revision, and explicit portable choices. [P1; C1; C2]

The report teaches full and causal attention, complete gradients, recurrent generation, image likelihoods, copy-task supervision and a bounded speech-transfer construction. It covers feature-width changes, controlled forgetting and a numerically rescaled cache. No model was run. Source reconstruction, document acceptance and demonstrated model benefit are separate.

## Method coverage

| Component | Coverage and decision |
| --- | --- |
| Kernel substitution and associative evaluation | Complete; distinguish exact evaluation of the chosen kernel from approximation of softmax |
| Causal numerator and denominator | Complete forward and backward; Algorithm 1 alone omits denominator differentiation |
| Transformer integration and persistent state | Complete declared post-normalization stack, positions, reset rules, training and inference |
| Image experiments | Complete byte order, shifted supervision, logistic-mixture likelihood and consistent generation; release discrepancies are explicit |
| Copy experiment | Define tokens, separator, supervised positions and classifier; inherited stack and optimizer are shared |
| Speech experiment | Explain original evidence and provide a declared Connectionist Temporal Classification (CTC) transfer; exact historical frontend/decoder and ambiguous model width are not recovered |
| Adaptation and limits | Implementable feature expansion, forgetting and cache averaging; later alternative mechanisms guide decisions without claiming their entire recipes were reconstructed |

## Construction and development

Start with a query, key and value for every token. Softmax attention forms a score for each permitted query–key pair, exponentiates it, normalizes across keys, and averages the values. The relevant predecessor is this computation, not merely a recurrent network with the same output shape.

For one head let raw query and key dimension be $D$, value dimension $M$, and feature dimension $C$. Write column vectors $q_i=\phi(Q_i)$ and $k_j=\phi(K_j)$. With permitted keys $\mathcal A_i$,

$$
y_i=\frac{\sum_{j\in\mathcal A_i}(q_i^\top k_j)v_j}
{\sum_{j\in\mathcal A_i}q_i^\top k_j+\epsilon}
=\frac{S_i^\top q_i}{z_i^\top q_i+\epsilon},\qquad
S_i=\sum_{j\in\mathcal A_i}k_jv_j^\top,\quad z_i=\sum_{j\in\mathcal A_i}k_j.
$$

Here $S_i$ has shape $C\times M$, $z_i$ has shape $C$, and $y_i$ has shape $M$. The paper's mathematical denominator has no $\epsilon$; the inspected library adds $10^{-6}$. This report uses that additive constant, so weights sum to slightly less than one. A clamp is a different operation.

The selected feature map is $\phi(x)=x+1$ for $x>0$ and $\phi(x)=\exp(x)$ otherwise, elementwise. It equals exponential linear unit plus one, with $C=D$. Use this direct piecewise form to avoid cancellation from computing an exponential, subtracting one and then adding one in floating point. Its derivative is one on the positive branch and $\exp(x)$ on the other. No softmax temperature factor is silently added. [P1, §§3.1–3.2; C1, feature map and linear attention]

For unrestricted attention, all queries share the same sums. For causal attention, $\mathcal A_i=\{1,\ldots,i\}$, and the sums become prefix recurrences. Inserting the current key **before** reading includes the diagonal. Autoregressive safety comes from shifting the prediction target, not from excluding the current input.

Tsai et al. provide the preceding kernel interpretation of attention. Shen et al.'s concurrent Efficient Attention uses matrix reassociation and distinguishes scaling normalization from its separately normalized softmax variant. Neither observation implies that ordinary row-wise softmax can be moved through matrix multiplication unchanged. Chronology alone does not establish priority. [P2, §2; P3, §3]

Later Performer work approximates the exponential softmax kernel with positive random features. That addresses similarity to softmax; it is different from choosing the deterministic exponential-linear-unit kernel here. A finite random kernel estimate and its normalized ratio must not be described as exactly unbiased softmax attention. A changing random feature basis also invalidates an existing recurrent cache. [P4, §2]

Schlag et al. interpret the accumulated outer products as fast weights: a small network writes associations into a temporary matrix. This explains both finite associative capacity and interference when repeatedly storing incompatible values under similar keys. Their selective delta update corrects a retrieved association; it is not equivalent to an unbounded additive sum. These later results support specific failure hypotheses, not a retrospective proof that every original accuracy difference came from capacity. [P5, §§3–4]

## What the diagrams establish

The paper contains performance and sample figures rather than a full network architecture diagram. Equations 5–7 and 10–13, Algorithm 1 and Appendix A jointly define the computational structure. Algorithm 1's forward prefix and reverse suffix accumulators are essential: its backward pass is for the **unnormalized numerator**, with the fraction handled separately.

| Inspected visual | Engineering consequence |
| --- | --- |
| Figure 1, page 6 | Synthetic attention forward/backward time and memory use inverse-length batch sizes and report per-sample quantities. This is not a complete-model training-memory measurement. Reformer attention is evaluated without its reversible-layer saving. |
| Figure 2, page 6 | Copy-task loss versus updates shows different convergence trajectories. Similar final performance does not mean interchangeable early optimization. |
| Figures 3–4, page 8; Figures 6–9, pages 14–17 | Samples and completions show qualitative behavior. They do not establish calibrated diversity, global coverage or unconditional first-pixel modeling. |
| Figure 5, page 12 | Image curves use epochs; speech curves use elapsed hours. The axes support different efficiency comparisons. |
| Tables 1–3, pages 7–8 | Task quality and throughput trade off; speech accuracy is worse than softmax despite faster epochs. |
| Tables 4–5, page 13 | Cached and uncached softmax, large-batch throughput and single-image latency must be reported separately. |

## Evidence and possible causes

MNIST uses eight layers, eight heads, model width 256, head width 32 and feed-forward width 1024. The paper reports 250 epochs, batch size 10 and learning rate $10^{-4}$. Linear Attention reaches 0.644 bits per dimension versus softmax's 0.621. CIFAR-10 uses 16 layers and a seven-day budget; the linear model completes roughly three times as many epochs and uses a different batch size. Its 3.40 versus 3.47 bits per dimension therefore does not isolate an architectural advantage under equal optimization exposure. [P1, §4.2, Tables 1–2]

The prominent CIFAR generation ratio is $17.85/0.004\approx4462$, using the uncached softmax throughput baseline. With cached keys and values the throughput ratio is $17.85/0.32\approx55.8$. At batch size one on the reported GPU, cached softmax takes 70.4 seconds and Linear Attention 61.3 seconds, only about $1.15$ times faster. These conditions answer different deployment questions. Appendix C's prose says 6.6 times faster than uncached softmax at batch size one, but its table gives $300.1/61.3\approx4.90$; use the tabulated numbers rather than silently reconciling them. [P1, Appendix C, Tables 4–5]

On Wall Street Journal speech, the phoneme error rates are 8.08 for Linear Attention and 5.12 for softmax, while epoch times are 824 and 2711 seconds. Faster attention does not establish equal representation quality. The task uses noncausal attention and CTC, not autoregressive image decoding. [P1, §4.3, Table 3]

Useful discriminating comparisons retain the same data split, model width, optimization budget and evaluation contract, then separately compare equal updates, equal elapsed training time and fixed-batch inference latency. To distinguish memory interference from insufficient tuning, vary feature width while holding the residual width fixed, and compare retrieval errors by dependency distance. A failure after limited retuning remains compatible with several causes.

## Implement the method

### 1. Define alignment, masks and the stack

Use a batch of independent sequences with length $N$, batch size $B$, residual width $F$ and $H$ heads. Inputs have shape $B\times N\times F$. Separate biased linear projections produce queries and keys of shape $B\times H\times N\times D$ and values of shape $B\times H\times N\times M$. Concatenate head outputs and project from $HM$ to $F$. Do not assume that changing head count also preserves head dimensions.

For each layer use the inspected library's order:

$$
u=\operatorname{LN}_1(x+\operatorname{Dropout}(\operatorname{Attention}(x))),\qquad
x'=\operatorname{LN}_2(u+\operatorname{Dropout}(W_2\operatorname{Dropout}(\operatorname{ReLU}(W_1u+b_1))+b_2)).
$$

Layer Normalization computes each token's mean and population variance across its $F$ channels, normalizes with the stated variance offset, then applies a trainable per-channel scale and bias. The feed-forward hidden width is 1024 for the image configuration. Apply a final Layer Normalization after the last layer, as enabled by the inspected builder. Dropout probability is 0.1; disable it during evaluation and generation. There is no separately sampled pairwise attention dropout in the selected linear kernel, even though the experiment parser accepts an attention-dropout argument. [C1, encoder, builder and attention classes; C2, image configuration]

For a portable fresh model, initialize each linear weight independently with Xavier uniform bounds $\sqrt{6/(\mathrm{fan}_{in}+\mathrm{fan}_{out})}$, biases to zero, token embeddings with independent normal standard deviation 0.02, and normalization scale/bias to one/zero with variance offset $10^{-5}$. These are explicit tutorial choices, not recovered historical initialization. Nonzero independent projections permit query, key and value learning from the first loss; all-zero projections would produce identical positive keys and can suppress useful gradients.

Require aligned key/value objects. For variable lengths, set invalid key features to zero **after** applying $\phi$, and exclude padded queries from the loss and returned predictions. Zeroing a raw padded key first is wrong because $\phi(0)=1$. Filter nonfinite padding values before projections rather than relying on zero times a nonfinite value. Reset state at every independent sequence boundary. A batch must not share one cache across examples.

Unrestricted shared sums and causal prefixes support their corresponding masks. Arbitrary graph adjacency, query-dependent exclusions or additive relative-position biases do not automatically factor into these sums. Treat those as different kernels or use an explicit compatible mechanism; never silently ignore the mask.

### 2. Compute attention and its complete gradient

The following pseudocode operates on one sequence and head; apply it independently over batch, head and layer.

~~~text
positive_feature(x) = elementwise(x+1 if x>0 else exp(x))
S = zeros(C, M); z = zeros(C); valid_count = 0
if noncausal:
    for j where key_is_valid[j]:
        k = positive_feature(raw_key[j]); S += outer(k,value[j]); z += k; valid_count += 1
    require finite(S,z)
    for i where query_is_valid[i]:
        require valid_count > 0
        q = positive_feature(raw_query[i]); d = dot(z,q)+epsilon; n = transpose(S) @ q
        require finite(q,d,n) and d>0; require finite(n/d); emit n/d
    return
for position i in causal order:
    q = positive_feature(raw_query[i]) if query_is_valid[i] else zeros(C)
    k = positive_feature(raw_key[i]) if key_is_valid[i] else zeros(C)
    valid_count += int(key_is_valid[i])
    if query_is_valid[i]: require valid_count > 0
    v = value[i] if key_is_valid[i] else zeros(M)
    candidate_S = S + outer(k, v)
    candidate_z = z + k
    require finite(candidate_S, candidate_z, q)
    numerator = transpose(candidate_S) @ q
    denominator = dot(candidate_z, q) + epsilon
    require finite(numerator, denominator) and denominator > 0
    output = numerator / denominator
    require finite(output)
    S, z = candidate_S, candidate_z
    emit output at this position if query_is_valid[i]
~~~

For noncausal attention first sum all valid keys, then evaluate every valid query against that fixed state. For a genuine empty sequence return no outputs; a valid query with no valid keys has no useful evidence, so reject that input contract rather than treating its zero output as normal attention.

To derive the full causal backward, append a constant one to every value: $w_i=[v_i;1]$, and define $A_i=\sum_{j\leq i}k_jw_j^\top$, of shape $C\times(M+1)$. Let $n_i$ be the first $M$ components of $A_i^\top q_i$ and $d_i$ its last component plus $\epsilon$. Given output gradient $g_i$, form

$$
h_i=\left[g_i/d_i;\ -g_i^\top n_i/d_i^2\right].
$$

Then a forward reconstruction and reverse scan suffice:

~~~text
A = zeros(C, M+1)
for i from first to last:
    k[i] = positive_feature(raw_key[i]) if key_is_valid[i] else zeros(C)
    w[i] = concat(value[i],1) if key_is_valid[i] else zeros(M+1)
    q[i] = positive_feature(raw_query[i]) if query_is_valid[i] else zeros(C)
    A += outer(k[i],w[i])
    y_aug = transpose(A) @ q[i]; n = y_aug[:M]; d = y_aug[M]+epsilon
    if query_is_valid[i]:
        require finite(n,d) and d>0
        h[i] = concat(upstream[i]/d, -dot(upstream[i],n)/(d*d))
    else: h[i] = zeros(M+1)
    grad_q[i] = A @ h[i]
R = zeros(C, M+1)
for i from last to first:
    R += outer(q[i], h[i])
    grad_k[i] = R @ w[i]
    grad_w = transpose(R) @ k[i]
    grad_v[i] = grad_w[:M] if key_is_valid[i] else zeros(M)
    if key_is_valid[i]: grad_raw_key[i] = grad_k[i] * derivative_phi(raw_key[i])
    else: grad_raw_key[i] = zeros(C)
    if query_is_valid[i]: grad_raw_query[i] = grad_q[i] * derivative_phi(raw_query[i])
    else: grad_raw_query[i] = zeros(C)
# derivative_phi(x) is 1 for x>0 and exp(x) elsewhere, elementwise.
~~~

The last coordinate of $w_i$ is constant and receives no parameter gradient. Apply the feature-map derivative to obtain raw query/key gradients. Masked keys receive zero raw-key/value gradients; excluded queries have $g_i=0$. Reset both scans at segment boundaries. The ordinary projection, residual, normalization and feed-forward operations then backpropagate to their weights. This derivation supplies the denominator path missing from a literal transcription of Algorithm 1. It assumes first-order derivatives; higher-order differentiation needs a differentiable backward implementation.

Store or recompute query, key, value, numerator and denominator arrays. This uses sequence-linear storage plus the matrix accumulator, not constant total training memory. Naive automatic differentiation through every saved matrix prefix uses additional $O(NCM)$ storage and loses the intended advantage. Chunking with checkpoint recomputation may trade memory for work; detaching between chunks instead changes which earlier tokens receive gradients.

Boundary trace: with scalar features all equal to one and values 2 and 6, the two causal outputs are $2/(1+\epsilon)$ and $8/(2+\epsilon)$. Reading before the second insertion incorrectly omits its value. A loss at the second query also differentiates through the first key and value. Appending a padded raw key of zero must not change either valid output.

With one key feature 2, query feature 1, value 3, and unit upstream derivative, the augmented accumulator is $[6,2]$. The quotient supplies $h=[1/(2+\epsilon),-6/(2+\epsilon)^2]$. Dropping its last component would lose the normalizer's derivative. The release separates the causal numerator kernel and denominator computation; this augmented-value scan differentiates both. [C1 at 2ad36b9, `CausalLinearAttention.forward` and `CausalDotProduct.backward`](https://github.com/idiap/fast-transformers/tree/2ad36b97e64cb93862937bd21fcc9568d989561f/fast_transformers)

### 3. Build a complete byte-level image model

Flatten an image in row-major order, with red, green and blue bytes adjacent for each CIFAR pixel. MNIST has $N=784$ bytes; CIFAR has $N=3072$. Use bytes $x_0,\ldots,x_{N-2}$ as inputs and $x_1,\ldots,x_{N-1}$ as targets. Each byte is an integer from 0 to 255. The release embeds it into $F/2$ channels and **concatenates** a fixed $F/2$-channel sinusoidal position encoding; it does not add two full-width embeddings. For position $i$, alternating sine/cosine channels use angle $i/10000^{2r/(F/2)}$. No embedding-width multiplier is inserted. [C2, image datasets and main/prediction]

The output head maps $F$ to 30 numbers: ten mixture logits, ten means and ten log scales. For component $a$, let $\pi_a$ be the softmax of its mixture logits, $\mu_a$ its mean and $s_a=\exp(\max(\ell_a,-7))$ its scale. Normalize target byte $b$ to $u=2b/255-1$ and let $\delta=1/255$. With sigmoid $\sigma(r)=1/(1+\exp(-r))$, the component probability is

$$
p_a(b)=
\begin{cases}
\sigma((u+\delta-\mu_a)/s_a), & b=0,\\
1-\sigma((u-\delta-\mu_a)/s_a), & b=255,\\
\sigma((u+\delta-\mu_a)/s_a)-\sigma((u-\delta-\mu_a)/s_a), & \text{otherwise}.
\end{cases}
$$

The new tutorial selects the exact bin-mass formula above, evaluated stably. For interior bins set $r_-=(u-\delta-\mu_a)/s_a$, $r_+=(u+\delta-\mu_a)/s_a$ and $\Delta=2\delta/s_a$. Then

$$
\log p_a(b)=-\operatorname{softplus}(-r_+)-\operatorname{softplus}(r_-)+\log(1-\exp(-\Delta)).
$$

Compute the last term as $\log(-\operatorname{expm1}(-\Delta))$ when $\Delta\leq\log2$, and as $\operatorname{log1p}(-\exp(-\Delta))$ otherwise. Softplus is the stable evaluation of $\log(1+\exp(r))$. Compute $\Delta$ directly rather than subtracting two rounded endpoints. Use stable log-sigmoid tails at bytes zero and 255. Mix with $\log p(b)=\operatorname{logsumexp}_a(\log\pi_a+\log p_a(b))$. Check finite logits, means, log scales, positive finite scales and $\Delta$, and finite bin log probabilities before reduction. The scalar loss averages over predicted bytes and examples; divide by $\log2$ for bits per predicted byte.

~~~text
conditional_byte_loss(batch):
    total = 0; count = 0
    for image in batch:
        bytes = flatten_row_major_with_channels_innermost(image)
        out = causal_model(bytes[:-1])          # one 30-coordinate mixture per input
        for i in range(len(bytes)-1):
            b = bytes[i+1]; u = 2*b/255-1; half = 1/255
            weights,mu,logs = split_three_equal_groups(out[i])
            logpi = log_softmax(weights)
            for a in range(10):
                scale = exp(max(logs[a],-7)); require finite(scale) and scale>0
                lo = (u-half-mu[a])/scale; hi = (u+half-mu[a])/scale
                delta = 2*half/scale; require delta>0 and finite(delta)
                if b==0: lp = -softplus(-hi)
                else if b==255: lp = -softplus(lo)
                else:
                    gap = log(-expm1(-delta)) if delta<=log(2) else log1p(-exp(-delta))
                    lp = -softplus(-hi)-softplus(lo)+gap
                joint[a] = logpi[a]+lp
            total -= logsumexp(joint); count += 1
    require global_sum(count)>0; return global_sum(total)/global_sum(count)
~~~

For bytes $[10,0,255]$, the model uses 10 and 0 as successive inputs and counts exactly two targets. One mixture uses the lower infinite tail and the other uses the upper infinite tail. The first byte remains conditioning information in the released experiment.

For a very small interior cumulative difference, the release instead uses the log logistic density at the bin center plus $\log(2/255)$, switching at $10^{-5}$. That is an approximation mode for source comparison, not the selected tutorial likelihood. Rounded logistic sampling matches the exact bin masses in real arithmetic, not that substituted density approximation. Branch before unsafe arithmetic rather than multiplying invalid terms by zero.

The release conditions on the first byte. Its reported evaluation loss covers $N-1$ predictions, and its generation script seeds the first byte from a test image. To obtain a fully specified **new unconditional model**, estimate a first-byte categorical prior using training counts only:

$$
p_0(b)=\frac{c_b+1}{n_{\mathrm{train}}+256},\qquad
\log p(x)=\log p_0(x_0)+\sum_{i=0}^{N-2}\log p_\theta(x_{i+1}\mid x_{\leq i}).
$$

This smoothing and prior are a proposal. Report joint bits per byte by dividing the whole-image negative log probability by $N\log2$, and keep it separate from the released conditional metric.

~~~text
sample first byte from p0, or accept a completion prefix of length 1 through N
if N bytes are already supplied, return the unchanged image
reset all layer caches; set evaluation mode; disable gradients
for each supplied prefix byte except its last:
    consume that byte exactly once at its absolute position
while fewer than N bytes are present:
    consume the last unprocessed byte through every recurrent layer
    compute mixture logits, means and exp(clamped log scales)
    choose a mixture component from its categorical probabilities
    draw U strictly between zero and one
    continuous_value = mean + scale * log(U / (1-U))
    next_byte = clip(round(255 * (continuous_value + 1) / 2), 0, 255)
    append next_byte
return bytes reshaped to the original image axes
~~~

Check component parameters and the sampled value before rounding or casting; a nonfinite value aborts the sample. The final output byte need not be fed back once the required image is complete. For multiple completions, fork independent copies of all layer caches and random streams.

The source's sampling helper uses exponential linear unit plus 1.0001 on the scale output, whereas its loss uses an exponentiated clamped log scale. The procedure above deliberately makes sampling consistent with the likelihood. Its nonrecurrent prediction path also reuses a stale final distribution; an uncached reference must recompute the full current prefix before each next-byte draw. These are inspected release behaviors, not evidence about unpublished jobs that produced the paper's figures.

### 4. Train, select and resume

The paper uses Rectified Adam (RAdam). The inspected experiment implementation clips each parameter tensor separately to norm one, uses default weight decay 0.01, and keeps moment state in float32. For an explicit portable recipe use **one global gradient norm** with threshold one, rather than claiming exact release equivalence. Compute that norm safely and check it before dividing.

For gradient $g_t$, moments are $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ and $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$, initialized to zero, with $\beta_1=0.9$, $\beta_2=0.999$. Define $\rho_\infty=2/(1-\beta_2)-1$ and $\rho_t=\rho_\infty-2t\beta_2^t/(1-\beta_2^t)$. When $\rho_t\geq5$, the update direction is

$$
\Delta_t=
\frac{\sqrt{(1-\beta_2^t)(\rho_t-4)(\rho_t-2)\rho_\infty/
((\rho_\infty-4)(\rho_\infty-2)\rho_t)}}{1-\beta_1^t}
\frac{m_t}{\sqrt{v_t}+10^{-8}}.
$$

Otherwise use $\Delta_t=m_t/(1-\beta_1^t)$. The candidate parameter is $(1-\eta_t\lambda)\theta-\eta_t\Delta_t$, with declared decoupled weight decay $\lambda=0.01$. The release applies this decay to all parameter groups; do not silently substitute a different optimizer's coupled penalty.

For the MNIST reconstruction use the paper's 250 epochs, batch size 10 and constant rate $10^{-4}$ without invented warmup. For a portable CIFAR run choose and record a finite update budget before training; the historical seven-day stopping rule does not determine a portable number of updates. The release README instead lists different batch sizes, rates and iteration counts, so its command lines are not exact paper configurations.

~~~text
initialize and validate parameters, zero moments, counters and RNG state
save a valid phase-boundary snapshot
for each scheduled update:
    set training mode explicitly; fetch the next declared batch
    reset sequence caches; zero parameter gradients
    loss = conditional_byte_loss(batch) for the image route; require finite(loss)
    backpropagate through all valid positions
    compute and validate global norm and clipped gradients
    compute and validate candidate moments, then their update direction
    compute candidate parameters and next counters
    require finite candidates and valid nonnegative second moments
    commit all optimizer/model/counter changes together
    save only a validated phase-boundary state
    at evaluation boundary: disable dropout; score held-out validation bytes
    select the lowest finite validation loss; ties select the earlier update
return the selected parameters, p0, configuration and evaluation contract
~~~

Create a fixed validation subset from training data before fitting; keep the official test set out of selection. Compare all candidates with the same split and likelihood convention. If no valid evaluation exists, return a failed run and its last valid recovery state, not a selected model. On the first numerical failure restore the preceding complete snapshot, including random generators, data iterator, optimizer and counters, and terminate the run with a diagnostic. Do not retry the same failing step indefinitely. Validate initial moments and parameters before writing the first snapshot.

The released image loop enters training mode once, while its evaluation callback switches to evaluation mode without restoring it. The explicit per-update mode assignment above prevents subsequent training from silently losing dropout. Checkpoints for exact continuation also need configuration, data order, random state and selection state, which the released minimal checkpoint does not fully capture. New training phases reset optimizer state unless an exact same-shape continuation is explicitly selected.

Generation caches are separate transient state. Their validity requires identical model parameters, feature map, head layout, preprocessing and position convention. Clear and replay the prefix after any such change. Cache keys/values from old weights cannot be repaired by merely changing the position counter. Inference may update caches in place only with gradient tracking disabled; training must retain the declared gradient paths.

### 5. Recover the copy task and the speech output contract

For the copy task, use maximum length 128 and sample source length $n$ uniformly from integers 32 through 62, matching the release's exclusive upper bound. Independently sample each source symbol uniformly from 1 through 10, append separator 0, then repeat the source and pad to length 128. Shift targets by one. With zero-based indexing, supervise positions $n-1$ through $2n-1$: the separator prediction and copied symbols. Use known positions to distinguish valid separator zero from trailing padding zero. Divide the sum of cross entropies by the number of supervised tokens across the batch; this weights longer sources more than a mean of per-example normalized losses.

Use an 11-class linear output, four layers, eight heads, width 256 and the same half-width token/position concatenation and causal stack. The paper uses batch size 64, rate $10^{-3}$ followed by $10^{-4}$ after 3,000 updates. A declared 10,000-update tutorial reproduces the plotted duration, not recovered random seeds. As a portable selection procedure, generate and save 1,280 independent validation examples before training, evaluate every 100 updates, and select the lowest token-weighted cross entropy, breaking ties by earlier update. Return selected parameters, task distribution, vocabulary, positions and configuration.

The released token accuracy is **teacher-forced**: each prediction uses the true preceding source/copy symbols. Aggregate correct predictions over supervised tokens. Separately, a free-running test consumes the source plus its known separator, then repeatedly feeds back the argmax predicted symbol until $n$ copy symbols have been produced, using the recurrent cache and fixed-length termination even if it emits zero. Report copy-only token accuracy and whole-copy exact accuracy separately from teacher-forced accuracy, whose denominator also includes the separator. [P1, §4.1; C2, causal-copy]

The original speech experiment uses 40-dimensional filterbank inputs, nine layers, six heads and a phoneme classifier trained by CTC. Its phrase “same embedding dimensions” as the image experiments does not uniquely specify a six-head width. No speech implementation was found in the inspected experiment tree. The following is an explicit transfer, not an exact recovery: accept finite precomputed 40-channel frame features and valid sequence lengths. Fit each channel's population mean and variance over **valid training frames only**, excluding padding. Require at least one valid training frame. Use scale one for exactly zero variance; otherwise use $\max(\sqrt{\mathrm{variance}},10^{-6})$, a declared floor in input-feature units. Validate finite fitted means and positive finite scales, then freeze them. Standardize valid frames with these statistics, check the transformed values, and fill padded frames with zero before projection. A constant training channel therefore maps to zero without division by zero.

Project to $F=192$, add fixed full-width sinusoidal positions, and use six heads with $D=M=32$, nine noncausal layers and feed-forward width 768. Use the fresh initialization and dropout rules above; exclude padding after the key feature map. Keep the training-fitted transformation unchanged for validation and inference.

Define and save an ordered training phoneme vocabulary plus a blank index; targets cannot contain blanks or unknown labels. A linear classifier produces a per-frame softmax. CTC sums paths after collapsing consecutive duplicates and removing blanks. Interleave target labels with blanks. At frame $t$, state $s$ multiplies its current label probability by predecessor mass from $s$ and $s-1$, plus $s-2$ only for a nonblank label different from the label two states earlier. Out-of-range states have zero mass. Initialize the first frame at the initial blank and first label; sum the final label and blank at termination. Empty targets use the all-blank path. Compute in log space and differentiate the negative log sum. Reject empty input frames and impossible alignments, including extra frames required for adjacent repeated labels. [P6, §4.1]

For this transfer choose the mean **raw utterance** loss, $\mathcal L_B=B^{-1}\sum_b[-\log P(y_b\mid x_b)]$, with no target-length division. Each probability uses only its valid frames. Empty targets retain their finite all-blank loss. Aggregate validation loss as the sum of utterance losses divided by total utterance count, not a mean of differently sized batch means. Save this reduction convention; a library's target-length-normalized default would change relative example weights. [P6, §4.2; portable averaging choice]

A concrete new training schedule uses the RAdam update above at $10^{-4}$, batch size eight utterances and at most 100 epochs. Evaluate after every epoch. Maintain separate rate-patience and stopping counters, both initially zero, and best phoneme error initially positive infinity. A **strictly lower finite** validation error records the new best and resets both counters; equality increments both. After a stale epoch, stop if the stopping counter reaches ten. Otherwise, if the rate counter reaches five, halve the rate with floor $10^{-6}$ and reset only the rate counter. Stopping takes precedence when both conditions coincide. Save both counters, current rate, best error, epoch/update count and selected-checkpoint tie state for resumption. These are conditional starts, not published settings.

Independently select lowest validation error, then lowest validation raw CTC loss, then earlier epoch; a CTC tie-break improvement does not reset error-based patience. At inference discard padded frames, take each valid frame's best label, collapse consecutive repeats **before** removing blanks, and return phonemes using the saved vocabulary. Greedy decoding is the selected procedure and need not find the most probable collapsed sequence. [P6, §3.2]

Score corpus edit counts divided by total reference phoneme count. Require a positive denominator for validation selection; a corpus with no reference phonemes has an undefined error metric and yields no selected model. Apply the earlier finite-failure, complete rollback and no-valid-result rules to this transfer. Return selected parameters, frozen means/scales, vocabulary order and blank index, architecture, greedy decoder and loss/metric conventions together. Batch memory depends on the longest utterance. The historical decoding details remain unresolved; streaming speech cannot use this noncausal model unchanged.

### 6. Account for all costs

Per head, full-sequence kernel attention costs $O(NCM)$ work and linear query/key/value/output storage plus $O(CM)$ working state. For $L$ layers and a batch, recurrent attention state is $O(BLH(CM+C))$, plus positions and the output history requested by the application. Projection and feed-forward work still cost roughly $O(BNL(FH(D+M)+FF_{\mathrm{hidden}}))$. Optimizer moments, gradients and parameters remain proportional to parameter count; normalization and feed-forward training activations still grow with sequence length. Validation adds full forward passes. Speech CTC adds dynamic-program work proportional to valid frame count times extended-target length, with corresponding saved state or recomputation during differentiation.

Cached softmax has per-new-token attention work and key/value storage growing with prefix length, and quadratic total attention work over a generated sequence. Uncached repeated full-prefix computation can be cubic in total sequence length. Linear attention's per-token matrix update is constant in length but may be expensive at short lengths or large feature width. Custom scan kernels, memory layout, batch size and device utilization determine whether the asymptotic saving produces latency gains. Do not equate a serial reference loop with the paper's parallel training kernel.

## Use and adapt the method

The transferable invariant is an aligned sequence or set of features whose permitted interactions admit shared sums. Images supply ordered bytes and next-byte targets; offline speech supplies frame features and sequence labels. These are the two complete input/output constructions above. A narrower sensor mapping illustrates another distinction: with **finite fully observed inputs** and possibly missing next-time targets, fit channel scaling on training sequences, project each vector, use causal state and a linear next-vector head. Form squared errors only at valid target coordinates and divide their sum by the valid-coordinate count. Skip a target-empty batch before forward/backward without an optimizer update; reject a dataset with no supervised targets. Select by the same aggregate held-out error. Use separate session caches and reset at discontinuities. This mapping does not specify a full sensor training recipe or missing-input imputation. It illustrates architecture reuse: image embeddings and byte-distribution weights do not represent sensor channels.

A graph with arbitrary neighbor exclusions is an invalid direct mapping to one global sum. A full image model with access to all future pixels is likewise not an autoregressive density model. Cross-attention can reuse an encoder's fixed key/value sums across decoder queries only when every query has the same permitted source set.

### Expand feature capacity without changing residual width

To test interference, change each query/key projection from 32 to 64 features while retaining eight heads, value width 32, residual width 256 and feed-forward width 1024. Represent each projection as separate copied and new trainable weight/bias tensors, concatenate their outputs **within each head**, and retain that ordering throughout the cache. Copy the old rows and biases into the copied tensors; initialize new rows independently with the fresh-model rule and zero bias. Retain value/output projections and all other weights. Reset optimizer moments and clear caches. Separate tensors allow the optimizer to apply the declared learning rate and decoupled decay to each group; scaling only their gradients is not equivalent for an adaptive optimizer.

Zeroing added projection rows does **not** preserve the old attention function: their feature outputs become ones, adding a uniform similarity term. The proposed random rows also change the initial function. They receive gradients through both numerator and denominator immediately; independent rows avoid intentionally duplicated feature trajectories. State and attention work roughly double in the feature dimension while the feed-forward network stays fixed.

For a bounded continuation comparison, start both expanded and unchanged controls from the same selected checkpoint, reset moments in both, and allocate 10,000 added updates. Test peak rates $10^{-5}$ and $10^{-4}$ for new rows, with copied parameters at one tenth of that rate, 1,000 linear warmup updates and cosine decay to zero over the remaining 9,000. Run unchanged controls both with the original continuation rate and with the same tuning allowance. Preserve dropout and decay initially. These are proposed search starts, not transfer laws. Prioritize denominator distributions, first-update norms and validation errors by dependency distance; reject a capacity claim if gains disappear under equally tuned unchanged controls.

### Add controlled forgetting for changing associations

A simpler implementable alternative to selective memory editing is a fixed retention factor $\lambda_f=1-1/W$ for a chosen effective horizon $W>1$:

$$
S_i=\lambda_f S_{i-1}+k_iv_i^\top,\qquad
z_i=\lambda_f z_{i-1}+k_i,\qquad y_i=S_i^\top q_i/(z_i^\top q_i+\epsilon).
$$

Decay both accumulators. Decaying only the numerator changes output magnitude without the intended normalization. Reuse all model weights, clear caches and reset moments; there are no new trainable parameters. The first output is unchanged but later outputs generally differ, and copied projections immediately receive gradients under altered historical weighting.

For training, a direct differentiable recurrence is a complete reference implementation but stores matrix states with $O(NCM)$ memory. To retain the original scan efficiency, reconstruct prefixes with the decay above and replace the backward suffix update by $R_i=q_ih_i^\top+\lambda_f R_{i+1}$. Then use the same query/key/value gradient formulas. The fixed retention factor has no gradient; a learned factor would additionally require differentiating its contributions through both states.

Compare proposed horizons 128 and 512 with the original no-forgetting control under the same continuation schedule and rate candidates as above, using one rate for all retained parameters. Shorter horizons favor changing associations but can erase long dependencies. Report error by time since the relevant input, not only average loss. A learned selective replacement rule is a different candidate: P5 retrieves the old value, writes a gated error outer product and uses normalized features, rather than simply adding this decay to the original denominator.

### Keep accumulated magnitudes bounded

For long inference sequences without forgetting, store running means and a valid-key count instead of sums. Initialize both means and count to zero and forbid a read until at least one valid key has been inserted. On a valid insertion increment $n$ and set $\bar S\leftarrow\bar S+ (kv^\top-\bar S)/n$ and $\bar z\leftarrow\bar z+(k-\bar z)/n$. Read

$$
y=\bar S^\top q/(\bar z^\top q+\epsilon/n).
$$

~~~text
read_mean_cache(q,k,v,valid_key,valid_query,cache):
    n,S,z = cache                             # empty state (0,zeros(C,M),zeros(C))
    if valid_key:
        n += 1
        S = S + (outer(k,v)-S)/n; z = z+(k-z)/n
    require finite(n,S,z)
    if valid_query:
        require n>0
        den = dot(z,q)+epsilon/n; require finite(den) and den>0
        y = transpose(S) @ q / den; require finite(y)
    return candidate_cache=(n,S,z), y if valid_query else no_output
~~~

With two valid insertions and a subsequent padding key, the denominator adjustment remains $\epsilon/2$. A valid read before the first insertion fails without committing the candidate. Queries and keys here already contain positive features.

No count change occurs for padding. This is algebraically the same output in real arithmetic, including the additive-denominator convention; leaving $\epsilon$ unchanged would alter the model. Copy weights unchanged, reset and replay prefixes, and save the count with the means. No learning-rate change is intrinsically needed. Check means, count, adjusted denominator and output before committing. Roundoff still differs; compare recurrence outputs and long-prefix norms before claiming numerical improvement. This does not fix finite representational capacity. Use the original sum-based training gradient, or explicitly differentiate the mean recurrence; do not apply its variables directly to the sum-based scan.

## Specific limits and candidate improvements

| Operational limitation | Concrete response and remaining condition |
| --- | --- |
| Similar keys accumulate incompatible values | Feature expansion or forgetting above; measure long-distance and overwrite behavior separately |
| Chosen kernel changes softmax behavior | Retrain or budget a conversion study; Performer supplies a different kernel approximation, not exact equivalence at finite feature count |
| Arbitrary masks do not share one sum | Retain exact pairwise or a separately derived mask-specific computation; do not advertise global sums as graph-local attention |
| Large accumulators and tiny denominators | Positive-feature computation, candidate checks and mean-cache rescaling; finite precision can still underflow or lose information |
| Sequence-linear activations remain | Custom numerator/denominator backward or checkpoint recomputation; detaching state changes learning |
| Throughput improvements do not imply latency gains | Benchmark the actual batch, cached baseline, full stack and output procedure |
| Image code's likelihood/sampler mismatch | Use the same exponentiated scale for both and distinguish conditional from joint evaluation |

The unmasked attention matrix factors through $C$ features and has rank at most $C$ before or after row normalization. Causal masking can increase matrix rank, so that bound must not be applied to the entire causal attention matrix. Fixed-dimensional state still limits separately recoverable associations; sequence length exceeding feature width is a useful stress condition, not a universal theorem of task failure. None of these proposals claims novelty or measured improvement.

## Remaining gaps and sources

Exact original initialization, complete historical environments and private job configurations are unavailable. The pinned library postdates the paper, and the experiment release has internal discrepancies described above. They do not prevent a complete declared implementation, but they preclude calling it a byte-for-byte reconstruction of the reported runs. The speech frontend and original decoder are bounded provenance gaps; the supplied transfer defines its own input and output contracts.

- **P1:** [Supplied paper, arXiv revision 3](https://arxiv.org/abs/2006.16236v3), all 17 pages, including Appendix A gradients, Appendix B learning curves and Appendix C cached baselines.
- **P2:** [Tsai et al., Transformer Dissection](https://aclanthology.org/D19-1443.pdf), §§2.1–2.2 kernel interpretation.
- **P3:** [Shen et al., Efficient Attention](https://ar5iv.labs.arxiv.org/html/1812.01243), associative computation and normalization qualification.
- **P4:** [Choromanski et al., Rethinking Attention with Performers](https://ar5iv.labs.arxiv.org/html/2009.14794), §2 positive random-feature approximation.
- **P5:** [Schlag et al., Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a/schlag21a.pdf), §§3–5 capacity, additive writing and delta updates.
- **P6:** [Graves et al., Connectionist Temporal Classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf), §§3.2 and 4.1–4.2, inherited path likelihood and greedy decoding; the complete speech training recipe here is a proposal.
- **C1:** [Official library at 2ad36b97e64cb93862937bd21fcc9568d989561f](https://github.com/idiap/fast-transformers/tree/2ad36b97e64cb93862937bd21fcc9568d989561f), selected batch/recurrent attention, feature map, encoder, builder and causal-product wrapper.
- **C2:** [Official experiments at 0a540938ec95e1ec5b159ceabe0463d748ba626c](https://github.com/idiap/linear-transformer-experiments/tree/0a540938ec95e1ec5b159ceabe0463d748ba626c), image data, training, prediction, optimizer and copy task.

External research changed the interpretation of speed, kernel equivalence and memory capacity; it did not just add citations.

## Review status

Document acceptance does not establish executed implementation, reproduced metrics or useful adaptation outcomes.
