# Performer: Positive Random Features for Attention

## Conclusion and scope

Performer replaces the matrix of query–key interactions with positive random features and shared sums. Its softmax variant estimates the exponential similarity kernel; its generalized variants choose different kernels. The resulting normalized attention is generally **not an unbiased estimate of normalized softmax**, and a converted pretrained Transformer does not preserve its original function.

The useful engineering unit is the feature map together with its normalizer, random basis, masks and recurrent state. A correct matrix reassociation alone does not guarantee causal behavior, a correct padding mask or a reusable generation cache. The construction below makes those dependencies explicit.

The supplied 38-page manuscript is Choromanski et al., *Rethinking Attention with Performers*, ICLR 2021, arXiv:2009.14794v4 dated 19 November 2022. All pages, 21 figures, two tables and Algorithm 1 were inspected. The filename year is the revision year. Historical official code is pinned to February 2021 and distinguished from the manuscript and this report's portable choices. No model or paper implementation was executed. [P1; C1]

## Method coverage

| Component | Treatment |
|---|---|
| Softmax approximation | Positive Gaussian features, block orthogonality, normalization, independent random state and error qualifications |
| Generalized attention | Explicit deterministic and projected rectified linear unit (ReLU) variants; these change similarity rather than approximate softmax |
| Causal and noncausal use | Complete masks, inclusive prefix updates, stable scaling, gradients, empty-input behavior and output shapes |
| Model and learning | Declared complete token model, initialization, objectives, optimizer transactions, selection, resumption and generation |
| Variants and diagnostics | Sphere-regularized and paired features; feature count, temperature, pretrained conversion and local exact branch |
| Historical experiments | Protein, language and image conditions; do not promote a maximum-batch comparison into an equal-budget result |
| Exclusions | Structured fast projection alternatives are not required for the dense block-orthogonal method. A catalog of every generalized kernel and every benchmark's complete training system would obscure the decision. Exact historical manifests remain unrecovered; the taught model is independently specified. |

## Construction and development

For one attention head, queries and keys have width $d$, values width $d_v$, and the sequence has $L$ positions. Ordinary attention computes $a_{ij}=\exp(q_i^\top k_j/\sqrt d)$ and returns a value average over permitted keys $\mathcal A_i$. Define $x_i=q_i/d^{1/4}$ and $y_j=k_j/d^{1/4}$. Draw $m$ Gaussian-marginal vectors $\omega_r\in\mathbb R^d$ and use the same draw for queries and keys:

$$
\phi(x)_r=\frac{1}{\sqrt m}\exp\!\left(\omega_r^\top x-\frac{\|x\|^2}{2}\right),\qquad
\mathbb E[\phi(x)^\top\phi(y)]=\exp(x^\top y).
$$

The Gaussian moment identity produces the equality. Orthogonal directions within blocks make feature draws dependent while preserving each Gaussian marginal; linearity of expectation still applies. The basis is a nonlearned random variable, not an extra trainable projection. With $u_i=\phi(x_i)$ and $f_j=\phi(y_j)$,

$$
S_i=\sum_{j\in\mathcal A_i} f_jv_j^\top,\quad
z_i=\sum_{j\in\mathcal A_i} f_j,\quad
\widehat o_i=\frac{S_i^\top u_i}{z_i^\top u_i}.
$$

Here $S_i$ is $m\times d_v$, $z_i$ is $m$, and the output is $d_v$. Noncausal queries share one pair of sums. Causal queries use $\mathcal A_i=\{1,\ldots,i\}$; update with the current key before reading. This is exact evaluation of the **sampled finite kernel**, not exact evaluation of softmax. The numerator and denominator share randomness, so taking their ratio does not preserve unbiasedness. [P1, §2, Eq. 2–5, Appendix B]

Random feature approximation predates this work: Rahimi and Recht construct randomized finite features for shift-invariant kernels, and Yu et al. use orthogonal directions with appropriate random lengths to reduce approximation error. Kernel Linear Attention already explains reassociation and recurrent sums. Performer's distinctive combination is positive exponential features for softmax, orthogonal sampling, related guarantees and practical generalized attention. Signed trigonometric features can yield a negative or unstable estimated normalizer; positivity removes that sign failure, but not floating-point underflow or high variance. Chronology alone establishes neither exclusive priority nor the cause of each benchmark improvement. [P2, §3; P3, §3; R1, construction; P1, §§2–3]

Three distinctions matter when choosing a variant:

- **Gaussian versus sphere.** Replacing random lengths with $\sqrt d$ gives the paper's sphere-regularized kernel, denoted SMREG. At finite dimension it is a different kernel, not the same unbiased Gaussian estimator.
- **Positive versus paired.** Concatenating positive features for $\omega_r$ and $-\omega_r$ gives the hyperbolic variant. With $m$ sampled directions it has $2m$ coordinates and normalizer $1/\sqrt{2m}$. Keep that distinction in memory and speed comparisons.
- **Softmax versus generalized.** Appendix A says unqualified “Performer” normally means the ReLU generalized configuration. A gain reported for that model does not establish the accuracy of softmax approximation.

For independent Gaussian features the kernel-estimate variance is
$\exp(2x^\top y)\bigl(\exp(\|x+y\|^2)-1\bigr)/m$.
Small similarity alone therefore does not imply small variance when norms change. Orthogonality addresses variance under stated conditions; it does not remove the dependence on norms, feature count or the normalization ratio. The paper's uniform result in Theorem 4 concerns its trigonometric construction on bounded inputs, while its exponential tail result concerns SMREG. Do not transfer these statements wholesale to every positive-map model or to arbitrarily sharp attention at fixed $m$. [P1, Lemma 2, Theorems 2–4, Appendix F]

## What the diagrams establish

| Inspected material | Implementation or interpretation |
|---|---|
| Figure 1, p. 3 | Compute key-feature/value sums first, then query reads. The schematic omits normalization; the report retains it. |
| Figure 8 and Algorithm 1, p. 17 | Causal prefixes include the diagonal. The augmented value column of ones carries the denominator. Algorithm 1's stated result shape is a typo: it must be $L\times d_v$, not $L\times L$. |
| Figures 2 and 4, pp. 4 and 7 | Approximation comparisons vary angle or feature count under specified synthetic input norms. Figure 4 averages 15 repetitions at $L=4096,d=16$; error bars are not downstream accuracy uncertainty. |
| Figures 3, 20–21, pp. 6 and 26–27 | Logarithmic length/time axes, hardware, batch and forward/backward differences govern the speed claim. “OPT” returns values without attention and is only a cost reference. |
| Figures 5–7, pp. 7–8 | Pretrained replacement, kernel choice and task training are different interventions. Recovery after replacement requires fine-tuning. |
| Table 1 and Figure 9, p. 19; Table 2, p. 20 | Dataset lengths and splits, empirical amino-acid frequencies and model results are separate evidence. The frequency baseline does not model contextual interactions. |
| Figures 10–13, pp. 21–22 | Displayed attention weights are diagnostics. The first 25 positions in Figure 12 are not renormalized; amino-acid and substitution-matrix scales differ. These plots do not supply physical interaction labels. |
| Figures 14–18, pp. 23–24 | Depth, redraw, numerical failures and batch size affect curves. A failed shifted-ELU run with a ReLU feed-forward network does not prove that kernel intrinsically untrainable. |
| Figure 19, p. 25 | The imported Long Range Arena average is 51.41 for Performer, 54.39 for Transformer and 55.01 for BigBird. Its efficiency frontier uses particular hardware and a throughput subset, not universal quality dominance. |

## Evidence and possible causes

The 36-layer protein models use width 512, eight heads, feed-forward width 1024 and sequences clipped to 1024 tokens. Appendix A uses fixed learning rate $10^{-3}$, Adam coefficients $(0.9,0.98)$, numerical offset $10^{-9}$, gradient clipping 0.5, weight decay 0.1 and dropout 0.1, with each model's batch maximized until memory exhaustion. Equal accelerator allocation does not establish equal tokens, optimizer updates or tuned training budgets. [P1, Appendices A and C]

Table 2 is particularly informative. For unidirectional protein modeling, generalized Performer improves ordinary-split accuracy from 30.80 to 31.58 and perplexity from 9.37 to 9.17; on held-out families, accuracy falls from 19.70 to 18.44 and perplexity rises from 13.20 to 13.63. For bidirectional modeling, ordinary accuracy improves from 33.32 to 36.09, but held-out-family accuracy falls from 25.07 to 24.10. Softmax Performer is a separate row. This supports a conditional computational/quality tradeoff, not general superiority on unfamiliar biology. A family split also does not specify a sequence-distance guarantee. [P1, Table 2]

Concatenating proteins into length-8192 sequences uses separator tokens and a token-prediction objective. It does not create protein-interaction supervision. Comparisons also change depth, width, feed-forward capacity and accelerator allocation. Better masked-token accuracy cannot uniquely be attributed to discovering interactions between proteins. [P1, §4, Appendices A.2 and C]

Figure 5's pretrained language-model substitution initially drops accuracy to about 0.07, then recovers with training; that panel uses the trigonometric approximation. It is evidence against immediate function preservation, not a measured conversion recipe for every positive variant. Other language and image panels change kernels, feature draws or depth. The defensible causal conclusion is that positive features, orthogonality and redraw can improve approximation or optimization in their controlled comparisons; downstream gains can additionally involve a different similarity function, capacity, regularization and recipe compatibility. [P1, §§3–4, Appendices D and E]

Later work sharpens the diagnosis. Chefs' Random Tables identifies the unbounded tails of the original positive features and develops positive bounded estimators, including FAVOR++. This is a nearby solution to variance and tail behavior, not proof of the unique cause of the original task scores. SLiM shows that complete-gradient training can trade parallelism for memory; small recurrent inference state alone does not establish that training implementation. FlashAttention changes memory traffic while retaining exact attention, so a practical efficiency comparison should include an appropriate exact baseline. [P4, §§2–4; P5, §§3–4; P6, abstract]

## Implement the method

### 1. Define the model, alignment and initialization

Use token identifiers, a tokenizer fixed from training data, a validity mask and independent sequence boundaries. For causal prediction, inputs are a beginning token followed by observed tokens; targets are the observed tokens followed by an end token. Thus the output after input position $i$ predicts the next symbol, while attention includes input $i$. Never pack unrelated examples into a single shared prefix without a reset.

The following complete **tutorial configuration** uses six pre-normalization layers, residual width $D=512$, $H=8$ heads, $d=d_v=64$, feed-forward width 2048 and $m=256$ Gaussian features per head. These are declared starts, not a reconstruction of the 36-layer protein experiment. Change scale only after recording a compute budget and baseline. Each layer independently owns query, key, value and output projections and a random basis per head; the historical core broadcasts one basis across heads, so this independent-head choice is explicit.

Embed tokens in $D$ channels, add a fixed sinusoidal position vector, then apply embedding dropout. Position channel pair $2r,2r+1$ contains sine and cosine of $i/10000^{2r/D}$. Maintain absolute position during recurrent decoding. The layer computes

$$
a=h+\operatorname{Dropout}\!\left(W_O\,\operatorname{Concat}_{r=1}^{H}
   \operatorname{Attention}_{r}(\operatorname{LN}_1(h))+b_O\right),
\qquad
h'=a+\operatorname{Dropout}\!\left(W_2\operatorname{Dropout}
(\operatorname{ReLU}(W_1\operatorname{LN}_2(a)+b_1))+b_2\right).
$$

The index $r$ identifies the head and $h'$ is the next-layer vector. Each query/key/value projection consumes the same normalized input and has its own weight and bias. Final Layer Normalization and an untied $D$-to-vocabulary affine layer produce logits. Layer Normalization (LN) uses per-token mean and population variance, variance offset $10^{-5}$, and learned scale/bias. Dropout probability is 0.1 in embedding, residual and feed-forward paths; disable it during evaluation. No independent pairwise attention dropout is silently substituted.

Initialize affine weights independently with Xavier uniform bounds $\sqrt{6/(\mathrm{fan}_{in}+\mathrm{fan}_{out})}$, biases to zero, token embeddings with normal standard deviation $D^{-1/2}$, and normalization scales/biases to one/zero. These are portable choices. Independent nonzero query/key/value weights allow the first loss to update distinct paths; setting all projections to zero would not.

Inputs, projections and masks have shapes $B\times L\times D$, $B\times H\times L\times d$ and $B\times L$. Each example, head and layer has separate temporary state. Replace nonfinite padded inputs with finite zeros **before** projection; omit padded keys from both sums **after** feature construction. Zeroing a raw key alone fails because $\phi(0)$ is positive. Clear padded query outputs after the output projection and residual layer as well, and exclude them from loss. Require each valid query to have at least one valid key.

### 2. Construct the random basis

For each head and layer use a pseudorandom generator independent of input data. Generate orthogonal blocks of at most $d$ rows. QR factorization decomposes the sampled matrix into an orthogonal matrix $Q$ and an upper-triangular matrix $R$:

~~~text
rows = empty list
while fewer than m rows:
    G = independent standard-normal matrix of shape (d, d)
    Q, R = QR(G)
    signs = sign(diagonal(R)); replace exact zero signs by +1
    Q = Q @ diagonal(signs)
    directions = transpose(Q)
    radii = row_norms(independent standard-normal matrix (d, d))
    block = diagonal(radii) @ directions
    append the required first rows of block
Omega = stack(rows)
require finite(Omega)
store Omega as nonlearned state, with generator state and basis identifier
~~~

The QR sign correction specifies the uniform-direction convention instead of depending on a library's choices. Gaussian directions with independent chi-distributed lengths have the required Gaussian marginal. When $m>d$, concatenate independent blocks; all $m$ vectors cannot be mutually orthogonal in $d$ dimensions. The paper's blanket statement about $m\leq d$ is not a sufficient implementation instruction: Appendix A's default and other examples require blocking. [P1, §2.4, Appendix B.2; C1, random-matrix construction]

For SMREG, replace each radius by $\sqrt d$ and mark the kernel changed. For paired features, use both signs of each row and double feature width. For an independent-Gaussian ablation, sample every row directly without orthogonalization. Keep the same basis for query and key maps, the entire sequence, and any recomputation of that forward pass.

### 3. Compute stable attention and preserve masks

Direct exponentiation can overflow. The following original construction preserves the sampled positive kernel's normalized result in exact arithmetic, with **no additive feature floor or denominator offset**. Compute feature logarithms
$\ell_q=\Omega x-\|x\|^2/2$ and $\ell_k=\Omega y-\|y\|^2/2$.
The common $1/\sqrt m$ cancels from the ratio and is omitted here. Subtracting any scalar from all query features cancels within that query. Key scaling must instead be common across all keys contributing to a sum.

For one causal sequence/head, retain a scalar $c$, matrix $S$ and vector $z$. They represent sums whose key features have been scaled by $\exp(-c)$. An explicit empty flag avoids arithmetic involving two negative infinities.

~~~text
state = {empty: true, S: zeros(m, d_v), z: zeros(m), c: undefined}
for each aligned input position:
    candidate = staged_copy(state)  # Preserve the training graph; never alias state.
    if key is valid:
        require finite(raw_key, value)
        log_key = Omega @ (raw_key / fourth_root(d))
                  - squared_norm(raw_key / fourth_root(d)) / 2
        require finite(log_key)
        if state.empty:
            new_c = max(log_key); old_scale = 0
        else:
            new_c = max(state.c, max(log_key))
            old_scale = exp(state.c - new_c)
        f = exp(log_key - new_c)
        candidate.S = old_scale * state.S + outer(f, value)
        candidate.z = old_scale * state.z + f
        candidate.c = new_c; candidate.empty = false
    require finite(all defined candidate fields)
    if query is valid:
        require not candidate.empty and finite(raw_query)
        log_query = Omega @ (raw_query / fourth_root(d))
                    - squared_norm(raw_query / fourth_root(d)) / 2
        require finite(log_query)
        u = exp(log_query - max(log_query))
        numerator = transpose(candidate.S) @ u
        denominator = dot(candidate.z, u)
        require finite(numerator, denominator) and denominator > 0
        output = numerator / denominator
        require finite(output)
    else:
        output = zeros(d_v)
    commit candidate and emit output
~~~

Accumulate at least in float32, including feature logarithms and denominators. Underflow can still erase relevant contributions; a finite result alone does not prove numerical accuracy. A failed check rejects the whole forward call and restores its input state. A caller may make one declared retry in float64 with the same inputs and basis; if it still fails, return a numerical failure, never a silently clamped prediction. A rescaled cache cannot recover already underflowed history; such a retry must replay the retained prefix or fail explicitly if replay inputs are unavailable.

For noncausal attention, find one maximum over **valid key** feature logarithms for each example/head, form all scaled valid features, and accumulate $S,z$ once. Read every query with its own query maximum. This also handles cross-attention with unequal query/key lengths. Empty input produces no predictions; a valid query with no valid source key is rejected. Arbitrary query-dependent adjacency or additive pairwise biases do not share these sums; either derive a compatible factorization or use a different attention mechanism.

The historical JAX map subtracts a global key projection maximum and adds a positive floor; the core also conditionally adjusts a small denominator. With these additions, rescaling no longer cancels exactly. In a causal call, a maximum determined by future tokens can then alter earlier results. The code also derives redraw randomness from the sum of queries, including future positions and other batch members. This report does not copy either behavior. Its explicit prefix scaling and independent basis make causal dependence auditable. [C1, positive feature creator and dot_product_attention]

The released wrapper's key mask multiplies values but leaves key mass in the denominator. Consider equal features for two keys, with value 6 for the real key and zero for the padded key. Value-only masking returns 3; removing the padded key from numerator **and** denominator returns 6. Another boundary check uses $m=1$: the query factor cancels completely, so all noncausal queries return the same key-weighted value average. These are analytical traces, not executed tests.

### 4. Backpropagate through the whole normalized computation

Keep $S,z$ connected to all contributing keys and values during training. Only the random basis is fixed; query/key/value projections and the rest of the network receive gradients. Detaching prefix state between chunks changes the objective's credit assignment. Scale offsets may be treated as constants during differentiation because their common factors cancel from each exact ratio; the scale multiplications of $S,z$ must still be applied.

For the unscaled mathematical representation, let $n_i=S_i^\top u_i$, $D_i=z_i^\top u_i$ and output gradient $g_i$. Then
$\partial\mathcal L/\partial n_i=g_i/D_i$ and
$\partial\mathcal L/\partial D_i=-g_i^\top n_i/D_i^2$.
Append one to each value, $w_j=[v_j;1]$, and concatenate those two derivatives into $h_i$. The feature derivatives are

$$
\frac{\partial\mathcal L}{\partial u_i}
=\left(\sum_{j\leq i}f_jw_j^\top\right)h_i,\qquad
\frac{\partial\mathcal L}{\partial f_j}
=\left(\sum_{i\geq j}u_ih_i^\top\right)w_j,\qquad
\frac{\partial\mathcal L}{\partial w_j}
=\left(\sum_{i\geq j}u_ih_i^\top\right)^\top f_j .
$$

The final coordinate of $w_j$ is constant, so discard its gradient. Invalid keys contribute zero. Here $g_i$ is the **total upstream gradient from the rest of the network**; a target loss mask does not determine whether it is zero. Truly invalid query outputs, or outputs disconnected from every scored prediction, have zero upstream gradient. A valid position without its own target loss can still carry contextual gradients. For example, with two layers and loss only at position 2, layer 2 can read position 1's layer-1 representation as a key/value; layer 1's position-1 query can therefore receive a gradient. Apply target masks only to the loss and preserve this path during checkpoint replay. The raw feature derivative is
$\partial\phi(x)_r/\partial x=\phi(x)_r(\omega_r-x)$,
followed by the $d^{-1/4}$ input scale. This identifies the normalizer path that an unnormalized numerator-only implementation misses. Use automatic differentiation through the stable construction for the tutorial; the unscaled equations explain its mathematical target rather than prescribe unsafe exponentiation.

Ordinary automatic differentiation may save every matrix prefix, requiring $O(Lmd_v)$ state per head. The inference cache size does not describe that training storage. A portable memory option is to checkpoint at block boundaries: save each boundary state and random/dropout state, recompute a block forward during backward, and pass its boundary-state gradient to the preceding block. Do not detach that gradient or redraw its features. This trades recomputation for storage without asserting bitwise equality. The same parameters must remain fixed until every block's gradient has been accumulated. Unlike reverse subtraction of cumulative sums, forward replay avoids reconstructing old states by subtracting nearly equal large numbers.

### 5. Generalized attention is an explicit alternative

For the deterministic ReLU variant use $\phi(q)=\operatorname{ReLU}(q)+\epsilon_f$ and the same map for keys, with $\epsilon_f=10^{-3}$ and feature width $d$. No softmax temperature scale is implicit. For a declared projected variant use $\phi(q)=\operatorname{ReLU}(\Omega q)+\epsilon_f$ with $m$ rows. Both use the same normalized sums and masks, but neither is the positive exponential softmax estimator. Their derivative is one on positive preactivations and zero on negative ones; define the derivative at zero as zero. The floor prevents an entirely zero feature vector, but does not give negative preactivations a gradient.

The historical JAX constructor defaults to deterministic features, so a nominal number-of-features argument alone does not establish the effective width. TensorFlow scales the projected ReLU inputs differently; with a nonzero floor this can change the kernel. Select one formula explicitly rather than mixing library defaults. Appendix A's settings identify the paper's generalized family, but the complete experiment configuration cannot be inferred solely from that constructor. [P1, Appendix A.4; C1]

For ReLU features, exponential-specific maximum subtraction is inapplicable. Start with $A=1$, $S=0$ and $z=0$, with the invariant
$S=\sum_j f_jv_j^\top/A$ and $z=\sum_j f_j/A$.
Insert a new feature as $f/A$ into both sums. A requested rescale by a finite factor $r>1$ forms candidates $(S/r,z/r,Ar)$; verify finite positive $Ar$, finite scaled state and representable subsequent feature insertions before committing all three together. Keep $A$ as persistent state. If rescaling or insertion cannot be represented, reject the call and use the declared bounded prefix-replay policy rather than mixing old and new units. Two rescalings by 2 give cumulative scale 4: both old and new features must then be stored divided by 4, not 2. This changes storage units while preserving the kernel in exact arithmetic. Changing the feature map's input scale or floor instead changes the kernel and requires cache replay. Gradients continue through the scaled sums; the unit changes do not detach prior contributions.

~~~text
# Bidirectional positive features: one key shift shared by every valid key in the head.
a(x) = Omega @ (x/d^(1/4)) - norm(x/d^(1/4))^2/2
require at least one valid key for any valid query
c = max_(valid j,feature r) a(key[j])[r]
f[j] = exp(a(key[j])-c) for valid keys
S = sum_valid_j outer(f[j],value[j]); z = sum_valid_j f[j]
for valid query q:
    u = exp(a(q)-max(a(q))); den = dot(u,z)
    require finite_positive(den); emit (u @ S)/den
emit zero for invalid queries

# Generalized features; a different kernel. Choose identity or the declared fixed projection.
phi(x) = max(0,x if deterministic else Omega @ x) + feature_floor
A,S,z = 1,zeros(feature_width,value_width),zeros(feature_width)
read(q,S,z):
    u=phi(q); den=dot(u,z); require finite_positive(den)  # rejects an empty memory
    result=(u @ S)/den; require finite(result); return result
for position j in order:
    if key_valid[j]:
        if rescale_requested:
            r=requested_factor; require finite(r) and r>1
            candidate=(A*r,S/r,z/r); require representable_positive_scale_and_finite_sums(candidate)
            A,S,z=candidate
        f=phi(key[j])/A; require finite(f) and all(f>0)
        S,z=S+outer(f,value[j]),z+f; require finite(S,z)
    if causal: output[j]=read(query[j],S,z) if query_valid[j] else zeros(value_width)
if bidirectional:
    for j in query_positions: output[j]=read(query[j],S,z) if query_valid[j] else zeros(value_width)
# Stage state until the entire call passes its checks; persist A with S,z on commit.
~~~

### 6. Train, select, resume and return a usable model

For causal tokens, minimize mean next-token cross-entropy. With target $t_i$ and logits $b_i$, the loss is
$-\log(\operatorname{softmax}(b_i)_{t_i})$, evaluated with log-sum-exp.
Normalize the sum by the number of valid target tokens across the complete optimizer window and all workers, not by the number of sequences or the average of unequal microbatch means. Gradients must use that same global normalization.

For a noncausal masked-token model, choose each real token independently with probability 0.15, replace selected inputs by a dedicated mask token, and predict their original identities. This all-mask corruption is a declared tutorial policy; the paper's masking rate alone does not establish every historical corruption detail. Selected tokens remain visible as mask-token inputs and valid keys. The **loss mask** and **key validity mask** serve different purposes. Skip a window with no selected targets.

Use the Adam optimizer with decoupled weight decay (AdamW) as an explicit tutorial choice, rather than claiming the manuscript's “Adam + weight decay” uniquely specifies it. Start with the published coefficients above, decoupled decay on affine weights and embeddings only, and no decay on biases or normalization parameters. Compute first and second moments with bias correction at successful update count $t$; update decayed parameters by
$\theta'=(1-\eta_t\lambda)\theta-\eta_t\widehat m_t/(\sqrt{\widehat v_t}+10^{-9})$.
Clip the globally normalized gradient vector to norm 0.5 before moment updates. Start from the fixed $10^{-3}$ rate only when scratch training is stable; the adaptation section gives the required alternatives. Choose and record a finite successful-update budget $T$ and validation interval before training.

Feature redraw is model state. The tutorial draws independently once before each optimizer window, shares that basis across all its microbatches/workers, and freezes it throughout forward and backward. Compare this start against a fixed basis or a longer successful-update interval $R$ if redraw noise dominates. Validation always uses a separate fixed basis drawn once before training; every candidate checkpoint is evaluated with that same basis, and the selected deployment artifact includes it. Fix validation examples and, for masked prediction, their corruption masks before selection as well; do not compare candidates on different randomly selected targets.

~~~text
initialize parameters; set optimizer moments and successful_count to zero
initialize independent generators for data, dropout and feature draws
draw and save fixed validation/deployment bases
best = none
for each attempted window, up to a declared finite attempt budget:
    save transaction state, including all generators and counters
    choose training bases if the successful-update redraw clock is due
    collect a complete window and count its valid targets globally
    if no targets: discard window; do not advance update/redraw clock
    otherwise:
        clear sequence caches; compute token-sum loss / global target count
        backpropagate through all positions and microbatches
        require finite(loss, gradients); clip; form candidate moments/parameters
        require finite(candidate parameters, moments and derived scalars)
        if any check fails:
            restore model, optimizer and random state; report failed window
            apply only a predeclared bounded retry policy, or stop
        else commit candidates; increment successful_count
    at the declared interval and at the final successful update:
        evaluate finite held-out loss with fixed bases and dropout disabled
        replace best on strictly lower loss; ties keep the earlier checkpoint
    stop at T successful updates or the finite attempt budget
return best checkpoint, or explicit no-valid-model status if best is absent
~~~

On a no-target window, consume its data so the loop can progress, but restore any newly drawn feature basis and its generator and restore the dropout generator; retain the advanced data cursor. Successful-count clocks do not advance. Record skipped/failed windows rather than silently equating attempted and completed training. A failed validation cannot replace an existing best model. Export the **selected** parameters, tokenizer, architecture, feature definition, fixed bases, precision policy and position convention. Keep the latest resumable training state separately, including optimizer moments, data position, generators, redraw clock and successful count.

Generation uses the selected artifact with dropout disabled and empty state for every layer/head/example. Process the beginning token, obtain next-token probabilities, choose the highest-probability symbol with lowest-identifier tie breaking, feed it back, and continue until end token or a declared maximum output length. A sampled decoder is a different declared policy. Commit a token's caches only after every layer and the vocabulary output passes numerical checks; on failure restore all layer caches to the pre-token state. Do not update weights or redraw bases while those caches are live. Changing weights, basis, feature width, position convention or prefix content requires clearing and replaying the prefix. The inspected JAX wrapper lacks decoding and the TensorFlow wrapper retains growing keys/values; the bounded cache here is a specified implementation, not a claim about those wrappers.

A noncausal masked model returns distributions and predictions for requested masked positions. Its exponentiated masked loss is **not** joint autoregressive sequence perplexity; it cannot use the causal sampling loop unchanged. For text comparisons preserve tokenization and counting conventions. Appendix A.1.1 scales PG-19 token-average negative log likelihood by split-specific token-count ratios **before** exponentiating. For byte images, flatten pixels in row-major RGB order, use categorical byte targets, and report mean byte negative log likelihood divided by $\ln 2$. This is a declared complete output head, not a claim that every historical image configuration is identical.

### 7. Count the actual resources

For one head, feature construction costs $O(Lmd)$ and associative evaluation $O(Lmd_v)$; projections, the feed-forward network and vocabulary head add their own work. Drawing dense orthogonal blocks costs $O(\lceil m/d\rceil d^3)$ plus radial sampling. Redrawing every update is not free. Noncausal intermediate features use $O(Lm)$ memory; the causal inference cache uses $O(md_v+m)$ plus a scalar scale, position and basis identity. Basis storage is $O(md)$ per independently sampled head/layer.

Training also stores parameters, optimizer moments, activations, targets, random state and possibly matrix prefixes. Checkpoint replay reduces saved prefixes at the cost of recomputation and boundary states; vocabulary logits can dominate storage. Validation and checkpoint selection add complete forward passes. Dense diagnostic attention can be recovered with identity values, but then $d_v=L$ and the resulting storage/work is quadratic. Do not enable that diagnostic and retain the linear-memory claim.

## Use and adapt the method

### Match the information and output contract

| Scenario | Mapping and valid use | Required replacement or invalid assumption |
|---|---|---|
| Long causal text | Token positions become ordered queries/keys; shifted token identity supplies supervision; prefix state supports generation | Train-only tokenizer fitting and boundary resets remain necessary. Random bases and position counters are part of deployment. |
| Masked protein representation | Amino-acid tokens and separators become positions; selected identities supply targets; use noncausal sums | Preserve family-aware evaluation and define ambiguous residues. Learned token context is not a physical interaction predictor. |
| Multivariate sensor forecasting, proposed | Use a fixed channel order on a fixed timestamp grid. Concatenate filled standardized values, presence indicators and elapsed time; affine-map to $D$; a new linear head predicts standardized values at the next grid timestamp | Fit statistics only on training observations; preserve missing-input and target masks separately. Return timestamped channel forecasts and declared unavailable channels. Initialize new heads with the stated affine rule; reuse attention weights only when compatible and validate this transfer. |
| Arbitrary graph edge masks | Nodes can supply token features, but adjacency makes permitted keys query-dependent | A single global $S,z$ cannot enforce arbitrary edges. Ignoring adjacency is a different model even when shapes match; use a compatible factorization or explicit neighborhood attention. |

For this bounded sensor construction, select a known fixed cadence $\Delta>0$ before training. Retain channels with at least one finite observed training value, freeze their order, and mark channels with no training observations unavailable rather than inventing statistics or forecasts. For retained channel $c$, compute training-only mean $\mu_c$ and population standard deviation $\sigma_c$; use $s_c=\sigma_c$ when positive and $s_c=1$ in the channel's recorded measurement unit when constant. An observed value becomes $(v_{tc}-\mu_c)/s_c$ with presence indicator 1. An absent value becomes numeric zero with indicator 0, without performing arithmetic on its missing marker. Reject nonfinite values labeled observed.

With $C$ retained channels, concatenate the $C$ filled values, $C$ indicators and elapsed grid time $(\tau_t-\tau_{\mathrm{session\ start}})/\Delta$, giving fixed width $2C+1$. A fully unobserved step is still a valid token; a padded step is invalid. The new affine input map replaces token embedding, and the new linear head replaces the vocabulary head. Begin with the first grid step, without beginning/end tokens, and produce one next-step forecast as each input arrives. Reset at session boundaries; multi-step feedback without new observations is outside this bounded construction. Export the statistics, channel order, cadence and selection metric.

Use **standardized mean squared error** as the declared tutorial objective. Let $z_{t+1,c}=(v_{t+1,c}-\mu_c)/s_c$ be an observed target and $\widehat z_{t+1,c}$ the corresponding linear-head prediction. For the set $\mathcal O$ of observed next-step channel targets across the complete update window and all workers,
$$
\mathcal L_{\mathrm{sensor}}=
\frac{1}{|\mathcal O|}
\sum_{(t,c)\in\mathcal O}
\left(\widehat z_{t+1,c}-z_{t+1,c}\right)^2 .
$$
Fill missing target slots before arithmetic and mask their losses; require finite fitted statistics, transformed observed targets, predictions and loss. Skip a window with $|\mathcal O|=0$. Each scored prediction receives derivative $2(\widehat z-z)/|\mathcal O|$; the output head sends its weight-transposed derivative into the causal backbone, and training updates both new heads and every unfrozen backbone parameter. Independently initialized nonzero head weights permit this path from the first informative loss. Target masking does not zero valid intermediate contextual gradients. Use the main optimizer, finite-check and transaction procedure with this regression loss in place of token cross-entropy. Select checkpoints by the same standardized squared-error sum divided by the full held-out observed-target count, with the same channel weighting, finite-result requirement and earlier-checkpoint tie rule.

Return $\mu_c+s_c\widehat z_{t+1,c}$ labeled by channel and the known timestamp $\tau_t+\Delta$. An unavailable-channel label means the model lacks training support for that channel; it does not predict whether a future measurement will be observed. Input presence flags describe only information already available at the forecast origin. This is an architecture transfer, not a claim that text vocabulary weights encode sensor meaning. Irregular next-event timing requires a different timestamp/output contract.

### Change feature count without confusing preservation and capacity

Increasing $m$ expands the sampled feature representation without changing residual width or any learned matrix shape. Copy learned weights and optimizer moments, draw the new basis, reset caches and compare held-out loss under a fixed evaluation draw. There are no new trainable feature rows to initialize or give a separate learning rate. Query/key weights immediately receive gradients through the new map; the old optimizer moments can initially be mismatched to it.

A purely function-preserving conversion can duplicate each old feature $r$ times and divide each copy by $\sqrt r$. Its kernel is unchanged, but it adds no distinct directions and thus no new capacity. Replacing copies with independent directions ends that preservation. Ordinary independent feature expansion also changes the initial function; neither should be called exact pretrained conversion.

Compare old $m$, changed $m$ with the old recipe, and changed $m$ with budgeted retuning. Prioritize redraw interval and query/key update size if loss spikes immediately; inspect approximation error on fixed queries and long-range retrieval separately from task loss. Increasing $m$ also changes throughput, basis draw cost and cache size. Decreasing $m$ can restrict information even after good optimization; the $m=1$ trace makes that limitation concrete.

### Change attention sharpness or head width

To introduce temperature $\tau>0$, divide both raw query and key by $d^{1/4}\sqrt\tau$ before the positive map. This estimates $\exp(q^\top k/(\sqrt d\,\tau))$. Start from $\tau=1$ to retain the previous mathematical kernel; increasing it smooths attention and can reduce extreme log-feature variation, but may erase selective retrieval. A learnable option stores $\tau=\exp(a)$ with $a=0$ initially and constrains $a$ to a declared finite interval after each candidate update. Check the derived temperature and features before committing; report if clipping is active. Its gradient reaches $a$ through both scaled projections from the first informative loss. Do not claim the temperature alone fixes every variance problem.

Changing head count at fixed $D$ changes $d$, the $d^{-1/4}$ scale, random-vector radii and the grouping of learned features. A concrete equal-width mapping requires $H_{\mathrm{new}}$ to divide $D$: keep the flat $D$ output channels of each query/key/value projection in their original order, split them into $H_{\mathrm{new}}$ contiguous groups of width $D/H_{\mathrm{new}}$, concatenate outputs in that same order and retain the output projection. Copy corresponding flat optimizer moments, redraw compatible bases and clear caches. A reshape does not preserve the function because each head normalizes separately. Initialize genuinely added channels independently with the declared fan-based rule when changing total widths. Prioritize initialization scale, query/key learning rate, warmup and feature count per head before drawing a capacity conclusion from unstable training.

### Convert a pretrained softmax model

Keep its tokenizer, positions, normalization order, residual paths, projections, biases and output head exactly as found; the scratch tutorial's pre-normalization stack is not a conversion instruction. Replace only the attention operation after checking causal, padding and bias semantics. Unsupported pairwise biases block that direct conversion unless an explicit new compatible operation is supplied. Copy learned weights, initialize independent bases and discard dense-attention caches. Measure the immediate change with dropout disabled and fixed bases before any training.

A concrete staged option freezes copied non-attention parameters for a declared first phase and trains query/key/value/output projections at a reduced candidate peak rate, then unfreezes all copied parameters. Initialize new optimizer moments to zero at conversion; maintain them when continuing the same parameter group, and initialize moments for newly unfrozen parameters at zero with a fresh group step count. Use a short warmup after each transition if gradients or updates spike; do not reset already trained groups' clocks accidentally. All projection paths have gradients immediately, while frozen weights still transmit activation gradients. If every parameter is frozen, no recovery is possible.

Choose peak rates and phase lengths within a fixed tuning budget, starting below the original fine-tuning rate when the immediate discrepancy is large. Compare a no-freeze conversion as well: freezing may prevent needed coadaptation. Track fixed-input attention error, token loss, query/key norms and per-group update-to-weight norms. Distinguish immediate preservation, performance under the original recipe and performance after equal-budget retuning. An exact-attention baseline given equal tuning effort is needed before assigning recovery to the approximation.

### Couple training changes to their mechanism

Use $\eta_g(t)=r_g\eta_{\mathrm{peak}}s_g(t)$ for parameter group $g$: $r_g$ is a declared multiplier and $s_g$ its warmup/decay curve. There is no universal new-layer multiplier. For scratch training the initial schedule is fixed; if a new feature map or larger depth destabilizes early updates, compare lower peak rate and a finite linear warmup before changing several regularizers at once. A shortened budget should use a schedule ending at the new successful-update budget, not silently truncate a longer schedule halfway through its decay.

For a concrete warmup-plus-cosine alternative, choose warmup count $W<T$, final ratio $\rho\in[0,1]$, and set $s(t)=t/W$ for $1\leq t\leq W$, followed by
$s(t)=\rho+(1-\rho)(1+\cos(\pi(t-W)/(T-W)))/2$.
With $W=0$, use the cosine phase from the start. Record the choice as an adaptation, not a published Performer default. Redraw cadence, gradient accumulation, global token normalization and clipping must remain explicit because they change what one successful update means.

## Specific limits and candidate improvements

**Finite feature space restricts selectivity.** For noncausal attention, the unnormalized sampled matrix has rank at most $m$; row normalization does not increase rank. Causal masking can change that rank, so the noncausal statement must not be copied to the triangular matrix. At fixed features, arbitrarily sharp selection among growing numbers of keys is not guaranteed. Increasing $m$ is the direct capacity intervention; a different temperature changes the target function rather than recovering missing directions. [P1, Appendix F.6]

**Local exact attention can preserve fine distinctions while retaining a bounded global summary.** The following proposed mixture is implementable and deliberately defines a new operator:
$o_i=(1-\gamma)o_i^{\mathrm{global}}+\gamma o_i^{\mathrm{local}}$,
where local output is ordinary softmax over the last $w$ valid positions, including the current one. Maintain a first-in, first-out (FIFO) queue for those keys and values. Use the same query/key/value projections and apply the existing output projection once after mixing. Each branch has its own denominator; this is not the softmax over their union.

~~~text
retain the existing global recurrent state
also retain a FIFO of the last w valid keys and values
insert current key/value; remove oldest entries beyond w
local_scores = dot(current_query, each retained_key) / sqrt(d)
local_output = softmax(local_scores) @ retained_values
mixed_output = (1 - gamma) * global_output + gamma * local_output
~~~

Start with a trainable scalar $\gamma=0$ and project its candidate update into $[0,1]$. With the previous basis and weights retained, this initially preserves the old global output. Its initial derivative is the downstream gradient dotted with $o_i^{\mathrm{local}}-o_i^{\mathrm{global}}$; it may be zero or point outside the interval, so a boundary gate can remain closed. Inspect that signal before claiming the branch learned. If it cannot open, compare a declared small positive initialization, which sacrifices exact initial preservation. Shared projections still learn through the global path from the first step; no independently initialized branch is silently starved.

The FIFO adds $O(w(d+d_v))$ state and $O(w(d+d_v))$ work per token, counting both scores and the weighted value read. Preserve masks, reset both states together, include the FIFO in the complete-token rollback transaction, and stage the gate optimizer moment from zero. Start the gate with no weight decay and a separately logged candidate rate; reduce that rate if it switches abruptly, and recheck global/local output scales. Compare against global-only, local-only and larger-$m$ models under the same training and latency budgets. Reject the mixture if local gains erase necessary long-range retrieval or its added work defeats the resource objective. This is a practical proposal, not a novelty or measured-benefit claim.

**Unbounded positive features remain numerically and statistically difficult.** Scaling cannot recover erased precision or eliminate estimator variance. The nearest inspected solution, FAVOR++, uses a negative quadratic term in its random-vector exponent and data statistics to obtain bounded features with improved variance under its conditions. This report does not reconstruct FAVOR++; its implementable interventions are precision/replay policy, feature count, temperature and controlled redraw, with their stated accuracy costs. [P4, §§3–4]

**Memory savings require a matching backward implementation.** Prefix-state storage, feed-forward activations and logits can dominate full training. The checkpoint procedure above preserves cross-block gradients at extra work; SLiM is a related complete-gradient alternative. Redraw during replay, detached boundaries or an optimizer step between blocks invalidates the intended gradient. Compare maximum memory, full update time and gradient behavior separately; a smaller cache is not enough. [P5, §§3–4]

## Remaining gaps and sources

The report supplies complete implementable choices for the main method and selected adaptations. Historical experiment manifests, exact weight-decay implementation, all initializer choices, accelerator kernels and complete decoding integrations are not recovered. These gaps limit claims of historical reproduction, not the ability to build the specified method. Proposed settings and cross-domain transfers have no measured validation.

- **P1:** [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794v4), supplied revision; source pages and figures are recorded in source inspection.
- **C1:** [Historical official JAX core](https://github.com/google-research/google-research/blob/c249ee982c9ca3bb0cca4788758435c87c71fc7d/performer/fast_attention/jax/fast_attention.py), [wrapper](https://github.com/google-research/google-research/blob/c249ee982c9ca3bb0cca4788758435c87c71fc7d/performer/fast_attention/jax/attention_module.py) and [TensorFlow implementation](https://github.com/google-research/google-research/blob/c249ee982c9ca3bb0cca4788758435c87c71fc7d/performer/fast_attention/tensorflow/fast_attention.py); fingerprints.
- **P2:** [Random Features for Large-Scale Kernel Machines](https://people.eecs.berkeley.edu/~brecht/papers/07.rah.rec.nips.pdf), NeurIPS 2007, §3 and Algorithm 1.
- **P3:** [Orthogonal Random Features](https://arxiv.org/pdf/1610.09072), NeurIPS 2016, §3 and marginal-distribution arguments.
- **R1:** [Retained Linear Attention report](linear-attention-2020-autoregressive-transformers.md), especially construction, complete gradients and state handling.
- **P4:** [Chefs' Random Tables](https://papers.nips.cc/paper_files/paper/2022/file/df2d62b96a4003203450cf89cd338bb7-Paper-Conference.pdf), NeurIPS 2022, §§2–4.
- **P5:** [Sub-Linear Memory: How to Make Performers SLiM](https://arxiv.org/html/2012.11346v1), §§3–4.
- **P6:** [FlashAttention](https://arxiv.org/abs/2205.14135v2), abstract; used here only for the exact-attention efficiency alternative.

## Review status

Fresh skill loading and source inspection establish the reading process, not implementation success or model benefit.
