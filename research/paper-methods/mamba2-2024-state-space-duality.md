# Mamba-2: state-space duality and chunked sequence computation

## Conclusion and scope

Mamba-2 makes a restricted selective state-space model easier to compute with matrix multiplication. Each head compresses its history into a fixed-size matrix, applies an input-dependent scalar decay, writes the current input, and reads the updated state. The same operation has a causal attention-like form and a chunked evaluation that combines local matrix products with state passing. This is an exact algebraic equivalence for the selected model, **not an exact replacement for ordinary softmax attention**.

The engineering opportunity is bounded decoding memory and efficient long-sequence computation. The tradeoff is compressed history and a shared decay within each head. Faster evaluation can make a larger state affordable, but neither larger state nor the equivalence theorem guarantees retrieval quality, stable optimization or a whole-model speedup.

This report reconstructs the supplied 52-page arXiv **2405.21060v1, May 31, 2024**, published at ICML 2024. It distinguishes the mathematical paper, the official repository at **219f03c840d5a44e7d42e4e728134834fddccf45, June 5, 2024**, and explicitly proposed portable implementation choices. All paper pages, Figures 1–10, Listing 1 and Tables 1–10 were inspected. No model code or experiment was executed.

## Method coverage

| Unit | Treatment |
| --- | --- |
| State-space and attention connection | Derive the selected scalar-transition model; distinguish linear evaluation from the input-dependent nonlinear network and local rank from global rank. |
| State Space Duality (SSD) algorithm | Original forward and backward guidance, chunk boundary states, stable segment sums, partial chunks, final state and cost. |
| Mamba-2 block | Parallel projections, causal convolution, grouped input/read vectors, discretization, direct path, gate, normalization and residual integration. |
| Language-model training and deployment | Shifted targets, loss reduction, parameter initialization, optimizer state, failures, selection, prefill and single-token decoding. |
| Head/state changes, depth and hybrids | Implementable conversion proposals with initial learning behavior and coupled training decisions. |
| Distributed computation | Explain head partitioning and context boundary contracts; exclude a complete distributed kernel implementation and its unmeasured performance. |
| General structured masks and alternative scan decompositions | Explain their conditions and why the chosen algorithm suffices. Fourier/Toeplitz variants and every general semiseparable factorization are not additional implemented architectures. |
| Experiments | Preserve consequential comparisons and their confounders. The exact historical pretraining/evaluation run is not claimed recovered. |

A **state-space model** updates an internal state as inputs arrive. **Semiseparable** describes a matrix whose rectangles contained on or below its diagonal have bounded rank. Here it explains how distant chunks communicate through a small state. It does not mean the entire sequence matrix has low rank.

## Construction and development

The inherited ingredients matter. [S4](s4-2022-structured-state-spaces.md) uses an input-independent linear dynamical core that can be evaluated as convolution or recurrence. Mamba-1 makes its transition and input/read parameters depend on the data; a fixed convolution kernel no longer represents the whole sequence. In its released block, input projection and short convolution produce features, a subsequent projection produces input/read vectors and a low-rank step-size representation, and a selective scan processes each feature channel with its own diagonal state transition. [P1, §§2–3, 10.1; C1, mamba_simple.py, constructor/forward]

Mamba-2 changes both the sequence operator and the surrounding block. It ties the state transition to a scalar times the identity within each head, shares that sequence transformation over several value channels, and computes the input, read and step-size branches from the block input in parallel. It adds normalization after the multiplicative output gate. A larger state can then be processed using matrix products instead of a fully expanded elementwise scan. These changes must not be attributed to the algorithm alone. [P1, §§5–7, Figure 6]

[Linear Attention](linear-attention-2020-autoregressive-transformers.md) already connected finite-feature attention to a recurrent matrix memory. [RetNet, v4](https://arxiv.org/abs/2307.08621v4) already offered parallel, recurrent and chunkwise computation. [GateLoop, v2](https://arxiv.org/abs/2311.01927v2) used data-dependent transitions and derived an attention form. [Gated Linear Attention](https://arxiv.org/abs/2312.06635) also combines data-dependent gating with hardware-aware algorithms. These precedents prevent crediting Mamba-2 with inventing recurrence/attention duality or chunking in isolation. The useful contribution is its semiseparable framework, specific restriction and algorithm, and coordinated block/system design. Chronology alone does not establish influence or priority.

For one head, let a token's value be $x_t\in\mathbb R^P$, input vector $b_t\in\mathbb R^N$, read vector $c_t\in\mathbb R^N$, and scalar transition $a_t$. Use state $S_t\in\mathbb R^{P\times N}$, with time starting at zero:

$$
S_t=a_tS_{t-1}+x_tb_t^\top,\qquad y_t=S_tc_t,\qquad S_{-1}=0.
$$

At this stage $b_t$ already includes any discretization multiplier. Unrolling gives

$$
y_i=\sum_{j=0}^{i}\left(c_i^\top b_j\right)
\left(\prod_{k=j+1}^{i}a_k\right)x_j,\qquad
Y=(L\odot CB^\top)X,\qquad
L_{ij}=\begin{cases}\prod_{k=j+1}^{i}a_k,&i\geq j,\\0,&i<j.\end{cases}
$$

Rows of $B,C,X$ are token vectors. An empty product is one, so the current token contributes without an extra transition. Queries correspond to $C$, keys to $B$, and values to $X$. The diagonal is included; causal prediction comes from predicting the *next* token. There is no row softmax, denominator state or automatic inverse-square-root score multiplier. Signed input/read features are allowed.

This formula is linear in $X$ **holding the computed coefficients fixed**. In the network, the coefficients also depend on its input; gradients must follow those dependencies. The matrix can be full rank: with constant scalar input/read vectors and all decays equal to one, it is the full-rank lower-triangular matrix of ones. Only the relevant off-diagonal interactions factor through the state. General diagonal transitions with distinct decay per state coordinate do not fit the single scalar mask used here. P1's bounded-order autoregression characterization uses the specific linear recurrence definition in Appendix C.2; it is not a theorem that every efficient autoregressive neural model is this block.

## What the diagrams establish

| Location in supplied PDF | Interpretation and implementation consequence |
| --- | --- |
| Figure 1, p. 2; Figure 4, p. 18 | A relationship map and intersection of model families, not permission to replace arbitrary attention. The notation table identifies input/read vectors with keys/queries. |
| Figure 2, p. 9 | Rank bounds apply to selected lower-triangular rectangles. Do not replace the full mixer by one low-rank factorization. |
| Figure 3, p. 15 | Causal, decay and semiseparable masks are lower triangular. The illustrated Fourier/Toeplitz possibilities are broader structured transformations; speed does not imply causality. |
| Figure 5, p. 20; matrix example p. 19; Listing 1, p. 21 | Orange is within-chunk input-to-output; green writes a zero-initialized chunk state; yellow propagates states; blue reads the incoming state. Each output adds orange and blue exactly once. |
| Figure 6, p. 23 | Parallel branches originate before convolution; the released convolution acts on the concatenated value/input/read channels. The gate precedes the added normalization. |
| Figure 7, p. 27 | Heads can be assigned to devices and their projected outputs summed. Sequence partitions communicate boundary states; a complete block additionally needs convolution history. |
| Figure 8, p. 28 | Recall accuracy versus model width at lengths $256,512,1024$. Larger state helps in this task, but Mamba-2 also improves at matched state size; no single cause is isolated. |
| Figures 9–10, p. 29 | Scaling plot uses logarithmic perplexity/FLOP axes and length $8192$. Kernel timings use A100 80 GB PCIe; the right panel fixes length $4096$ and varies state width. Kernel speed is not complete training speed. |
| Tables 1–3, pp. 29, 31; Table 10, p. 52 | Tokenizer, model scale, task and hybrid composition affect comparability. Mean accuracy can improve while individual tasks regress. |
| Tables 4–7, pp. 32–33; Table 9, p. 51 | Block and head ablations change different factors. Some head comparisons also change depth; the training table's depth/head entries describe Transformers, not a direct Mamba-2 configuration. |
| Appendix B, pp. 42–48 | State passing and associative composition implement the same affine recurrence with different work/span tradeoffs. This report chooses chunk matrix products plus a state scan. |

Several source inconsistencies require an explicit convention. Equation 9 prints $Y=GV$ after defining $M=f(G)$; the general attention output should use $M$, consistent with Equation 11. The RetNet indicator on p. 14 reverses the lower-triangular orientation. Theorem 6.1 prints an inference cost inconsistent with pp. 18 and 22; the recurrence below requires $O(PN)$ per head per generated token. Section 8.3's instruction to zero a transition at a sequence's end is ambiguous under its own recurrence: this report resets **before the first token of the next sequence**, and resets convolution history too. Sections 8.1–8.2 name a normalized intermediate but print the preceding gated intermediate in the output formula; Figure 6 and released code apply normalization. Table 5's lower multi-head/multi-state labels conflict with their head counts; use the explicit counts, not the names, for those rows. These are visible in the PDF, not merely extraction artifacts.

## Evidence and possible causes

The strongest efficiency explanation is a change in available hardware operations. Figure 10 reports SSD taking roughly two to eight times less time than Mamba's fused scan at state width $64$, on the stated A100 configuration. Larger state widths increase the scan's time much more sharply. This supports the value of matrix multiplication under those conditions. It does not establish the same multiplier for backward, optimizer updates, validation, communication or complete models. Section 9.3 explicitly warns that short-sequence Mamba-2 training can lose to a Transformer containing inexpensive feed-forward layers. Reuse the [FlashAttention report](flashattention-2022-io-aware-attention.md) for the distinction between arithmetic, memory movement and end-to-end time.

Table 4 holds the **SSD core** fixed while changing its wrapper. Sequential projections without added normalization give perplexity $11.76$; adding normalization gives $11.54$. Parallel projections give $11.66$ without and $11.49$ with normalization, while parameters change from $129.3$ million to $126.5$ million. This supports the wrapper choices within that study. It does not directly compare the original Mamba-1 diagonal core with SSD or isolate why matched-state recall improved.

Table 5's $125$ million parameter comparison gives multi-input sharing $11.66$, multi-contract $12.62$ and multi-expand $12.59$, with equal layer count and state dimensions. More aggressive changes in head sharing also change layer count to match parameters. Thus sharing is a substantive representation choice; parameter matching alone does not isolate it. Tables 6–7 do not show a consistent advantage for softmax-inspired feature expansions. Added denominator normalization can introduce instability. Choosing such a feature map requires a new normalization and scaling analysis, not just transplanting an attention kernel.

In Table 3, models of about $2.7$ billion parameters trained on $300$ billion Pile tokens have perplexities $6.13$ for Transformer++, $6.09$ for pure Mamba-2, and $5.95$ for Mamba-2 with six attention layers. Mean downstream accuracies are $60.2$, $60.2$ and $61.0$ respectively. The hybrid is compatible with the hypothesis that explicit retrieval complements compressed state, but its different layer composition and optimization interactions remain alternative explanations. Table 2's best listed value uses six of forty-eight layers, or $12.5\%$; “about ten percent” is a study result, not a universal allocation rule.

Later Gated DeltaNet work distinguishes scalar forgetting from targeted correction of a stored association. Its supplied paper, §§2–4 and Table 2, finds different failure patterns on repeated synthetic context and real-text distractors. It uses $1.3$ billion parameter models trained on $100$ billion FineWeb-Edu tokens, with a different tokenizer and recipe. It supports testing memory interference and forgetting separately; it cannot retrospectively prove that either explains all Mamba-2 benchmark differences. [R4]

Useful discriminating comparisons keep tokenizer, samples, loss mask, model/optimizer budget and evaluator fixed. Compare matched state size to affordable larger state; then vary the wrapper independently. For retrieval, vary distractor density, association count, conflicting writes and distance separately. For efficiency, measure prefill, single-token decoding, full forward/backward and full update time separately. Report both unchanged-recipe results and equal-budget retuning, including equivalent tuning effort for the baseline. A failure after retuning still does not uniquely identify a capacity defect.

## Implement the method

### 1. Define the block and state contract

Let batch size be $B_{\mathrm{batch}}$, length $T$, external width $D$, expanded width $E=HP$, heads $H$, value width per head $P$, state width $N$, and sharing groups $G$ dividing $H$. The core state has shape $B_{\mathrm{batch}}\times H\times P\times N$. Each group supplies one input vector and one read vector, each of width $N$, to its assigned contiguous heads. These vectors are **activations**, not the learned projection matrices that produce them.

The taught baseline uses the entire expanded width for SSD, one group, causal convolution width $K$, zero initial states, and no extra feed-forward branch inside the mixer. It uses tokenwise pre-normalization and an outer residual connection. Optional partial-SSD/gated-MLP branches in C1 are excluded to keep the core construction explicit. Dimensions must be positive and $E$ divisible by $P$; general grouped variants must also satisfy $H\bmod G=0$.

For a normalized block input $u_t$, one learned linear projection produces $z_t$, raw value/input/read channels $r_t$, and step-size logits $d_t$. Their widths are $E$, $E+2GN$ and $H$. Apply a separate causal depthwise filter to each channel of $r_t$:

$$
v_{t,j}=\operatorname{SiLU}\left(\beta_j+\sum_{k=0}^{K-1}w_{j,k}r_{t-k,j}\right),
\qquad \operatorname{SiLU}(s)=s\,\sigma(s).
$$

Here $k=0$ means the current token; reverse the stored kernel if a framework uses the opposite convention. Missing earlier tokens are zero. Split $v_t$ into $x_t\in\mathbb R^{H\times P}$ and raw vectors $B_{t,g},C_{t,g}\in\mathbb R^N$. Convolution **and** SiLU apply to all three branches. The gate $z_t$ and step logits bypass that convolution.

Use learned per-head log rates $\theta_h$, step biases $\delta_h$ and direct-path weights $d_h^{\mathrm{skip}}$:

$$
\begin{aligned}
A_h&=-\exp(\theta_h),&
\Delta_{t,h}&=\operatorname{softplus}(d_{t,h}+\delta_h),\\
\ell_{t,h}&=\Delta_{t,h}A_h,&a_{t,h}&=\exp(\ell_{t,h}),\\
b_{t,h}&=\Delta_{t,h}B_{t,g(h)},&c_{t,h}&=C_{t,g(h)}.
\end{aligned}
$$

The released input update is $\Delta Bx$, rather than the exact zero-order-hold input integral. Do not silently change it to $(\exp(\Delta A)-1)B/A$. The SSD mathematical recurrence uses the already transformed $a,b$; the minimal code accepts **log decay** as its argument named A. Passing $a$ where $\ell$ is expected exponentiates the wrong quantity. C1's minimal comparison supplies $x\Delta$, $A\Delta$, $B,C$, which is equivalent to placing $\Delta$ in $b$.

After the recurrent read, add $d_h^{\mathrm{skip}}x_{t,h}$, flatten the heads, multiply by $\operatorname{SiLU}(z_t)$, normalize, and project back to $D$. For the baseline the added root-mean-square normalization uses all $E$ channels of the current token:

$$
\operatorname{RMSNorm}(v)_j=
\gamma_j\frac{v_j}{\sqrt{E^{-1}\sum_{k=1}^{E}v_k^2+\epsilon}},
\qquad \epsilon=10^{-5}.
$$

There is no centering or batch/time reduction. The learned scale $\gamma$ starts at one. Inner normalization follows the gate; outer normalization precedes the mixer. They perform different jobs. The residual result is $u^{\mathrm{raw}}+\operatorname{Mixer}(\operatorname{RMSNorm}(u^{\mathrm{raw}}))$. Stacking these blocks, applying final RMSNorm and a vocabulary projection yields next-token logits. The pure model has no mandatory separate Transformer feed-forward sublayer or position embedding. [C1, mamba2.py; layernorm_gated.py, reference normalization; block.py; mixer_seq_simple.py]

### 2. Start with the recurrent calculation

This original pseudocode defines the semantic reference. A later parallel implementation must calculate the same outputs and initial/final states.

~~~text
At an independent stream's start, initialize every head's S and raw history to zero.
layer_step(raw_hidden, committed_layer_caches):
    S,old_history=committed_layer_caches          # S[h] has shape [P,N]
    u=outer_RMSNorm(raw_hidden)
    z,r,d=split(input_affine(u),[H*P,H*P+2*G*N,H])
    window=append_copy(old_history,r)   # missing pre-document history is zero
    f[j]=SiLU(conv_bias[j]+sum_lag(w[j,lag]*window[-1-lag,j]))
    x,B,C=split_and_reshape(f,[(H,P),(G,N),(G,N)])
    for h in range(H):
        g=h//(H/G); Delta[h]=softplus(d[h]+dt_bias[h]); A[h]=-exp(log_rate[h])
        log_decay[h]=Delta[h]*A[h]; decay[h]=exp(log_decay[h])
        b[h]=Delta[h]*B[g]; c[h]=C[g]
    check raw and derived parameters are finite; Delta > 0; 0 <= decay <= 1
    for h in range(H):
        S_next[h]=decay[h]*S[h]+outer(x[h],b[h])
        y[h]=S_next[h] @ c[h]+skip_weight[h]*x[h]
    v=flatten_heads(y)*SiLU(z); mixer_output=out_affine(gamma*v/sqrt(mean(v^2)+1e-5))
    history_next=last(window,K-1)   # empty for K=1
    require finite(S_next,history_next,mixer_output)
    return mixer_output,(S_next,history_next)
Run this step for real tokens in order under the whole-model transaction in §6.
Return collected outputs and all layers' final caches.
~~~

Finite arithmetic can underflow a very small decay to zero; that loses distant memory but need not produce an invalid state. A nonfinite rate, step, product, state or output invalidates the attempt. The layer routine returns candidate states; it never advances persistent decoding caches on its own. The whole-model transaction in §6 commits every layer together. Retry from the same uncommitted token with an explicitly changed precision configuration, or return a failure and the last valid prefix. A generic “zero NaNs” operation changes the model.

### 3. Derive the chunk algorithm

For a chunk spanning indices $s$ through $e$, define

$$
D_{ij}=\exp\!\left(\sum_{k=j+1}^{i}\ell_k\right)\ (s\leq j\leq i\leq e),\quad
p_i=\exp\!\left(\sum_{k=s}^{i}\ell_k\right),\quad
r_j=\exp\!\left(\sum_{k=j+1}^{e}\ell_k\right),\quad q=p_e.
$$

These quantities are per head. The four computations are:

$$
Y_i^{\mathrm{local}}=\sum_{j=s}^{i}D_{ij}(c_i^\top b_j)x_j,\qquad
U=\sum_{j=s}^{e}r_jx_jb_j^\top,\qquad
S_{\mathrm{out}}=qS_{\mathrm{in}}+U,\qquad
Y_i=Y_i^{\mathrm{local}}+p_iS_{\mathrm{in}}c_i.
$$

$S_{\mathrm{in}}$ is the state **before** token $s$; $U$ is the final state with a zero incoming state. Add the direct path, gate and normalization only after combining the two output contributions. The state passed to the next chunk is $S_{\mathrm{out}}$, not $U$ and not an already read output.

~~~text
Project and causally convolve real tokens; retain gradient connections.
Split each independent sequence into chunks of at most Q tokens.
For every chunk and head, in parallel:
    Form lower-triangular log segments:
        log_segments[j,j] = 0
        log_segments[i,j] = log_segments[i-1,j] + log_decay[i], for i > j
        positions above the diagonal are excluded before exponentiation
    D = exp(log_segments); entries above the diagonal are zero
    p = exp(forward cumulative sum of this chunk's log_decay)
    r = exp(reverse exclusive cumulative sum of this chunk's log_decay)
    local_output = ((C @ B_discrete.T) elementwise D) @ X
    U = X.T @ (r[:,None] * B_discrete)
    q = last(p)
Scan chunk pairs (q,U) in sequence order:
    retain the incoming S for each chunk
    S = q*S + U
For every chunk, in parallel:
    read = local_output + p[:,None] * (C @ incoming_S.T) + skip_weight*X
For each real token: v=flatten_heads(read)*SiLU(z); mixed=out_affine(gamma*v/sqrt(mean(v^2)+1e-5))
Return raw_hidden+mixed, the last S, and each stream's final K-1 raw convolution inputs.
~~~

The displayed loops define operations, not a promised optimized kernel. Independent column-wise prefix sums form log segments without subtracting two large cumulative sums. Reverse exclusive sums likewise avoid subtraction when producing $r$. The paper's Listing 1 uses prefix subtraction; the June release adds a more stable segment helper, but retains subtraction in its end-state factors. This tutorial deliberately uses addition-only local sums throughout. Keep log rates, segment accumulation and state accumulation in sufficient precision, with float32 as the reference choice.

The scan composes affine maps. If a left interval has $(q_L,U_L)$ and the following right interval has $(q_R,U_R)$, their composition is

$$
(q_R,U_R)\circ(q_L,U_L)=(q_Rq_L,\ q_RU_L+U_R).
$$

Composition is associative but not commutative. Use an exclusive prefix for incoming states and an inclusive prefix for outgoing states. A sequential chunk scan is a correct linear-work reference; a work-efficient parallel prefix can reduce dependency depth. The paper's compact Listing 1 instead materializes a matrix over chunks, adding quadratic work in the number of chunks. The pinned optimized state-passing kernel loops over chunks while parallelizing state coordinates; do not describe every released path as a parallel prefix scan. The author's [algorithm explanation](https://tridao.me/blog/2024/mamba2-part3-algorithm/), “The SSM Scan” and “Stability,” also warns about the compact example's long-sequence cost and cancellation.

Partial final chunks are processed at their real lengths. If a fixed-tile kernel requires padding, exclude padded positions before convolution, loss and state updates; a zero input alone is insufficient because biases and decays still act. A proposed identity padding transition is $a=1$, $b=0$, with no convolution-history shift and no emitted output. It is an execution mask, not a learned step size.

### 4. Gradients and boundary checks

Differentiate through projection, convolution, both coefficient branches, all chunk states, gating and both normalizations. A chunk boundary is not a stop-gradient boundary. A bar denotes a loss gradient: $\bar y_t=\partial\mathcal L/\partial y_t$. The matrix $R$ accumulates the gradient arriving at the current state from later computations, not another forward state. The following reverse step adds the current read's contribution; $\langle U,V\rangle_F$ means sum of elementwise products:

$$
\bar c_t=S_t^\top\bar y_t,\quad
R\leftarrow R+\bar y_tc_t^\top,\quad
\bar x_t=Rb_t,\quad
\bar b_t=R^\top x_t,\quad
\bar a_t=\langle R,S_{t-1}\rangle_F,\quad
R_{\mathrm{previous}}=a_tR.
$$

Initialize $R$ with any gradient of the returned final state, otherwise zero. Add direct-path gradients separately. Then $\bar\ell_t=a_t\bar a_t$; the gradient of $\Delta$ receives contributions from both $\ell=\Delta A$ and $b=\Delta B$. Shared $B,C$ projections sum gradients over every assigned head. Upstream input gradients also sum all projected branches. The state is activation memory, not an optimizer-updated parameter. C1's combined backward accepts final-state gradients and returns initial-state gradients.

A hand-derived boundary example exposes indexing errors. Let one scalar head have $a_0=a_1=a_2=1/2$, all input/read vectors equal one, values $(2,4,6)$, initial state zero, and chunk size two. Recurrence gives states and outputs $(2,5,8.5)$. The first chunk's zero-state final value is $5$. The last one-token chunk has local output $6$ and incoming contribution $0.5\times5=2.5$. If it is an independent sample, its output must instead be $6$. Zeroing the previous chunk's final transition does not prevent its last written value from leaking forward. This is an analytical trace, not an executed test.

There is a second leak route. With a two-tap causal filter whose two weights are one, a new sample's raw first value $7$ following another sample's last value $3$ becomes $10$ before SiLU unless convolution history is cleared. Resetting only $S$ cannot repair the already contaminated $x,B,C$. Segment identifiers must therefore reach both operations, and next-token loss must exclude cross-sample targets. The pinned fused path accepts segment indices; its high-level model wrapper and unfused convolution path do not consistently forward/use them. The tutorial processes independent sequences explicitly unless that complete path has been verified.

### 5. Initialization, objective and complete updates

The pinned module's defaults are expansion $2$, head width $64$, state width $128$, convolution width $4$, one group and chunk size $256$. They are released choices, not necessary constants. Select dimensions from state memory, required recall and hardware limits; keep the chosen configuration in the saved model.

For each head, C1 samples a positive rate uniformly from $[1,16]$ and stores its logarithm, then uses its negative exponential in computation. It samples a reference step log-uniformly from $[0.001,0.1]$ and initializes

$$
\delta_h=\Delta_h^{(0)}+\log\!\left(-\operatorname{expm1}(-\Delta_h^{(0)})\right).
$$

This is inverse softplus. It targets the step when the input-dependent logit is zero; it does not constrain every actual initial step to that range. Preserve this bias rather than applying generic zero-bias initialization. The direct path and normalization scales start at one. Declare actual optimizer groups: exclude the rate logs, step biases and direct-path weights from weight decay as C1 requests; exclude normalization scales/biases in the tutorial. An attribute in a parameter object is not enough unless the optimizer builder obeys it.

For a portable from-scratch reference, initialize ordinary weights as $w\sim\mathcal U(-1/\sqrt f,1/\sqrt f)$, where fan-in $f$ is the number of input terms contributing to one output: the input width of a linear row, or $K$ for a single-channel depthwise filter. Thus input and output projections use $f=D$ and $f=E$, respectively. Set biases to zero except the special step biases, draw embeddings from a zero-mean normal with standard deviation $0.02$, and tie the vocabulary head to the embedding matrix. This distribution and bias convention are declared teaching choices; C1's convolution constructor otherwise uses its framework default bias initializer. “Ordinary” initialization below means this rule. Scale each new residual output projection by $1/\sqrt{L_{\mathrm{res}}}$ for the number of residual branches in the stack, following the released residual-scaling intent. Do this once, before training; do not reinitialize a loaded checkpoint.

Use a fixed tokenizer and vocabulary. Each independent document supplies input tokens and their one-position-ahead targets, with an explicitly selected document-end token. Omit targets beyond a document or into padding. For real supervised positions $\mathcal I$,

$$
\mathcal L=-\frac{1}{|\mathcal I|}\sum_{t\in\mathcal I}
\log\operatorname{softmax}(o_t)_{\mathrm{target}_t}.
$$

The softmax here is the vocabulary classifier, not the SSD kernel. Reduce total negative log likelihood and total token count across microbatches/workers before normalization; averaging differently sized microbatch means changes the objective. An empty supervised batch supplies no update.

The paper uses AdamW, gradient clipping at $1$, weight decay $0.1$, no dropout, linear warmup and cosine decay. Appendix D gives Adam moments $(0.9,0.95)$, a final learning rate of $10^{-5}$, and an improved peak five times the table's GPT-3 reference. For example the $125$ million row's reference $6\times10^{-4}$ becomes $3\times10^{-3}$ under that stated multiplier. Table 9's rounded token counts are not exact products of its rounded batch sizes. The exact warmup duration and complete original trainer configuration are not recovered. Do not call an invented value historical. The NeoX-tokenizer $300$ billion-token runs differ from GPT-2-tokenizer scaling experiments.

For a new implementation, specify AdamW epsilon, successful-update budget $U$, warmup $W<U$, peak and final rates, validation interval and grouping before running. A conditional selection procedure is to start from a compatible scale's published peak, compare lower peaks and warmup durations under the same pilot token budget, and select by held-out token loss subject to finite states and gradients. Do not automatically increase learning rate with state size. The chosen rate for group $g$ can be written

$$
\eta_g(u)=m_g
\begin{cases}
\eta_{\mathrm{peak}}(u+1)/W,&u<W,\\
\eta_{\mathrm{end}}+\dfrac{\eta_{\mathrm{peak}}-\eta_{\mathrm{end}}}{2}
\left[1+\cos\!\left(\pi\dfrac{u-W}{U-W}\right)\right],&W\leq u\leq U.
\end{cases}
$$

Here $u$ counts successful updates, $m_g$ is a recorded group multiplier, and $W=0$ means omit the first branch. A changed total budget requires a new decay schedule, not an unexplained truncation.

~~~text
Initialize model, optimizer moments, schedule, random generators and data cursor.
Before each attempted update, retain a recoverable pre-update snapshot.
Clear training sequence states at independent document starts.
Compute normalized token loss; retain state gradients across computational chunks.
Backpropagate; unscale mixed-precision gradients if applicable.
Compute the complete gradient norm with a numerically stable accumulation.
If loss, derived state, gradients, or gradient norm are nonfinite:
    discard gradients and transient caches; do not advance optimizer or schedule
    recover the same batch/cursor/random state; apply a declared recovery policy
    if no recovery is allowed, stop with failure as specified below
Clip the complete gradient norm, then form the AdamW candidate update.
Check candidate parameters, optimizer state and exp(candidate log rates).
If any check fails, follow the same rollback policy above; advance no counters.
Commit model, optimizer, successful-update counter and next data cursor together.
At scheduled validation, use fixed documents and fresh independent caches.
Sum negative log likelihood over tokens and divide by total token count.
Keep the lowest finite validation loss; break exact ties by earlier update.
At the budget or declared early-stop condition, return the best validated model.
If no candidate has valid validation, return NO_VALID_MODEL and diagnostic state.
~~~

An unrecoverable update failure returns a failure reason, the best previously validated model if one exists, and the last valid resumable checkpoint separately. With no validated model, the model result is NO_VALID_MODEL. Candidate parameter checks do not guarantee finite activations on every future batch; retain the recovery snapshot and check derived quantities during each attempted forward pass. No failed attempt consumes a schedule step or silently skips its batch.

Store parameters, architecture, tokenizer, token-boundary policy, optimizer moments, update counters, schedule, precision policy, random states and data cursor for resumption. Activation checkpoint recomputation must not mutate an external cache a second time. Training caches are local differentiable activations; decoding caches are inference state. If training deliberately detaches between long-document segments, label it truncated backpropagation and measure its lost credit-assignment horizon; it is not a harmless chunk-size choice.

Validation perplexity is the exponential of corpus-mean token loss. It is comparable only under the same tokenizer, document handling and token weighting. Downstream multiple-choice evaluation also needs fixed prompt templates, choice scoring/length normalization and evaluator revision. P1 names the evaluation harness and C1 documents version 0.4.2, but this is insufficient to reconstruct every historical task configuration. Return the task-specific metric settings rather than averaging incompatible scores.

### 6. Prefill, decoding and resource accounting

Prefill runs the prompt through every layer and returns both convolution and SSD states. A subsequent single token updates each layer's caches and produces next-token logits. For a deterministic tutorial decoder, mask any padded vocabulary rows, select the largest logit with lowest-token-index tie breaking, append the token, and stop at the declared end token or generation limit. An empty prompt requires an explicitly configured start token; otherwise reject it. Process a selected token before returning a cache said to include it. Return generated token IDs/text, stop reason, model/tokenizer identity, processed-token count and caches, with no outstanding unprocessed token hidden in the interface.

The tutorial uses a **whole-model transaction** for each consumed token. Retain the committed prefix and all layers' two cache families while computing candidates; this needs an additional cache-sized working buffer or equivalent rollback snapshot. Check real vocabulary logits before applying the intentional negative-infinity mask for padded rows.

~~~text
consume_token(token, committed_caches, processed_count):
    hidden = embedding(token)
    candidates = empty cache collection
    for each layer in order:
        mixer_output, layer_candidate = layer_step(hidden, committed_caches[layer])
        hidden = hidden + mixer_output
        check hidden and layer_candidate are finite
        store layer_candidate in candidates without mutating committed_caches
    logits = vocabulary_projection(final_normalization(hidden))
    check real logits are finite
    if any check fails:
        discard all candidates; return FAILURE and the unchanged committed prefix
    atomically commit candidates and processed_count + 1
    return SUCCESS, logits and the complete new cache collection
~~~

The caller appends a generated token to its returned prefix only after consumption succeeds, including the terminal token. On failure it retains that same pending token for retry; it must not select a different token or run it from partly advanced caches. For a two-layer failure at the second layer, both committed cache lengths remain $t$, not $(t+1,t)$. This also covers failure in final normalization or vocabulary projection. The reference prefill repeatedly uses this transaction on real prompt tokens; a failure returns the last committed prompt prefix and its next input position. A parallel prefill may stage an entire prompt chunk instead, but must commit all layers, final logits and the processed count together or roll back the entire chunk. These recovery guarantees are proposed interface behavior, not guarantees of C1's in-place cache updates.

Each cache belongs to one model version, layer and stream. Reordering requests or beam hypotheses must reorder/copy **both** cache families. Changing weights, head layout, preprocessing or stream identity invalidates cached state; rebuild it from the retained prefix. Do not carry a pre-update training cache into a model with new weights and call it exact.

For one head and chunk width $Q$, the displayed algorithm uses approximately
$O(TQ(N+P)+TPN+(T/Q)PN)$ arithmetic. It stores input/coefficient/output activations, $O(TQ)$ local masks if materialized, and $O((T/Q)PN)$ chunk states. Choosing $P=N=Q$ yields $O(TN^2)$ arithmetic and $O(TN)$ core storage. A literal recurrent backward storing every state instead uses $O(TPN)$ activation storage. A practical fused backward recomputes internal values or saves selected states; original pseudocode alone does not achieve the optimized storage bound. Dense chunk-to-chunk multiplication in Listing 1 adds $O((T/Q)^2PN)$ work.

Across heads, the fixed SSD cache has $HPN=EN$ elements per layer/request, plus convolution history of roughly $(E+2GN)K$ elements in the release. Larger $N$ increases decoding memory and per-token work linearly even when a kernel benchmark barely slows down. Full-model cost also includes input/output projections, normalization, vocabulary logits, gradients, optimizer moments/master weights, validation, and any recomputation. Attention hybrids add a length-dependent key/value cache. Theorem 6.1's printed inference expression must not replace this accounting.

## Use and adapt the method

### Match the information contract first

| Scenario | Objects, targets and changes | Boundary |
| --- | --- | --- |
| Autoregressive text | Ordered tokens become embeddings; outputs predict the next token. Persistent state summarizes the preceding prefix. | Best fit when bounded memory matters and exact arbitrary retrieval is not a requirement. |
| Multivariate sensor forecasting | Normalize channels using training-only statistics; concatenate missingness and elapsed-time features; project to $D$; replace vocabulary head by a linear prediction of the next observed vector. Use masked squared error and split by deployment time/entity. | Learned $\Delta$ is not automatically physical elapsed time. Reset at independent entities, not arbitrary compute chunks. Text weights are not automatically useful. |
| Offline sequence classification | Process the entire ordered observation; classify its final valid hidden vector with a new linear head. Cross-entropy trains the head and selected backbone parameters. | The final vector has seen the whole sequence but retains finite memory. A bidirectional redesign is outside this selected causal method; the classifier itself needs no such extension. |
| Unordered graph or exact database lookup | A serialization supplies an arbitrary order or compresses records into finite state. | No permutation invariance, geometric equivariance or exact unbounded retrieval guarantee follows. Use explicit graph relations or an external retrieval mechanism when those properties define correctness. |

For new sensor/classification heads use ordinary fan-in initialization and clear optimizer state for new parameters. Start with the existing backbone learning rate only as a comparison; select a new-head multiplier and optional brief head-only phase by validation. Unfreeze with a recorded transition schedule, monitor backbone drift and state magnitudes, and compare full training from scratch when input semantics differ. Changing sample rate requires revisiting filters, input normalization, targets and decay behavior; multiplying learned steps by a physical interval is a new model unless its discretization assumptions are established.

The following four modifications are selected because they directly affect cost, memory capacity, initialization or retrieval. Their implementation is specified; their benefit remains untested. Arbitrary replacement of every activation/normalization is not required to make these decisions. Moving the gate after RMSNorm, adding a kernel denominator, or changing normalization groups changes the function and must be treated as a separate architecture experiment.

### A. Change chunk size, length or packing without changing the operator

Changing computational $Q$ retains weights, initial states, convolution history, objective, optimizer and schedule. Recompute all local summaries at the new $Q$; do not reuse chunk summaries under a new partition. Carry the final state and the last raw convolution values through contiguous segments. In exact arithmetic, outputs and gradients are unchanged. Floating-point reduction order can change, so compare recurrent, dense-causal and chunk calculations on partial chunks and nonzero initial states before any training claim.

Packing independent samples requires segment boundaries before convolution and scan, loss exclusion across boundaries, and per-sample output lengths. The reference implementation can simply run each sample separately, then concatenate its outputs for loss reduction. This is implementable without assuming that a particular fused kernel supports the intended metadata. Increase throughput only after the batched implementation matches that reference.

A longer **training context** changes information and usually examples per update, unlike changing $Q$. Keep token-weighted loss and record the total tokens per update. Rechoose warmup and decay in successful steps/tokens; monitor long-distance validation, state norms, decay products and memory. A longer inference prefix needs no extra SSD parameters, but it can expose forgetting and numerical accumulation beyond training conditions. Do not infer length generalization from fixed cache size.

### B. Enlarge state width or split sharing groups

To expand $N$ to $N+R$ while preserving the initial function, retain old projection rows, convolution channels, decay/step/direct parameters, output projection and normalization. Add **random nonzero** input-vector projection rows and their independent convolution filters; add read-vector rows with zero weights, zero convolution bias and nonzero filters. Their SiLU output is initially zero. New state columns start at zero.

~~~text
B_extended = concatenate(B_old, B_new)
C_extended = concatenate(C_old, zeros_from_new_read_branch)
S_extended = concatenate(S_old, zero_new_columns)
Run the same recurrence and read with the extended vectors.
~~~

The new state columns generally become nonzero on the first forward pass, but contribute nothing while the new read vectors are zero. The loss can initially update the read projection because SiLU has a nonzero derivative at zero and its convolution filter is nonzero. New input-vector parameters initially receive no read-path gradient; they can learn after the read branch moves. Zeroing both branches would create a dead extension. Independent new filters/rows break permutation symmetry. No normalization across the state axis may be introduced, or old coordinates would be rescaled. If converting an active stream, rebuild its prefix to initialize new memory; a zero extension is only exact for the old output at conversion and does not reconstruct the new branch's historical state.

Retain optimizer moments for unchanged parameter slices, initialize new slices' moments to zero, and document the chosen optimizer step-counter policy; using a separate new-parameter group makes its warmup explicit. Start by limiting old-weight drift while the read branch learns, then jointly tune peak rate, new-group multiplier and duration. Monitor per-branch gradient norms, new read magnitude, old-output drift and recall versus state memory. Compare random enlarged training, converted unchanged-recipe training and equal-budget retuning. State width is not the same as number of independent decay timescales.

To split one shared $B,C$ group into several, clone its projection rows and convolution channels into each new group, preserve each head's $x,\Delta,A$ and read/write assignments, and initially **retain the old normalization grouping**. Then each head receives identical coefficients and its output is preserved. Distinct heads already have different values, decays and loss gradients, so independent group parameters can diverge; if groups and inputs are exactly symmetric, identical optimization will not break that symmetry without an explicit perturbation. Reset cloned optimizer moments as a declared new group, or copy them with a documented age policy; these are different training trajectories.

The stock module ties inner normalization group size to this grouping choice. Increasing its group count directly therefore changes RMS normalization and breaks the preservation argument. Implement coefficient sharing and normalization grouping as separate choices first; change normalization later as a separately evaluated intervention. More groups increase coefficient projection/convolution work. Changing $P$ while keeping $E$ fixed changes the number of independently decaying heads and cache layout; it is not a reshape-only conversion. Train that variant with fresh affected projections/states or explicitly distill it rather than claiming a general exact conversion.

### C. Add depth without disturbing a trained model immediately

Insert a residual mixer with the same external width. Initialize its input/filter/state parameters as above, but set only its **final output projection** to zero. Retain every old layer and its weights; allocate new caches by replaying the prefix. With finite internal activations the new block initially adds zero, so the old function is preserved. The output projection receives gradients from its nonzero normalized hidden values on the first update; its upstream mixer receives gradients after that projection becomes nonzero. Do not also zero all internal activations.

Do not apply the new total-depth initialization scale to old pretrained output projections. For a fully new deeper model, scale newly initialized residual projections using the new branch count; for insertion, control the new branch's emerging magnitude with its learning rate and warmup. Give new parameters zero moments, retain old moments, and use a shorter low-rate recovery phase only if validation supports it. Compare untouched, immediate inserted, frozen-old adaptation and joint adaptation under equal budgets. Track update-to-weight ratios, residual magnitude, step saturation and early loss spikes. Deleting a trained layer usually removes a nonzero computation; it has no corresponding identity guarantee.

### D. Add a retrieval path or form an attention hybrid

For a concrete extension of a pretrained model, insert a new pre-normalized residual attention block between existing layers. Compute per-head queries, keys and values from its current input, use causal scaled dot-product softmax over the same document prefix, concatenate outputs, and project back to $D$. Set its output projection to zero while initializing query/key/value projections normally. This preserves the initial function and gives the output projection an immediate gradient; upstream attention parameters learn after it moves. Retain old SSD weights and optimizer state, initialize new moments, and rebuild the complete prefix cache.

Choose either full-prefix attention or a fixed causal window before training. A window of $W_{\mathrm{attn}}$ tokens stores only the corresponding keys/values but cannot retrieve information outside it directly. Mask other documents and future positions before softmax; every real query includes itself, avoiding an empty row. This inserted-block proposal differs from P1's parameter-matched replacement hybrids. To reproduce that comparison, choose the complete replacement layout and train its new attention blocks; there is no general function-preserving conversion from an SSD block to attention.

Use the full-attention variant only if its growing cache fits deployment. Retune new/old parameter learning rates, warmup and training duration against both token loss and retrieval-distance strata. Attention near the input or output is not mandated; P1 tested spaced internal placements. Compare a parameter/compute-matched wider SSD, pure SSD with retuning, and the hybrid. Otherwise a gain could come from more parameters or more optimization. If introducing rotary or another position encoding, declare it and reset attention caches; the already ordered SSD representation does not make all positional choices interchangeable.

## Specific limits and candidate improvements

**One scalar decay forgets every direction of a head together.** Increasing $N$ stores more associations but does not let the same head selectively erase one direction while retaining another. Splitting heads/groups changes this tradeoff, at extra projection/state cost. The later gated delta rule is a closer answer to targeted overwrite than simply adding width. An implementable research variant replaces the write with a correction:

$$
S^-_t=a_tS_{t-1},\qquad
e_t=v_t-S^-_tk_t,\qquad
S_t=S^-_t+\beta_te_tk_t^\top,\qquad y_t=S_tq_t.
$$

Choose the following complete **fresh-training proposal**, inspired by R4 rather than a reproduction of its block. Retain baseline widths $E=HP$, one coefficient group, the outer pre-normalized residual wrapper and its learned rates/steps. From normalized input $u_t\in\mathbb R^D$, project $z_t\in\mathbb R^E$, raw value channels in $\mathbb R^E$, raw key/query channels each in $\mathbb R^N$, step logits in $\mathbb R^H$, and new write-gate logits in $\mathbb R^H$. Apply the baseline causal depthwise convolution and SiLU to raw values/keys/queries only. Reshape values to $x_{t,h}\in\mathbb R^P$; normalize each convolved key/query by $r/\max(\|r\|_2,\epsilon_k)$ with the declared reference floor $\epsilon_k=10^{-6}$. Keys and queries are shared across heads, values and decays are not.

Keep $A_h=-\exp(\theta_h)$, $\Delta_{t,h}=\operatorname{softplus}(d_{t,h}+\delta_h)$ and $a_{t,h}=\exp(\Delta_{t,h}A_h)$. Set $v_{t,h}=\Delta_{t,h}x_{t,h}$, deliberately retaining the baseline step multiplier on the value write. Set $\beta_{t,h}=\sigma(w_{\beta,h}^{\top}u_t+b_{\beta,h})$. The recurrence above uses these quantities per head. Then add the retained direct path $d_h^{\mathrm{skip}}x_{t,h}$, flatten, multiply by $\operatorname{SiLU}(z_t)$, apply the baseline inner RMSNorm over $E$ channels, project to $D$, and add the outer residual. This gate-before-normalization order differs from R4's normalization-before-gate block.

Initialize value/key/query/gate-output branches and filters with the ordinary nonzero rule, rates and steps as in §5, skip/norm scales at one, and the final projection with the stated depth scaling. Here “gate-output branch” means $z$; initialize the distinct write-gate projection $w_\beta,b_\beta$ to zero, giving $\beta=1/2$ as a proposed pilot start. Initialize all recurrent/convolution states and optimizer moments to zero; do not claim a weight-preserving conversion or reuse old caches. Gradients pass through every recurrence, normalization, step, decay and write gate. Value gradients can flow on the first update, and write-gate gradients depend on the correction and downstream read; particular data can make them zero. No inner optimizer or stop-gradient is introduced. Reuse §5's loss, successful-update schedule, failure/selection rules and §6's transaction/boundary contracts. Select peak rate, warmup and clipping under the same pilot budget while monitoring state norms, gate saturation and key/query gradients.

For an analytical example with two orthogonal unit keys, a unit-strength write can replace the value associated with the current key while retaining the other key's value when $a=1$. With correlated keys, the correction also changes their retrieved values; exact independent overwrite is not guaranteed. With key norm at most one and $0\leq\beta\leq1$, the transition's eigenvalues lie between zero and one before scalar decay, but repeated input writes can still grow the state. Monitor both norm and retrieval, not transition stability alone.

This operator no longer uses the scalar-transition SSD chunk algorithm unchanged. The sequential recurrence above costs $O(PN)$ per head/token and can train by differentiation through time, storing $O(TPN)$ states per head in a direct backward. An efficient parallel implementation needs the matrix-transition/triangular-solve algorithm described by R4, §3.3. Reject the change if equal-budget trials fail to improve conflicting-write retrieval or if training/storage cost outweighs it. For the normalized additive control, replace only $e_t=v_t-S^-_tk_t$ with $e_t=v_t$, retaining normalization, $\beta$, step scaling and the entire wrapper. Then compare unchanged-recipe and equal-budget retuned outcomes; normalization or extra tuning alone must not be credited to the correction.

**Fixed memory cannot retain arbitrary unlimited history.** A growing explicit cache or external retrieval changes the information available at prediction. P1's hybrids and R4's retrieval tests supply nearby solutions, but neither makes compressed state lossless. Test varying numbers of unrelated facts at fixed distance, then varying distance at fixed fact count. Increasing width, weakening decay and adding attention answer different failure modes.

**Numerical decay and implementation restrictions can defeat an otherwise correct derivation.** Product ratios underflow, long prefix differences cancel, and low-precision caches may discard small updates. Use local addition-only log segments, stable softplus, declared accumulation/cache precision and bounded chunk sizes; compare outputs **and gradients** with the recurrent definition before changing training hyperparameters. Higher precision increases state traffic and memory, so compare full training/decode costs. The early C1 fallback convolution does not crop its padded output like the Mamba-1 fallback, and its single-step path does not apply every optional step-limit setting. These are reasons to implement the explicit contract and pin tested execution paths, not reasons to infer a flaw in the algebra.

**Hardware and communication constraints remain concrete.** Tensor partitioning needs whole heads, coefficient groups and normalization groups assigned consistently; sum the output projections once. Changing normalization groups to avoid a collective changes the model unless the old groups already fit. Context partitioning needs boundary SSD states and convolution halos, with reverse communication of their gradients during training. Sending only the SSD state omits a dependency. Recomputing halos must not double-count their supervised loss or duplicate their parameter-gradient contribution. The full distributed schedule and its measured benefit remain outside this report; the local algorithm and boundary contract are complete.

## Remaining gaps and sources

The report supplies a complete portable method and bounded adaptations, not a bitwise historical reproduction. Original warmup duration, exact pretraining data order, all tokenizer/document preprocessing details, run-specific dimensions, optimizer exclusions beyond the inspected flags and complete evaluation task configurations remain unrecovered. Kernel and model timing claims retain their published conditions. Proposed conversions, failure policies and improvements have not been executed or shown beneficial. No additional skill was modified.

- **P1:** Dao and Gu, [supplied arXiv version 1](https://arxiv.org/abs/2405.21060v1), especially §§3–8, Figures 1–7, Listing 1, §§9–10 and Appendices B–D. Local page numbers are used throughout.
- **C1:** [Official repository at June 5, 2024 commit](https://github.com/state-spaces/mamba/tree/219f03c840d5a44e7d42e4e728134834fddccf45). Principal files: modules/mamba2.py and ssd_minimal.py; ops/triton/ssd_combined.py, ssd_state_passing.py and layernorm_gated.py; models/mixer_seq_simple.py; modules/block.py and mamba_simple.py. Inspected ranges and immutable source links are in the source record.
- **R1–R3:** RetNet, GateLoop and Gated Linear Attention primary records linked in the development section; targeted relationship checks, not full re-reviews.
- **R4:** Yang, Kautz and Hatamizadeh, [Gated Delta Networks, ICLR 2025, arXiv v3](https://arxiv.org/abs/2412.06464v3). Supplied PDF targeted reading: §§2–4, Equation 10, Tables 1–2 and Figure 1. These establish the update and comparison conditions, not an exhaustive later-literature survey.
- **R5:** Dao, [Mamba-2 algorithm explanation](https://tridao.me/blog/2024/mamba2-part3-algorithm/), targeted “The SSM Scan” and “Stability” sections. The pinned code and explicit recurrence govern implementation; the blog's discretization display is not adopted as a formula.
- **Reused project findings:** [S4](s4-2022-structured-state-spaces.md), [Linear Attention](linear-attention-2020-autoregressive-transformers.md) and [FlashAttention](flashattention-2022-io-aware-attention.md), limited to the inherited operations and comparison distinctions stated here. Their accepted bodies are unchanged.

## Review status

A document pass establishes source/implementation-guidance acceptance for that fingerprint, separately from running the model or demonstrating a benefit.
