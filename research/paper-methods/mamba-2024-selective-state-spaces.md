# Mamba: input-dependent state-space sequence models

## Conclusion and scope

Mamba lets the current input control what an expanded recurrent memory writes, retains and reads. Its selective state-space core remains affine in the preceding state, so a parallel prefix scan can evaluate it even though a single fixed convolution kernel cannot. A fused implementation avoids writing every expanded intermediate state to slow memory. The surrounding block combines short causal convolution, selective recurrence and an output gate.

The useful tradeoff is a fixed-size decoding cache and linear work in sequence length for a fixed model. The cost is compressed history, selective forgetting and substantial implementation work to obtain the published kernel efficiency. Selection is useful under the paper's language and DNA conditions, but its audio ablations show that it can hurt continuous waveform modeling. Neither the gating interpretation nor long-context benchmarks guarantee perfect retention.

The supplied source is the 36-page arXiv **2312.00752v2, May 31, 2024**, first submitted in December 2023. The stable filename uses the 2024 publication year. This report distinguishes that manuscript, official code at **219f03c840d5a44e7d42e4e728134834fddccf45, June 5, 2024**, and proposed portable choices. No model or experiment was executed.

## Method coverage

| Unit | Treatment |
| --- | --- |
| Selective state-space model | Derive the predecessor, data-dependent coefficients, actual released discretization and exact-discretization alternative. |
| Mamba block | Specify every branch, shared quantity, causal operation, residual and output. |
| Selective scan | Original recurrent and associative algorithms, boundary gradients, recomputation and memory accounting. The tutorial is not an optimized GPU kernel. |
| Training and generation | Initialization, objective, optimizer/schedule decisions, failure recovery, selection and complete caches. |
| Structural changes | State size, step-projection rank, convolution, depth, selective versus fixed dynamics, and retrieval paths with initial learning behavior. |
| Cross-domain use | Text, DNA classification, scalar forecasting and audio token generation, including real/complex alternatives. |
| Historical application suites | Preserve their conditions and consequential results. Exact inherited audio U-Net pooling/upsampling alignment, all data manifests and complete evaluator configurations are not reconstructed. A portable audio stack is supplied, not labeled a reproduction. |

A **state-space model** here is a recurrence with an internal memory. **Linear time invariance** means that the core's coefficients do not change with token position or input; it does not mean a whole deep network containing that core is linear.

## Construction and development

The [S4 report](s4-2022-structured-state-spaces.md) explains the inherited continuous-to-discrete construction. For one scalar input channel, a discretized linear system obeys

$$
h_t=\bar A h_{t-1}+\bar Bx_t,\qquad y_t=Ch_t,\qquad
K_j=C\bar A^j\bar B.
$$

With zero initial state and constant coefficients, $y_t=\sum_{j=0}^{t}K_jx_{t-j}$. A fixed convolution and the recurrence are two evaluations of the same core. S4 supplied structured state matrices and efficient kernel construction; later diagonal variants reduced that structure. Mamba retains diagonal dynamics and expands each feature channel into several state coordinates. [P1, §2, Appendix B]

There were already efficient recurrent alternatives. [Quasi-Recurrent Neural Networks](https://arxiv.org/abs/1611.01576v2) combined parallel convolution with simple recurrent pooling. [S5](https://arxiv.org/abs/2208.04933v3) used a multi-input/multi-output state and parallel scan. [H3](https://arxiv.org/abs/2212.14052v3) addressed associative recall through a gated state-space architecture and hardware-aware convolution/state passing. These primary relationship checks and P1's Appendix B prevent attributing recurrence, gating or scan itself to Mamba.

Mamba's changed operation is to generate $\Delta_t,B_t,C_t$ from the current layer's features. Its underlying diagonal $A$ stays learned but input-independent. The effective discrete transition $\exp(\Delta_t A)$ is input-dependent. Unlike applying a gate only to a block's final output, this can change how later tokens inherit earlier memory. The coefficients can be computed before the within-layer recurrence because they do not depend on that layer's preceding state. That distinction enables scan.

The wrapper also changes: Figure 3 merges a gated feed-forward-style block with a short convolution and state-space core instead of alternating separate H3 and feed-forward blocks. Thus an accuracy gain may reflect selection, wrapper, state capacity, initialization or training recipe. A later [Mamba-2 study](mamba2-2024-state-space-duality.md) restricts the state transition within each head and changes projections/normalization to exploit matrix multiplication. Its efficiency and wrapper ablations support treating these as separate choices; they do not retrospectively isolate one cause of Mamba-1's gains.

## What the diagrams establish

| Supplied location | Reading and consequence |
| --- | --- |
| Figure 1, p. 3; Algorithms 1–2, p. 6 | Every feature channel has expanded state. Selection creates token-dependent input/read vectors and steps. Discretize before updating memory; sharing across channels is not independent per-channel projection. |
| Figure 2, p. 6 | Selective copying varies spacing; a fixed delay shortcut no longer solves it. The induction example tests one specific associative pattern, not all long-context reasoning. |
| Figure 3, p. 8 | Main branch: projection, causal convolution, SiLU, state-space transformation. Separate branch: projection and SiLU; multiply before final projection. Residual/normalization must be added from the surrounding model definition. |
| Tables 1–2 and Figure 4, p. 11; Table 11, p. 29 | Synthetic accuracy and language scaling are different evidence. Induction tests include out-of-memory conditions; language plots use log perplexity/FLOP axes and missing long-context baselines. |
| Figure 5, p. 13; Figure 6, p. 14; Table 13, p. 34 | HG38 next-token pretraining and five-great-apes segment classification use different loss participants. Longer-context fine-tuning is more expensive; its accuracy is not monotone at every length. |
| Figures 7 and 10, pp. 14 and 35; Tables 4–5, p. 15 | YouTubeMix piano likelihood and SC09 spoken-digit generation are separate audio tasks using an inherited multiscale backbone. The piano ablation changes training conditions; the speech study compares likelihood with generated-sample metrics. |
| Figure 8, p. 15; Table 15, p. 36 | Core-operation timing is not full-update timing. Decode throughput benefits from feasible batch size. Training memory is comparable in the tested setup, not lower in every row. |
| Tables 6–10, pp. 16–17 | Wrapper, selective coefficients, state size and step rank have different interventions. More state is not free just because parameter growth is small. |
| Figure 9, p. 31 | Left: interleaved MLP/attention variants. Right: recipe and H3 changes. The caption is unfinished and the first textual panel reference is wrong; use the visible legends. |

## Evidence and possible causes

The strongest direct evidence for selection is P1's controlled inner-layer comparisons. In the approximately $350$ million parameter language study, the Mamba wrapper with real fixed dynamics gives perplexity $10.56$ and with selective dynamics $8.69$; H3 similarly changes from $10.34$ to $8.95$. Table 7 gives $10.93$ with none of $\Delta,B,C$ selective, $9.81$ with only $\Delta$, and $8.71$ with all three. This supports their joint usefulness in that setup. It does not prove that the exact zero-order-hold gate theorem is the cause, or that every component's best hyperparameters were independently retuned.

Table 10 is particularly actionable: increasing selective state width from $1$ to $16$ changes perplexity from $9.73$ to $8.71$, whereas fixed input/read coefficients change from $9.88$ to $9.81$. Memory capacity interacts with how it is written/read. The final two selective rows have $369.1$ and $371.5$ million parameters at state widths $8$ and $16$. Parameter growth alone does not describe expanded activation/cache traffic; budget those costs from the tensor dimensions below. Table 9's step-rank gains are more modest and not strictly monotone.

Figure 9's right panel shows that an improved recipe already closes a large part of a baseline gap. Its changes include higher peak learning rate, normalization and Adam settings. Table 3 compares $300$ billion-token language models; Mamba-$2.8$B reports Pile perplexity $6.22$ and mean task accuracy $63.3$, versus Pythia-$2.8$B at $6.73$ and $59.1$, using the same NeoX tokenizer and context length $2048$. These are complete-model comparisons, not selection-only ablations. Scaling experiments instead use the GPT-2 tokenizer and smaller token budgets. [P1, §§4.2, E.2]

Synthetic induction generalizes from length $256$ to $2^{20}$ in the reported task, but the vocabulary is $16$, model widths differ, training durations differ, and learning rates were selected per model. A small set of associations over a long gap does not establish storage of arbitrarily many distinct facts. Separate distance, number of facts, conflicting writes and distractor content when diagnosing a new application.

DNA pretraining predicts the next nucleotide on the human-genome HG38 dataset. Its length-scaling study holds tokens per update and nominal total tokens fixed, while data windows and length warmup change. The downstream task classifies randomly sampled contiguous segments among five great apes: human, chimpanzee, gorilla, orangutan and bonobo. These are fine-tuning results from models pretrained at the same context length; random guessing is $20\%$. Classification holds examples per update fixed, so longer examples increase its cost. At length $2^{20}$, the $1.4$M Mamba classifier gives $71.67\%$ against HyenaDNA's $54.87\%$, but at $2^{14}$ it gives $27.66\%$ against $41.17\%$. This is species identification in that constructed task, not a monotonicity theorem or a generic genome-analysis guarantee. [P1, §4.3, Figure 6, Table 13, Appendix E.3]

Audio provides a counterexample to a universal selection rule under specific conditions. **YouTubeMix** contains four hours of solo piano sampled at $16$ kHz. Its autoregressive next-sample objective is reported in bits per byte, with lower values better. Figure 10 shows that removing selectivity can improve that loss, especially in outer layers. It is a modified ablation, not Figure 7's exact length-scaling run: approximately $6$M rather than $3.5$M parameters, shorter context range, peak learning rate $0.001$ rather than $0.002$, and $100{,}000$ rather than $200{,}000$ updates. The authors propose that smooth uniformly sampled signals favor fixed dynamics. That is a plausible mechanism; frequency representation, optimization and the surrounding U-Net remain interacting explanations. [P1, §4.4.1, Appendix E.4.1]

**SC09** instead tests unconditional generation of one-second, $16$ kHz spoken-digit clips, from “zero” through “nine.” Table 4 compares a $6.1$M and a $24.3$M Mamba: negative log likelihood worsens from $1.852$ to $1.860$, while Fréchet inception distance, a generated-sample fidelity metric with lower values better, improves from $0.94$ to $0.67$. Appendix E.4.2 reports overfitting of the larger model's likelihood. This is a speech-model scaling and metric comparison, separate from the piano selectivity ablation. Select checkpoints for the actual output criterion. [P1, §4.4.2, Table 4]

Figure 8's scan benchmark uses A100 80 GB PCIe, batch $1$, feature width $1024$, state width $16$ and bfloat16 inputs; it excludes surrounding projections. Generation uses prompt length $2048$, $128$ generated tokens, varying batch size and a standard Transformer implementation; its $6.9$B Mamba timing model is untrained. The reported throughput advantage is not a same-quality, same-batch latency guarantee. Table 15's $125$M training comparison includes $4.8$ versus $4.6$ GB at batch $1$, and $38.2$ versus $34.5$ GB at batch $32$. Recompute full costs for the target workload.

## Implement the method

### 1. Choose a complete block

Let batch size be $B_{\mathrm{batch}}$, token count $T$, model width $D$, expansion factor $e$, inner width $E=eD$, state width $N$, causal filter width $K$, and step-projection rank $R$. Require positive integer dimensions. The reference is real-valued, uses no separate feed-forward sublayer, and uses pre-normalized residual blocks with final root-mean-square normalization:

$$
\operatorname{RMSNorm}(u)_j=\gamma_j
\frac{u_j}{\sqrt{D^{-1}\sum_k u_k^2+\epsilon}},
\qquad \epsilon=10^{-5}.
$$

Normalize within each token, not across time or batch. Scales start at one. The reference follows the paper's improved language recipe and the released simple mixer: **no additional normalization inside that mixer**. P1 mentions an optional inner LayerNorm; adding it is a different variant. Mamba-2's inner normalization must not be silently imported.

For normalized token $u_t\in\mathbb R^D$, project

$$
r_t=W_xu_t,\qquad z_t=W_zu_t,\qquad r_t,z_t\in\mathbb R^E.
$$

Use a depthwise causal convolution, one filter per channel:

$$
x_{t,j}=\operatorname{SiLU}\!\left(b_j^{\mathrm{conv}}+
\sum_{k=0}^{K-1}w_{j,k}r_{t-k,j}\right),\qquad
\operatorname{SiLU}(s)=s\,\sigma(s).
$$

Index $k=0$ means the current token; missing past values are zero. Framework kernels may store the reversed order. Only $r$ is convolved. From $x_t$, a bias-free projection produces $\rho_t\in\mathbb R^R$, $B_t\in\mathbb R^N$ and $C_t\in\mathbb R^N$. The latter two are shared across all $E$ channels. Compute

$$
\begin{aligned}
\Delta_{t,j}&=\operatorname{softplus}((W_\Delta\rho_t)_j+\delta_j),\\
A_{j,n}&=-\exp(\theta_{j,n}),&
a_{t,j,n}&=\exp(\Delta_{t,j}A_{j,n}),\\
v_{t,j,n}&=\Delta_{t,j}B_{t,n}x_{t,j},&
h_{t,j,n}&=a_{t,j,n}h_{t-1,j,n}+v_{t,j,n}.
\end{aligned}
$$

Here $h_t\in\mathbb R^{E\times N}$ is activation memory, not a learned parameter. Read **after** writing the current token:

$$
y_{t,j}=\sum_n C_{t,n}h_{t,j,n}+d_j^{\mathrm{skip}}x_{t,j},
\qquad
u_t^{\mathrm{out}}=u_t^{\mathrm{raw}}+
W_o\left(y_t\odot\operatorname{SiLU}(z_t)\right).
$$

The output gate bypasses convolution and selection projection. Apply final RMSNorm after the stack, then a vocabulary projection for next-token logits. The direct path is inside the output gate, whereas the outer residual bypasses the whole mixer. Learned token embeddings and a tied output matrix form the chosen language model. There is no required positional embedding: recurrence supplies order, without guaranteeing arbitrary length extrapolation. [C1, mamba_simple.py; mixer_seq_simple.py; block.py]

### 2. Reconcile discretization before implementing gates

The above **released input update** uses $\bar B_{t,j,n}=\Delta_{t,j}B_{t,n}$. Exact zero-order hold for a constant input over the interval instead gives

$$
\bar B^{\mathrm{ZOH}}_{t,j,n}
=\frac{\operatorname{expm1}(\Delta_{t,j}A_{j,n})}{A_{j,n}}B_{t,n}.
$$

For $A=-1$, $B=1$ and $\Delta=\operatorname{softplus}(s)$, exact discretization yields $a=1-\sigma(s)$ and $\bar B=\sigma(s)$, producing P1's convex gated update. The release yields $\bar B=\operatorname{softplus}(s)$ instead. At $s=0$, these input factors are $1/2$ and $\log2$. The theorem is not an equality for the released code.

This matters for boundary reset and scale. Sending $\Delta$ toward infinity suppresses the previous state but makes the released input write arbitrarily large. A small step only approximately preserves memory; finite precision and repeated decay still matter. Use explicit resets for independent sequences, not infinite learned steps. Even skipping the recurrent write does not erase the current token's direct path, outer residual, convolution history or effect on subsequent layers.

Changing to exact discretization is an implementable alternative: replace only the input factor, preserve all other branch definitions, and differentiate the new factor with respect to both $\Delta$ and $A$. For small $z=\Delta A$, compute it as $\Delta\,\operatorname{expm1}(z)/z$, with the series $1+z/2+z^2/6$ for the ratio near zero and limit one at zero; choose the switching tolerance for the working precision. This is not a function-preserving checkpoint conversion. Retain weights only as a warm start, reset optimizer moments for a declared new optimization run, rebuild all caches and retune peak rate/warmup against an unchanged-recipe baseline. Monitor write/state scales, loss and long-distance gradients. The source establishes a mathematical difference, not an empirical advantage for either new configuration.

### 3. Build a recurrent reference, then parallelize it

~~~text
layer_step(raw_hidden, old_state, old_raw_history):
    u = tokenwise_RMSNorm(raw_hidden)
    r, z = input projections of u
    window = old raw history followed by r
    x = SiLU(depthwise causal filter(window) + convolution bias)
    rho, B, C = split(selection_projection(x))
    Delta = stable_softplus(step_projection(rho) + step_bias)
    A = -exp(log_rates)
    decay = exp(Delta[:,None] * A)
    if discretization == released: gain = broadcast(Delta[:,None],shape(A))
    else: gain = expm1(Delta[:,None]*A)/A    # exact zero-order hold; continuous limit Delta if A=0
    write = gain * x[:,None] * B[None,:]
    check coefficients, products and inputs are finite
    candidate_state = decay * old_state + write
    y = sum_over_state(candidate_state * C[None,:]) + skip * x
    result = raw_hidden + output_projection(y * SiLU(z))
    check candidate_state and result are finite
    return result, candidate_state, the last K-1 raw inputs
~~~

Use zero state/history at independent sequence starts. Process only real positions; padding must neither shift the convolution history nor decay the state. Reject nonfinite derived quantities before use/commit, including exponentiated rates. Float32 parameters for rate/step calculations and float32 state accumulation are the portable reference; C1's allocated inference cache can instead inherit model precision. Precision changes require explicit comparison.

For a fixed layer, projections and causal convolution can be computed over the whole sequence. Each state coordinate then has an affine map $h\mapsto ah+v$. Consecutive intervals compose as

$$
(a_R,v_R)\circ(a_L,v_L)
=(a_R\odot a_L,\ a_R\odot v_L+v_R).
$$

The operation is associative in exact arithmetic, not commutative. Its identity is $(1,0)$. An inclusive prefix applied to the incoming state gives every current state:

~~~text
for each contiguous real segment, splitting packed rows at every document boundary:
    if new document: incoming_state=0; raw_history=zeros(K-1,inner_width)
    else: incoming_state,raw_history=previous_segment_end
    project the segment inputs; apply the causal convolution seeded with this raw_history
    derive decay[t],write[t],C[t],skip*x[t] and SiLU(z[t]) as in layer_step
    for each channel and state coordinate:
        pairs[t]=(decay[t],write[t])
        compose(earlier,later)=(later.a*earlier.a,later.a*earlier.w+later.w)
        prefix=inclusive_ordered_scan(pairs,compose)
        state[t]=prefix[t].a*incoming_state+prefix[t].w
    y[t]=sum_state(C[t]*state[t])+skip*x[t]; output[t]=raw_hidden[t]+out(y[t]*SiLU(z[t]))
    previous_segment_end=state[last],last(raw_history++raw_projected_inputs,K-1)
return outputs over real tokens and the final segment state/history
~~~

A work-efficient tree scan can form summaries in an upward pass and exclusive prefixes in a downward pass; compose each token with its exclusive prefix for the inclusive result. Never reverse the left/right order. For bounded fast memory, split into tiles: compute each tile summary, scan tile summaries, then evaluate local prefixes with the tile's incoming state. Carry raw convolution history across contiguous tiles too. Computational tiles are not independent documents.

The hardware contribution is to fuse discretization, scan and read so that the expanded per-token states live in fast local memory; save boundary summaries and recompute internal states during backward. A plain implementation that materializes every $(a,v,h)$ still has the same mathematics but not the claimed memory traffic. Preserve recomputation inputs and random choices, and do not let recomputation advance external caches.

### 4. Preserve the complete gradient path

Differentiate through all coefficient projections, convolution, decay, write, output gate and residual paths. The coefficients are data-dependent activations. Do not detach them or treat them as optimizer parameters.

For one channel, use a bar for a loss gradient, and let $R$ contain the gradient reaching the current state from later time steps. Given read gradient $\bar y_t$, reverse the core as

$$
\begin{aligned}
\bar C_{t,n}&\mathrel{+}=\bar y_t h_{t,n},&
R_n&\leftarrow R_n+\bar y_t C_{t,n},\\
\bar v_{t,n}&=R_n,&
\bar a_{t,n}&=R_n h_{t-1,n},&
R_n^{\mathrm{previous}}&=a_{t,n}R_n.
\end{aligned}
$$

Sum shared $B,C$ gradients across channels. Chain $\bar a$ through the exponential and $\Delta A$, and $\bar v$ through $\Delta Bx$; step gradients receive **both** contributions. Add direct-path and gate gradients, then accumulate every path back into $x$ and the input. If a returned final state affects later loss, initialize its reverse gradient from that loss, not zero.

The inspected C1 selective-scan interface has no initial-state argument and explicitly ignores the gradient of its returned last state. It is suitable for its supported whole-sequence path and inference use, but cannot be treated as a generic differentiable chunk interface. A reference recurrence with autograd through passed states, or the tile algorithm with explicit boundary gradients, supplies the intended full-sequence derivative. The portable training reference keeps all connected chunks of a training sequence within one effective optimizer update. It carries neither their graph nor an old-weight activation cache across that update. Streaming with deliberate detachment is a separate truncated-backpropagation approximation, not the same full-sequence derivative.

A scalar analytical check catches update-order and padding errors. With decay $1/2$, writes $(2,4)$, read coefficient one and initial state zero, the states/reads are $(2,5)$. A padded zero token would incorrectly turn the final state into $2.5$ unless masked as an identity operation. A new independent sequence whose first write is $4$ must yield $4$, not $5$. With a two-tap all-one filter, raw values $3$ from the previous sample and $7$ from the new sample would produce $10$ before SiLU unless convolution history is also cleared. These are analytical traces, not executed tests.

### 5. Initialize and train a complete model

C1 defaults are $e=2$, $N=16$, $K=4$ and $R=\lceil D/16\rceil$. These are starts, not defining constants. Initialize $\theta_{j,n}=\log(n+1)$ for zero-based $n$, so $A_{j,n}=-(n+1)$. P1 Table 8's random-initialization row prints a positive exponential; do not copy it into this negative-rate parameterization without resolving the sign convention.

C1 draws reference steps log-uniformly over $[0.001,0.1]$, then initializes

$$
\delta_j=\Delta_j^{(0)}+
\log\!\left(-\operatorname{expm1}(-\Delta_j^{(0)})\right).
$$

P1 §3.6 writes a uniform distribution instead. The tutorial chooses the inspected **log-uniform release convention** and records that difference. The initial step equals the reference only at zero projected logit. Initialize $W_\Delta$ uniformly over $[-1/\sqrt R,1/\sqrt R]$ and retain the special bias; a generic zero-bias pass would destroy it.

For other linear/filter weights choose $w\sim\mathcal U(-1/\sqrt f,1/\sqrt f)$, where fan-in $f$ is the linear input width or $K$ for a depthwise filter. Set convolution bias to zero as a portable choice, rather than inheriting an unspecified framework default. Set skip and norm scales to one; initialize token embeddings with normal standard deviation $0.02$ and tie the output head. Scale each freshly initialized residual output projection by $1/\sqrt L$ for $L$ residual blocks. Never rescale old pretrained projections merely because new layers are inserted.

Use a fixed tokenizer, explicit document-end/start conventions and shifted targets. Exclude padding and cross-document targets. For real supervised positions $\mathcal I$,

$$
\mathcal L=-\frac{1}{|\mathcal I|}
\sum_{t\in\mathcal I}\log\operatorname{softmax}(o_t)_{q_{t+1}}.
$$

Here the softmax is the output classifier, not the selective recurrence. Sum negative log likelihood and token counts across microbatches/workers before dividing; averaging unequal microbatch means changes the objective. Do not update on an empty supervised batch.

The improved language recipe uses AdamW with moments $(0.9,0.95)$, weight decay $0.1$, clipping at $1$, no dropout, linear warmup and cosine decay to $10^{-5}$. Its peak is five times the GPT-3 reference in Table 12; for the $350$M row this is $1.5\times10^{-3}$. The exact language warmup duration and full historical trainer are not recovered. DNA/audio settings specify their own warmups; do not fill the language gap by copying them.

For the portable optimizer, exclude rate logs, skip weights, normalization scales and all biases from decay; C1 specifically marks rate logs and skips, and the broader exclusions are declared teaching choices. Set Adam epsilon explicitly, for example $10^{-8}$ for this reference. Use a successful-update budget $U\geq2$, warmup length $0\leq W<U$, group multipliers $m_g$, peak/end rates and validation intervals fixed before a run. For update index $u=0,\ldots,U-1$, define

$$
\eta_g(u)=m_g
\begin{cases}
\eta_{\mathrm{peak}}(u+1)/W,&u<W,\\
\eta_{\mathrm{end}}+\dfrac{\eta_{\mathrm{peak}}-\eta_{\mathrm{end}}}{2}
\left[1+\cos(\pi r_u)\right],&u\geq W,
\end{cases}
\quad
r_u=\frac{u-W}{U-1-W}.
$$

When $W=0$, omit the warmup branch. If only one decay update remains, define its rate as $\eta_{\mathrm{end}}$ instead of dividing by zero. This chosen endpoint convention is explicit, not a recovered historical scheduler. Start pilot candidates from a compatible published scale, compare lower peaks and different warmup durations with equal tokens, and select held-out loss among finite runs. Adjust total duration and decay together when the budget changes.

~~~text
Initialize weights, optimizer moments, random generators and data cursor.
For each attempted update:
    retain a recoverable pre-update snapshot and the current batch identity
    clear sequence states at true independent boundaries
    compute globally token-normalized loss, retaining all intended state gradients
    backpropagate; unscale mixed-precision gradients if used
    check loss, derived forward states, gradients and stable global gradient norm
    on failure: discard attempt, restore snapshot/cursor/random state
        retry the same batch under a declared recovery policy, or stop with FAILURE
    clip gradients; form candidate AdamW parameters and optimizer moments
    check candidate parameters, moments and exponentiated rates
    on failure: use the same rollback; advance no schedule or data counter
    commit parameters, moments, successful-update counter and data cursor together
At each scheduled validation, reset independent states and use fixed held-out data.
Select the lowest finite corpus token loss; exact ties choose the earlier update.
Return the selected model with configuration and validation criterion.
If none has valid validation, return NO_VALID_MODEL and diagnostic state.
~~~

An early numerical stop returns a failure status, any previously validated best model, and the last resumable checkpoint separately. A finite parameter vector does not ensure finite future activations; keep forward checks. Save optimizer moments, rate schedule, tokenization, boundary/masking policy, architecture, precision, random states and data position, including dynamic loss-scaler state when enabled. A failed scaled attempt restores that state; an explicitly declared retry may then lower the scale without advancing the optimizer/schedule counter. A model selected for deployment and the checkpoint used to resume training can differ.

Validation perplexity is $\exp(\text{mean token loss})$. Compare it only with the same vocabulary, tokenizer, masking and weighting. P1's task suite uses raw accuracy for LAMBADA, PIQA, ARC-easy and WinoGrande, and length-normalized choice scoring for HellaSwag and ARC-challenge. Exact prompts, normalization unit and evaluator artifacts remain needed for a faithful benchmark reproduction; the report does not invent them.

### 6. Decode and account for all state

Use a whole-model transaction per consumed token. Each layer returns candidate state/history without mutating persistent caches. After the final normalization and all real vocabulary logits are finite, commit **all** layers and the processed-token count together. A failure in layer two must leave both layers at prefix length $t$, rather than cache lengths $(t+1,t)$. Retrying uses the same pending token and the same committed prefix. An extra cache-sized candidate buffer or rollback snapshot is part of the cost.

Reference prompt prefill applies that rule to each real token. A parallel prefill implementation may stage a full chunk, but must roll back all layers and the cursor together on failure. Mask padded vocabulary rows only after checking real logits. The deterministic reference chooses the largest logit with lowest-token-index tie breaking; a sampling variant must save its random state. Consume each chosen token before returning a cache said to include it, including the terminal token. Stop at the end token or declared generation limit; an empty prompt requires a configured start token. Return token IDs/text, stop reason, processed count, model/tokenizer identity and both cache families. On failure, return only the committed prefix, plus the pending input position for retry.

Caches belong to one layer, stream and weight version. Reorder/copy both families for request or beam reordering. Changed weights or preprocessing invalidate caches; replay the prefix. Training activation states and inference caches have different gradient ownership. Never reuse an old-weight cache after an optimizer update and call it exact.

Per layer/request, recurrent state has $EN$ elements and minimal convolution history has $E(K-1)$; C1 stores $EK$ for its update convention. Scan arithmetic is $O(B_{\mathrm{batch}}TEN)$. Ordinary projections add approximately $O(B_{\mathrm{batch}}T(DE+ER+EN))$, and convolution adds $O(B_{\mathrm{batch}}TEK)$. A direct backward storing every state uses $O(B_{\mathrm{batch}}TEN)$ activation memory. Fused recomputation can instead retain input/coefficient activations and tile boundaries, roughly $O(B_{\mathrm{batch}}T(E+R+N)+B_{\mathrm{batch}}(T/Q)EN)$ for tile size $Q$, plus model-wrapper storage.

Include parameters, gradients, optimizer moments/master copies, residual activations, vocabulary logits, validation and rollback buffers. Larger $N$ increases state/cache traffic even if parameter growth is small. Kernel fusion, backward recomputation and hardware occupancy determine real throughput. A tree scan's lower dependency depth does not by itself establish a whole-model speedup.

## Use and adapt the method

### Match objects, information and outputs

| Scenario | Concrete mapping | Necessary boundary |
| --- | --- | --- |
| Causal language | Tokens to embeddings; hidden vectors to next-token logits; fixed memory summarizes the prefix. | Require a compatible tokenizer/checkpoint. Long distance and many associations are different demands. |
| DNA classification | Explicit nucleotide/unknown alphabet; causal stack; linear classifier on the last valid hidden vector; cross-entropy averaged over sequences. | Split by the deployment unit and avoid overlapping train/test windows. This is not gene-function prediction or strand invariance. |
| Sensor forecasting | Training-only channel normalization, missingness indicators and elapsed-time features; linear input projection; predict the next vector with a linear output head and masked squared error. | Learned $\Delta$ is not elapsed physical time. Split by entity/time and reset independent entities. Do not automatically transfer text weights. |
| Quantized audio | Map bounded scalar samples to a fixed discrete codebook, embed, predict the next code, sample and decode to waveform. | A plain causal stack is implementable but does not reproduce P1's multiscale audio U-Net. Sample rate and quantization define the task. |
| Unordered sets, exact database lookup or geometric equivariance | Serializing items supplies an order and compresses their history. | The required invariance or exact unlimited retrieval does not follow. Supply explicit structural operations or retrieval when correctness requires them. |

New input/output projections use the stated ordinary initialization and zero optimizer moments; retain compatible backbone weights only with a declared adaptation plan. Compare a new-head-only warmup followed by joint training against immediate joint training. Select new/old learning-rate multipliers by validation while tracking backbone drift. Full retraining is a meaningful control when input semantics change.

For a concrete **proposed sensor variant**, use $F$ channels on a fixed grid with interval $\tau>0$ in recorded physical time units. Predict the next grid vector, not a target at an unknown future event time. Estimate each channel's mean $\mu_f$ and population standard deviation from its observed training values only. If a channel has no training observations, remove it before fixing the input/output schema and record that no forecast is returned for it. Use scale $s_f$ equal to its standard deviation, or one physical unit if that deviation is zero. Freeze these statistics for validation and deployment.

Let $m_{t,f}$ indicate a finite observed value. Assign its normalized input $(v_{t,f}-\mu_f)/s_f$ only when observed; assign zero directly when missing, before any projection. Never multiply a nonfinite sentinel by a zero mask. Add the mask and $\log(1+a_{t,f}/\tau)$, where $a_{t,f}$ is time since the most recent observation at or before the current grid point. An observed value sets this age to zero; before a channel's first observation, use time since sequence start. All features therefore use available history only. Concatenate these three vectors, apply a learned $D\times3F$ projection, run the causal stack and final normalization, and apply a learned $F\times D$ head to obtain normalized next-step predictions $\hat z_{t+1,f}$. Initialize these projections ordinarily, set their biases to zero and give them zero optimizer moments.

The target set $\mathcal O$ contains observed next-grid components within the same sequence, excluding padding and cross-boundary targets. Construct normalized targets only at those indices. Across the entire effective update, including workers and microbatches, use

$$
\mathcal L_{\mathrm{sensor}}
=\frac{\sum_{(t,f)\in\mathcal O}
\left(\hat z_{t+1,f}-\frac{v_{t+1,f}-\mu_f}{s_f}\right)^2}
{|\mathcal O|}.
$$

Aggregate numerator and participant count before division. If the entire update has no observed target, skip backward and the optimizer/schedule step, record the reason and advance past that unusable training batch; discard its activation graph. This is an explicit empty-data rule, not numerical-failure recovery. Use independent training windows with connected chunks confined to one update, and the earlier finite checks, rollback and checkpoint rules. Select the lowest finite held-out loss under the same observed-component weighting, with earlier-update tie breaking and the same no-valid-model return. Report physical-unit errors separately when channels have different units.

At inference, return $\hat v_{t+1,f}=\mu_f+s_f\hat z_{t+1,f}$ for each retained channel, including currently missing channels, together with forecast time, channel order, units, normalization statistics, missing-input policy and model identity. Commit recurrent/convolution state, observation-age state and time cursor together only after all outputs and inverse transforms are finite. Do not insert an unobserved forecast as a new observation; this recipe forecasts one step from actual history. Reset all three state families for a new entity.

Two analytical checks expose common errors. A missing value with $\mu_f=10$ and $s_f=2$ becomes normalized input zero with mask zero; it never enters arithmetic as a nonfinite value. If one target time contributes squared error $1$ and another contributes $4$ and $9$, the loss is $14/3$, not the mean of the two per-time means, $15/4$. A normalized prediction of $1.5$ in the first channel returns $13$ physical units. These choices complete the adaptation; the Mamba paper did not test this sensor recipe.

For a concrete proposed audio codec, clip a normalized sample $s\in[-1,1]$, set $\mu=255$, and use

$$
f(s)=\operatorname{sign}(s)\frac{\log(1+\mu|s|)}{\log(1+\mu)},\qquad
q=\operatorname{clip}\!\left(\left\lfloor\frac{f(s)+1}{2}\,255+\frac12\right\rfloor,0,255\right).
$$

Decode with $a=2q/255-1$ and $\hat s=\operatorname{sign}(a)((1+\mu)^{|a|}-1)/\mu$. Fix this rounding convention in training and use; P1 only specifies eight-bit mu-law, not this exact historical codec. Train shifted code cross-entropy with the baseline stack; sample from the full $256$-class softmax at declared temperature, consume each sampled code and stop at the required duration. Return sample rate and clipping/codec metadata. Mean natural-log loss divided by $\log2$ gives bits per coded byte. Likelihood, perceptual sample quality and task accuracy require separate validation criteria.

### A. Change state width or step-projection rank

To enlarge $N$ by $M$, retain old rate columns, all old projection rows and the wrapper. Add independent nonzero $B$ projection rows with ordinary initialization; set the new $C$ rows to zero. Initialize added rates at negative values using continued indices $-(N+1),\ldots,-(N+M)$, with log parameters as above. State columns start at zero. Initially the new columns are written but not read, so the old output is preserved. New read rows receive gradients from their nonzero states; new write/rate parameters learn after the read rows move. Zeroing both write and read branches creates a dead extension. Do not normalize over the expanded state axis.

To increase $R$, retain the old rows producing $\rho$ and old columns of $W_\Delta$. Add nonzero random rows to the first projection and zero columns to the second. Then $\Delta$ is initially unchanged; the new second-projection columns can learn immediately, while the new first-projection rows receive gradients after those columns move. Do not rescale old weights using the new rank's initialization rule.

For either conversion, retain old optimizer slices, initialize new slices' moments to zero, and explicitly choose the new parameters' optimizer age and warmup. Separate parameter blocks permit separate ages; a concatenated tensor with one shared step counter does not automatically do so. Rebuild caches after conversion. Compare immediate function agreement, unchanged-recipe recovery and equal-budget retuning. Monitor new read magnitudes, state norms, step saturation, per-group gradients and retrieval. More state coordinates add memory/timescales; more step rank adds flexibility in controlling existing coordinates. Neither is a substitute for the other.

### B. Change context, filter width or depth

Changing only computational tile size retains weights, gradients, objective and schedule; compare recurrent and scanned outputs/gradients with nonzero incoming states and partial tiles. Longer training context changes information and usually examples per update. Keep token-weighted loss, record tokens per successful update, and redesign warmup/decay in that unit. For sequence classification, preserve example weighting instead; equal token counts would change its sample budget.

To lengthen a pretrained causal filter from $K$ to $K+M$, retain each coefficient by its **lag**, add zero weights at the newly available older lags, and preserve bias. Rebuild history by replaying the prefix. The initial function is unchanged; new lag weights can receive gradients from older raw inputs immediately. Zero-padding the wrong end of a framework kernel changes current-token alignment. A shorter filter drops nonzero contributions and has no general preservation guarantee. Tune peak rate/warmup if longer filters change activation or gradient scales after learning begins.

To insert depth, retain every old layer and scale. Initialize a new full block normally, except set its output projection to zero. Its outer residual initially passes the input unchanged. The output projection learns from nonzero gated internal values on the first update; upstream new parameters learn after it moves. Give new parameters zero moments, retain old moments and rebuild all caches. Use a new-group warmup and measure residual magnitude, state norms and old-output drift. For training an entirely new deeper stack, use the new residual-count scaling; do not apply it retroactively to old weights. Compare untouched, inserted unchanged-recipe and equal-budget retuned models. Deleting layers generally removes learned information.

### C. Reduce selectivity or introduce oscillatory memory

P1's audio result motivates a concrete **fresh-training** fixed-dynamics variant. In selected layers replace token-dependent $B_t,C_t$ by learned constants $B_{j,n},C_{j,n}$ and use $\Delta_j=\operatorname{softplus}(\delta_j)$ without the step projection. Keep the same causal convolution, direct path, output gate, residual and loss. Initialize constant input/read vectors independently from zero-mean normals with standard deviation $1/\sqrt N$, rates/steps as before, and all optimizer moments at zero. There is no exact conversion from arbitrary input-dependent coefficients to constants; warm-starting shared wrapper weights is only a proposal.

The core is now fixed and admits convolution, but the surrounding network remains nonlinear. Its ordinary parameters receive gradients through every state/read; eliminating coefficient projections reduces their learning paths rather than freezing the rest. Compare all-selective, fixed outer layers and all-fixed layers under matched state size and tuning budget. Inspect short-time fidelity, longer dependencies, learned decay and validation loss. P1's multiscale evidence does not prescribe a universal layer boundary in a different backbone.

For an explicit complex-memory alternative, represent conjugate pairs using $N$ complex coordinates. Set

$$
A_{j,n}=-\exp(\theta_{j,n})+i\omega_{j,n},
\qquad
h_{t,j,n}=e^{\Delta_{t,j}A_{j,n}}h_{t-1,j,n}
+\Delta_{t,j}B_{t,n}x_{t,j},
\qquad
y_{t,j}=2\operatorname{Re}\sum_n C_{t,n}h_{t,j,n}+d_j^{\mathrm{skip}}x_{t,j}.
$$

Initialize $\theta=\log(1/2)$ and $\omega_n=n$ as a S4D-Lin-inspired start. Selective $B,C$ projections output separate real and imaginary parts; initialize their weights with independent ordinary real weights scaled by $1/\sqrt2$. For the fixed variant, use independent real/imaginary normal components with standard deviation $1/\sqrt{2N}$. Keep steps, input features, direct path, gate and output real. This read uses a row coefficient $C$, with no extra conjugation; the doubled real part accounts for the omitted conjugate partners, as in C1's reference. Train real and imaginary parameters through a real scalar loss.

This is a fully specified portable variant, not a claim of exact audio-checkpoint recovery. Start fresh, account for doubled real state storage and complex arithmetic, and compare against an equal-real-state-budget real model. Tune frequency/decay initialization, peak rate and warmup together; inspect oscillation frequency relative to sample rate, state magnitudes and long-window loss. Stable negative real parts do not bound all input-driven states or the full neural network.

## Specific limits and candidate improvements

**Retention couples forgetting and writing.** A channel's single $\Delta$ changes decay of every state coordinate and the write amplitude together. Different $A_{j,n}$ supply different timescales, but cannot make arbitrary key-specific corrections. Expanding $N$ or rank changes capacity/control without eliminating interference. The exact-discretization alternative above bounds the input factor for fixed negative $A$, but does not make memory lossless or independently address overwrite.

**Fixed memory loses information under load.** A concrete retrieval extension inserts a pre-normalized residual causal-attention block between existing Mamba blocks. Project queries, keys and values, compute per-head softmax of $q_t^\top k_s/\sqrt d$ over permitted $s\leq t$, combine values, concatenate heads and project to $D$. Initialize new query/key/value weights ordinarily and the output projection to zero; retain old weights/moments, initialize new moments, and use the same staged whole-token cache commit. Initially the old function is preserved; the new output projection receives gradients first. The attention parameters learn once it moves.

Choose full-prefix attention or a declared causal window before training; include each real query's own position and exclude other documents/padding before softmax. The former adds a cache growing with context; the latter cannot directly retrieve outside the window. Rebuild both attention and recurrent caches after changes. Retune new/old learning rates, warmup and duration under a fixed budget; compare wider pure Mamba, retuned pure Mamba and the hybrid across fact count and distance. This insertion proposal differs from P1's parameter-matched interleaving study. No performance gain is established.

**Diagonal positive real decays cannot directly rotate state.** The complex alternative supplies damped oscillatory modes. It adds a concrete representational option for periodic signals, at extra cost; nonlinear stacked real blocks can still approximate rich dynamics. Reject the added complexity if matched-budget validation does not improve the needed frequencies/horizons. The audio evidence supports investigating this condition, not a universal complex-number rule.

**Expanded scans can remain bandwidth-bound.** Fusion and recomputation are part of the engineering method, while a larger state can increase memory traffic. Mamba-2 supplies a nearby solution by restricting transitions to enable matrix products, with additional wrapper changes. Arbitrarily averaging Mamba-1's distinct state rates into one scalar does not preserve its learned dynamics. Use the complete [Mamba-2 construction](mamba2-2024-state-space-duality.md) for a fresh alternative, or treat conversion as an approximation needing distillation and new validation. This report does not claim a kernel-only replacement for an arbitrary Mamba checkpoint.

These improvements address specific representation or computation limits. Unknown empirical benefit remains a testable proposal, not a reason to omit its implementable steps. A faithful historical audio U-Net still needs the inherited causal pooling/upsampling, skip alignment and task configuration; those named dependencies limit exact reproduction, not the supplied standalone audio adaptation.

## Remaining gaps and sources

Historical pretraining data order, exact language warmup, tokenizer/document preprocessing, all task prompts/scoring artifacts, original audio-backbone alignment and winning checkpoint identities remain unrecovered. P1's schematic algorithm does not uniquely specify the released discretization or optimizer handling. The tutorial selects them explicitly. No numerical correctness, stability, speed, quality or adaptation benefit has been measured here.

- **P1:** Gu and Dao, [supplied arXiv v2](https://arxiv.org/abs/2312.00752v2), §§2–4 and Appendices A–E; local pages used throughout. Figures 1–10, Algorithms 1–2 and Tables 1–15 were visually inspected.
- **C1:** [Pinned official repository](https://github.com/state-spaces/mamba/tree/219f03c840d5a44e7d42e4e728134834fddccf45), principally modules/mamba_simple.py, ops/selective_scan_interface.py, modules/block.py and models/mixer_seq_simple.py. Exact retained files and inspected ranges are in the source record.
- **Historical checks:** QRNN, S5 and H3 primary records linked in the development section; bounded relationship checks rather than complete reproductions.
- **Reused findings:** [S4](s4-2022-structured-state-spaces.md), [Mamba-2](mamba2-2024-state-space-duality.md) and [FlashAttention](flashattention-2022-io-aware-attention.md), within the specific scopes stated above. No accepted body was changed.

## Review status

Independent document acceptance is separate from implementation execution and measured benefit.
