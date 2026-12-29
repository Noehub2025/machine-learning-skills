# Gated Linear Attention: selective matrix memory and efficient training

## Conclusion and scope

Gated Linear Attention (GLA) learns how quickly each row of a recurrent memory matrix forgets its past. It writes a new key–value outer product, reads the updated matrix with a query, normalizes the readout and integrates it into a Transformer-like residual block. A separate contribution reorganizes this computation into chunks and smaller tiles so that most training work uses matrix multiplication without storing every token's full memory. These are related contributions, but better hardware utilization and better predictions require different evidence. [P1, Sections 3–5](https://arxiv.org/abs/2312.06635v6)

Use GLA when ordered streaming inputs and a bounded decoding cache matter. It is not exact softmax attention, an arbitrary attention-mask replacement, or unlimited associative memory. The paper's information-extraction results still favor its softmax Transformer on two important tasks. Its favorable language-model perplexity at long positions does not establish exact retrieval of arbitrary old facts.

The supplied document is ICML 2024's paper, arXiv revision 6 dated 27 August 2024, with 23 pages and Appendices A–D. This report reconciles that revision with two historical official repositories and derives original pseudocode. It explicitly declares a portable model where sources differ. No model, kernel or training was executed.

## Method coverage

| Component | Coverage and boundary |
| --- | --- |
| Ungated, scalar-decay and featurewise gated memory | Derive the changed operation and its information constraints; distinguish normalized kernel attention. |
| Recurrent and two-level chunked forward | Complete equations, causal ordering, partial chunks, padding and numerical handling. |
| Backward and materialization choices | Complete recurrent reference and chunk-boundary construction; gate-gradient identity and its boundary conditions. Hardware launch tuning is excluded, but the innovation is not hidden behind a kernel name. |
| Residual language model | Explicit projections, normalization, initialization, loss, training state, selection, scoring and generation. Exact historical experiment artifacts remain qualified. |
| General two-sided gates | Reconstruct Appendix C from its recurrence; correct inconsistent printed formulas and specify an implementable extension. |
| Adaptations and limitations | Concrete width, head, depth, gate-timescale, long-context, sensor and retrieval changes, including initial gradients and coupled training choices. |
| Benchmarks and deployment | Preserve actual tasks and conditions. Full historical benchmark templates and optimized distributed systems are not reconstructed or claimed to have run. |

## Construction and development

The maintained [2020 Linear Attention study](linear-attention-2020-autoregressive-transformers.md) describes positive-feature attention with both an association matrix and a normalizing vector. GLA instead uses signed linear queries/keys and no attention denominator. A head's readout is not a convex average or a probability distribution. Its later layer normalization (LayerNorm) is normalization across value features, not across past tokens.

The simplest predecessor writes $S_t=S_{t-1}+k_t^\top v_t$ and reads $o_t=q_tS_t$. The outer product writes one copy of the value scaled by each key coordinate; elementwise multiplication acts on matching entries. Scalar retention multiplies the old matrix by one decay. GLA replaces that scalar with one decay per key coordinate; all value columns in a row share it. Neither the matrix memory nor selective forgetting was invented here. Mao's earlier decaying fast weights already used two-sided input-dependent elementwise decay, identity features and no attention normalizer. Its implementation retained token states for backward, and its main comparison fine-tuned GPT-2. GLA's restricted gate and hardware algorithm address a different training tradeoff. [M1, Sections 2–3.1](https://aclanthology.org/2022.emnlp-main.697.pdf)

Chunkwise recurrence and parallel attention also predate this paper. The useful change is the explicit treatment of memory transfers, chunk-state storage, recomputation and stable two-level tiling for featurewise gates. [Mamba-2](mamba2-2024-state-space-duality.md) restricts decay to a scalar within each head, enabling a different matrix-based computation. Its wrapper, state layout and normalization differ; a shared recurrence interpretation does not make their checkpoints interchangeable.

Later Gated Delta Networks distinguish forgetting from correcting the value already retrieved at a write key. That distinction identifies an operational limitation of additive GLA writes: decay does not explicitly subtract an old conflicting association. It motivates a targeted-write comparison; it does not retrospectively identify the cause of every GLA score or establish that the later model wins under this paper's data and budget. [R1, Sections 1–3.1](https://arxiv.org/html/2412.06464v1)

## What the diagrams establish

All six figures, five tables, six algorithms and Listing 1 were visually inspected, including adjacent text. The supplied paper contains execution diagrams rather than a complete model/training pipeline.

| Location | Consequence for implementation and judgment |
| --- | --- |
| Figure 1, p. 4; Algorithm 1, p. 3 | Without materialization, state and outputs advance together. With materialization, first store incoming chunk states, then compute chunk outputs in parallel. Storing outgoing states in their place double-counts the current chunk. |
| Figure 2, p. 4 | The log-scale comparison uses one H100, batch 32, 16 heads, head width 64 and chunk 64. In the plotted long-length settings the materialized implementation is faster than the sequential one; opening up chunk parallelism costs extra boundary storage. It concerns the standalone ungated operator, not an entire language-model update. |
| Figure 3, p. 6 | Distant chunks communicate through memory. Off-diagonal subtiles use matrix products; diagonal causal subtiles evaluate decay differences in full precision. White future positions contribute nothing. |
| Figure 4, p. 7 | Synthetic multi-query recall varies width and load. Ordinary attention's perfect scores are omitted; the high-load case (512 tokens, 64 associations) separates the methods at width 64: approximately 20% for GLA, 80% for Mamba and 100% for ordinary attention. A near-perfect wider model is not a width-independent result. |
| Figure 5, p. 8 | PG19 and SlimPajama test perplexities group tokens by position; the two panels use different vertical scales. All models have a 2K-context curve; Mamba and GLA also have 8K runs, while RetNet and GLA have twelve detached 2K segments. These are 1.3B models trained on 100B SlimPajama tokens. Retaining state across segments is different from retaining their gradient graph. |
| Figure 6, p. 9 | Full-model training throughput varies paired length/batch settings. For the 1.3B models on one H100, GLA uses materialization with backward recomputation. At length/batch 2048/8, throughput is about 43k versus 51k tokens/s (GLA versus Transformer++); at 8192/2 it is about 43k versus 39k. Approximate plot readings do not isolate sequence length from batch. Memory differences are small. The final printed length label is 16284, so do not silently treat the plot as a precise deployment specification. |
| Algorithms 2–6 and Listing 1, pp. 16–20 | Several indices, transformed factors and gradient signs conflict. The recurrence and independent derivation below determine the taught calculation. |
| Appendix C, pp. 21–22 | Both row and column decay are possible, but the printed chunk/output rescaling is not internally consistent. Derive it from the state update. |

## Evidence and possible causes

The paper describes the same SlimPajama subset and Mistral tokenizer across compared models (the original model card disagrees on tokenization; see Step 5): approximately 340 million parameters trained on 15 billion tokens, or 1.3 billion parameters on 100 billion tokens. Table 2's six-task mean of zero-shot accuracies (raw or normalized, depending on the task) at the larger scale is 51.0 for GLA, 50.9 for Transformer++, 50.0 for Mamba and 48.9 for RetNet. These small aggregate differences have no reported uncertainty interval. WikiText perplexity favors Transformer++ over GLA, 16.85 versus 17.22. At the smaller scale, the corresponding accuracy means are 41.5 for GLA and 41.8 for Mamba. Table 5 includes more tasks, zero- and five-shot settings, and different averages; its larger numbers must not be mixed with Table 2. [P1, Sections 5.1–5.2; Tables 2, 5]

Table 4 is the cleaner mechanism comparison: 340-million-parameter variants trained for seven billion tokens, evaluated by average **training** perplexity over the last 200 updates. No gate gives 23.21; fixed scalar decay 16.55; data-dependent scalar decay 15.56; four-head featurewise GLA 14.77. This supports both selective forgetting and finer control in that recipe. It does not isolate gate expressiveness from all optimization effects or establish held-out improvement at every scale. One head gives 14.61 and eight heads 15.29. Head count changes state capacity and readout geometry as well as the number of heads, so this is not evidence that fewer heads is intrinsically better.

Table 3 preserves the practical weakness: at 1.3 billion parameters, GLA scores 19.9/50.6 on Food and Drug Administration (FDA) document extraction and Structured Web Data Extraction (SWDE) versus Transformer++'s 27.4/66.6. GLA does exceed the other recurrent baselines there and scores 42.6 on the Stanford Question Answering Dataset (SQuAD) versus 31.5 for Transformer++. Different tasks expose different memory demands. Figure 5 supports useful length extrapolation for the tested distributions; long-position perplexity can remain good while rare exact associations are lost. Mamba trained at 8K becomes similar to GLA under that setting. [P1, Table 3; Figures 4–5]

The hardware argument is stronger when comparing implementations of the same operator. Figures 1–2 connect speed to tensor-core matrix multiplication and fewer large memory transfers. Figure 6 then measures the full model on one H100. Neither establishes the same gain for another batch, precision, accelerator, optimizer, communication layout or decoding workload. Separate kernel time, complete forward/backward/update time, peak memory and actual task quality. A useful attribution comparison holds the wrapper, data, state dimensions and tuning budget fixed, then varies gates or execution strategy separately.

## Implement the method

### 1. Fix the model and state contract

Let residual width be $D$, head count $H$, total key width $D_k=D/2$, total value width $D_v=D$, and layer count $J$. Require integral per-head widths $N=D_k/H$ and $M=D_v/H$, with $M\geq2$ for the nonaffine head LayerNorm below. Every stream, layer and head owns $S\in\mathbb R^{N\times M}$. Token vectors are rows. Default paper choices are $H=4$, gate rank $r=16$ and temperature $\tau=16$. The original 1.3B release configuration and one later constructor both have $D=2048$, $J=24$, vocabulary 32,000; those dimensions do not identify every historical checkpoint. Record the actual tokenizer, vocabulary order and special-token IDs as model inputs.

The taught model uses outer root-mean-square normalization (RMSNorm), nonaffine per-head LayerNorm, a biased output gate and no positional embeddings or short convolution. This matches important parts of the original standalone model, while using exactly one explicit query scale from the later implementation. It is a declared reconstruction, not a claim that the two repositories are identical. The later Flash Linear Attention (FLA) library model instead uses affine head RMSNorm and an unbiased output gate. Original and later configuration defaults also differ in heads and vocabulary. [C0; C1]

For an input row $u$, RMSNorm is $u\odot w/\sqrt{D^{-1}\sum_f u_f^2+\epsilon}$ with learned $w$. A head's LayerNorm subtracts its mean, then divides by the square root of its population variance plus $\epsilon$, without affine parameters. Use $\epsilon=10^{-5}$ in this tutorial. Compute normalization statistics in float32. For every block, first normalize its residual input $x_t$ into $u_t$, then compute

$$
q_t^{\mathrm{raw}}=u_tW_Q,\quad k_t=u_tW_K,\quad v_t=u_tW_V,\quad
z_t=(u_tA)B+b_\alpha,\qquad a_t=\log\sigma(z_t)/\tau.
$$

$A$ is $D\times r$, $B$ is $r\times D_k$, and $b_\alpha$ is $D_k$. Split queries, keys, values and log decays into heads. In each head set $q_t=q_t^{\mathrm{raw}}/\sqrt N$ exactly once. Compute log-sigmoid stably as $-\operatorname{softplus}(-z_t)$, where $\operatorname{softplus}(s)=\max(s,0)+\log(1+\exp(-|s|))$. Then $\alpha_t=\exp(a_t)$ lies in $(0,1)$ in real arithmetic. Do not substitute $\sigma(z_t/\tau)$: that is a different gate.

No positivity transform, denominator accumulator, input-write multiplier or stop-gradient belongs in this base recurrence. The original standalone code additionally scales keys and invokes an unpinned external kernel; the exact combined historical scaling is not established. Loading its weights requires matching that dependency, not guessing from the paper's omitted scale.

### 2. Build the recurrent reference first

For one head,

$$
S_t=\operatorname{Diag}(\alpha_t)S_{t-1}+k_t^\top v_t,
\qquad o_t=q_tS_t,\qquad S_0=0.
$$

Here time starts at one. Decay affects old memory, not the current write. Read after writing, so the current input participates. Causal next-token supervision is shifted; including the diagonal does not expose the next token.

~~~~text
For each real token in its own stream:
    reset all layer/head states if this is an independent sequence boundary;
    u=RMSNorm(residual); Q=split_heads(u@Wq)/sqrt(key_head_width)
    K,V=split_heads(u@Wk),split_heads(u@Wv)
    a=split_heads(-softplus(-((u@A)@B+b_alpha))/temperature)
    require finite(Q,K,V,a)
    for h in range(H):
        query,key,value,log_decay=Q[h],K[h],V[h],a[h]
        candidate_state[h]=exp(log_decay)[:,None]*incoming_state[h]+outer(key,value)
        head_output[h]=query @ candidate_state[h]
    require finite(candidate_state,head_output)
    wrapped=concat_heads(nonaffine_layer_norm_over_value_width(head_output))*SiLU(u@Wr+br)
    y=residual+wrapped@Wo; v=RMSNorm(y)
    return y+(SiLU(v@W1)*(v@W2))@W3 and all candidate head states
~~~~

Skip padding **before** projections, gate computation and state update; exclude it from losses and outputs. This also prevents nonfinite padding from contaminating valid computation. Alternatively, padded kernel slots must have zero query/key/value, zero log decay and no objective contribution, so they perform an identity transition. Zeroing only values still decays incoming memory and is wrong for interior padding or resumed streams. Reset at document boundaries, not ordinary computational chunks. An end-of-sequence token is real data; a reset is a separate boundary action.

Keep recurrent accumulators and log decays in float32 for the reference, with a float64 reasoning/reference option if needed. Check projected values, stable log gates, exponentials, updated state and outputs before use. Underflowed decay means numerical forgetting, not an invalid NaN; it still changes useful memory. On nonfinite values, return failure and retain the previous committed model/cache state. Do not silently zero a bad state.

After all heads, concatenate $\operatorname{LN}(o_t^h)$, compute $g_t=\operatorname{SiLU}(u_tW_R+b_R)$ and project $(g_t\odot\operatorname{concat}_h\operatorname{LN}(o_t^h))W_O$ to width $D$. Here $\operatorname{SiLU}(s)=s\sigma(s)$. Add this to $x_t$ to obtain $y_t$. Normalize $y_t$, apply $[\operatorname{SiLU}(y_t'W_1)\odot(y_t'W_2)]W_3$, then add that result to **$y_t$**. The paper's Section 4.4 prints the second addition against $x_t$; both inspected wrappers use the updated residual. Use feed-forward width $256\lceil\lfloor8D/3\rfloor/256\rceil$, an explicit release convention. Final RMSNorm and an untied $D$-to-vocabulary projection return logits.

### 3. Derive a stable two-level chunk forward

Consider one contiguous sequence chunk of actual length $C$, incoming state $S_{\mathrm{in}}$, and inclusive local cumulative log decays $c_j=\sum_{i=1}^{j}a_i$. Reset this cumulative sum at each chunk, not the recurrent state. Define $F_j=\exp(c_j)$, $G_j=\exp(c_C-c_j)$ and $T=\exp(c_C)$. All are vectors of length $N$. Then

$$
S_{\mathrm{out}}=\operatorname{Diag}(T)S_{\mathrm{in}}+(K\odot G)^\top V,
\qquad O=(Q\odot F)S_{\mathrm{in}}+PV,
$$

$$
P_{ij}=\begin{cases}\sum_{f=1}^{N}Q_{if}K_{jf}\exp(c_{if}-c_{jf}),&j\leq i,\\0,&j>i.\end{cases}
$$

Use the incoming state for outputs. The current chunk's writes occur only in $PV$; using the outgoing state there would include future writes and double-count current ones. Never construct a long global cumulative product and divide keys by it. Very small products make that algebraically valid expression numerically unusable.

In finite precision, two large negative cumulative sums can round to the same number *within one chunk*. For one feature take log decays $-2^{25}$ and $-1$, starting at zero, writing one at the first token and zero at the second. The second read at query one must be $\exp(-1)$; subtracting the two rounded float32 prefixes instead retains one. Neither value is nonfinite. Interpret a difference $c_i-c_j$ computationally as the log gates **after $j$ through $i$**. For a reference, start each causal row at log zero on its diagonal, then accumulate gates backward to obtain individual intervals; use a reverse exclusive sum for each suffix. For tiled anchors compute both query-to-anchor and anchor-to-key intervals by addition within their respective ranges. Use these intervals in local reads, all backward factors and the two-sided extension on both axes. An interval exponential gives each log gate inside that interval the same local derivative, multiplied by the exponential; outside gates receive none. The token-wise backward remains an independent reference. A faster subtraction path needs an explicit precision justification. The [Gated Delta Networks analysis](gated-deltanet-2025-corrective-memory.md) gives the corresponding corrective-write example; the [Mamba-2 study](mamba2-2024-state-space-duality.md) already uses addition-only segment sums.

To compute $P$ efficiently, split each chunk into subchunks of size $c$; the historical later kernel uses $C=64$, $c=16$. These are execution choices, not attention windows. For a query subchunk beginning at index $s$, choose vector anchor $z=c_s$. For an earlier key subchunk, form $\widehat Q_i=Q_i\odot\exp(c_i-z)$ and $\widehat K_j=K_j\odot\exp(z-c_j)$. Their matrix product gives the corresponding block of $P$. Both exponents are nonpositive for these ordered blocks. For the diagonal subchunk, compute only pairs $j\leq i$ from the locally summed log interval in float32; set future pairs to zero **before evaluating their exponentials**. Multiplying an overflowing future score by zero afterward is unsafe.

~~~~text
Split each independent sequence into actual-length chunks, including a short tail.
for chunk in document order, with actual length C and incoming S:
    f[i]=exp(sum(a[0:i+1],axis=time)); suffix[j]=exp(sum(a[j+1:C],axis=time))
    output=(Q*f)@S
    for s in range(0,C,subchunk_length):
        I=s:min(C,s+subchunk_length)
        for i in I:
            interval=zeros(key_width)
            for j from i down through s:
                output[i] += dot(Q[i],K[j]*exp(interval))*V[j]
                interval += a[j]                 # excludes gate j on the current write
        for t in range(0,s,subchunk_length):
            J=t:min(s,t+subchunk_length)
            qhat[i]=Q[i]*exp(sum(a[s+1:i+1],axis=time)) for i in I
            khat[j]=K[j]*exp(sum(a[j+1:s+1],axis=time)) for j in J
            output[I] += (qhat @ transpose(khat)) @ V[J]
    S = f[C-1][:,None]*S + transpose(K*suffix)@V  # old state used for every output
Check all candidate outputs and outgoing state, including any lower-precision casts.
Return outputs and outgoing state; a kernel tail never creates a new sequence boundary.
~~~~

The non-materialized strategy advances this loop sequentially, retaining a state tile on chip. The materialized strategy first computes and stores each **incoming** chunk state, then evaluates outputs across chunks in parallel. During backward, recompute these states if they were discarded. The affine chunk maps compose associatively, but a parallel scan and a sequential state pass have different scheduling costs. Matrix products can use lower-precision inputs with float32 accumulation only under an explicit precision policy; exact real-arithmetic equivalence does not imply bitwise agreement or a speed guarantee.

### 4. Differentiate every path, including boundaries

Let $d o_t$ be the upstream head-output gradient and $R$ the gradient arriving from the later state. The following original reverse loop is a complete reference; it may save token states or recompute them from chunk checkpoints.

~~~~text
R = supplied final-state gradient, or zero when the objective has no such term
for token t in reverse:
    dq[t] = do[t] @ transpose(S[t])
    R = R + outer(q[t], do[t])
    dk[t] = R @ transpose(v[t])
    dv[t] = k[t] @ R
    da[t] = row_sum(R * (alpha[t][:, None] * S[t-1]))
    R = alpha[t][:, None] * R
return dq, dk, dv, da, and R as the initial-state gradient
~~~~

The row-sum returns length $N$; reshape row/column gradients consistently with the declared token rows. Propagate $d a_t$ into gate logits with derivative $(1-\sigma(z_t))/\tau$, through both low-rank matrices and the input. Query scaling contributes its own $1/\sqrt N$ factor. The residuals, output gate, LayerNorm, RMSNorm and all projections remain differentiable. A mathematical chunk boundary never detaches these paths.

For a memory-efficient backward, retain or recompute incoming chunk states and reverse the chunk graph. An explicit construction avoids storing every token state. Let $A_o=dO$ and $R_o=dS_{\mathrm{out}}$. Initialize $E=d c$ to zero, and initialize all local gradients to zero. Add these contributions:

1. Incoming-output path: $U=A_oS_{\mathrm{in}}^\top$; add $U\odot F$ to $dQ$, $U\odot Q\odot F$ to $E$, and $(Q\odot F)^\top A_o$ to $dS_{\mathrm{in}}$.
2. Outgoing-write path: $Z=VR_o^\top$; add $Z\odot G$ to $dK$ and $(K\odot G)R_o$ to $dV$. For each token $j$, let $e_j=Z_j\odot K_j\odot G_j$; subtract $e_j$ from $E_j$ and add it to $E_C$. These cancel when $j=C$, as the current write has no decay.
3. Outgoing-old-state path: add $\operatorname{Diag}(T)R_o$ to $dS_{\mathrm{in}}$; add $\operatorname{rowsum}(R_o\odot S_{\mathrm{in}})\odot T$ to $E_C$.
4. Local read path: for each causal pair $i,j$, set $p=P_{ij}$, $w=\langle A_{o,i},V_j\rangle$, and $r_f=\exp(c_{if}-c_{jf})$. Add $pA_{o,i}$ to $dV_j$, $wK_j\odot r$ to $dQ_i$, and $wQ_i\odot r$ to $dK_j$. Add $wQ_i\odot K_j\odot r$ to $E_i$ and subtract the same vector from $E_j$.
5. Reverse-cumulate $E$ within this chunk to obtain $d a_j=\sum_{i=j}^{C}E_i$. Pass the complete $dS_{\mathrm{in}}$ to the preceding chunk, unless deliberately truncating learning.

The pair loop defines the gradient unambiguously; off-diagonal terms can be grouped into the same matrix tiles as the forward. Accumulate all contributions before parameter-gradient reduction. This construction includes a nonzero incoming state and a loss on the final state. For the output-loss-only case, using the complete query/key derivatives, the paper's shortcut is

$$
\frac{\partial\mathcal L}{\partial a_t}
=\sum_{i=t}^{L}\left(q_i\odot\frac{\partial\mathcal L}{\partial q_i}
-k_i\odot\frac{\partial\mathcal L}{\partial k_i}\right).
$$

Its query-minus-key sign agrees with Section 4.3 and the derivation on page 20, not the reversed sign printed on pages 18 and 22. With a fixed nonzero incoming state the query derivative must include its decayed read; a trainable incoming state additionally needs its own gradient. An extra terminal-state objective contributes a boundary term not captured by the output-only shortcut. The explicit chunk derivatives above handle both boundaries. The inspected C1 helper asserts against terminal-state gradients with gates, so calling that historical kernel repeatedly is not automatically full backpropagation through time. Use a verified boundary-capable implementation or the defined reference; deliberate truncation is a different objective. [C1, `chunk.py`, `common/chunk_h.py`]

Choose the backward schedule as well as the derivative. With materialization, rescan forward once to regenerate incoming chunk states if they were discarded. Sweep backward once to obtain the incoming boundary adjoints from local output adjoints and outgoing adjoints. Save boundaries, then evaluate chunk-local gradients in parallel from each boundary pair. The full-model throughput experiment uses materialization with recomputation. This lets small batches distribute work across sequence chunks when batch and heads alone cannot occupy the device. This trades boundary storage and memory traffic for parallel chunk work.

Without materialization, for an output-only loss, sweep forward carrying one state: reconstruct each chunk's queries' derivatives from its incoming state and local masked reads. Sweep backward carrying one boundary adjoint initially zero: compute key/value derivatives from local reads and outgoing-state writes and update the incoming adjoint with the two state paths above. Neither sweep replays all earlier chunks for each chunk. Finally reverse-sum the query-minus-key products across the **whole independent sequence**, resetting at actual document or deliberate gradient boundaries. This needs projected-token inputs/gradients, but not an array of token or chunk states. Use the explicit boundary-aware derivative for a separate final-state loss. [P1, Section 4.3 and Appendix B]

### 5. Initialize and train the complete language model

Use the following explicit portable initialization. Independently draw ordinary linear and embedding weights from a zero-mean normal distribution with standard deviation 0.02; biases are zero and RMSNorm scales are one. Initialize query/key and both gate-rank matrices with Xavier-uniform gain $2^{-2.5}$, meaning bound $2^{-2.5}\sqrt{6/(\mathrm{fan}_{\mathrm{in}}+\mathrm{fan}_{\mathrm{out}})}$. Scale the two residual output matrices by $1/\sqrt{2J}$ once. Original standalone initialization and later framework initialization use different traversal/override behavior; this direct rule is not an assertion of byte-identical historical initialization.

Initial gate logits near zero give $\alpha\approx2^{-1/16}$, a constant-gate half-life of 16 tokens. This is not a hard context limit: learned inputs and biases change the decay. Initialize all recurrent states and optimizer moments to zero. On a first token, its gate has no effect on a zero incoming state, so its gate gradient is zero; later tokens can train it. Nonzero independent factors allow gate-rank gradients when history contributes. Zeroing both low-rank factors would block their bilinear learning. Output-gate and projection gradients can be data-dependent; initialization does not guarantee every coordinate receives a nonzero gradient.

The paper names the Mistral tokenizer. The [author's 1.3B checkpoint card](https://huggingface.co/bailin28/gla-1B-100B/blob/85e27cecf543d609986bc7e9040a72e5c5bed668/README.md), linked from the original repository, instead names Llama 2. Its [published configuration](https://huggingface.co/bailin28/gla-1B-100B/blob/85e27cecf543d609986bc7e9040a72e5c5bed668/config.json) records width 2048, 24 layers, four heads, vocabulary size 32,000, context 2048, untied embeddings and beginning/end/padding IDs all zero. The shared ID does not establish that zero always means padding: carry lengths and explicit boundary masks. Before using released weights, identify the actual tokenizer files, check tokenization and special tokens on fixed strings, and verify which token stops generation. Equal vocabulary sizes do not establish interchangeable token IDs. Do not silently select one tokenizer for historical score replay.

Prepare each document as beginning token, content tokens and ending token according to a fixed tokenizer. Train position $t$ to predict token $t+1$ within that document; exclude nonexistent targets, padding and cross-document transitions. This per-document reset convention is a declared baseline because the historical packing/boundary manifest is unrecovered. Shuffle documents with saved random state; when an independent window begins inside a document, either provide the recorded prefix state or explicitly reset and identify it as a new training window. Keep input/target alignment in one place: C0 expects already aligned labels, whereas C1 shifts labels internally. Applying both shifts predicts the wrong token.

Minimize summed negative log-softmax at all valid target positions divided by their total count across workers and accumulated microbatches. With $P$ workers and $C$ valid targets globally, backpropagate local summed losses divided by $C$ when gradients are summed, or multiply them by $P/C$ when the collective averages. Do not divide again after reduction. Do not average already averaged losses with different valid-token counts. Sample and accumulate until the chosen effective token count is reached, with a declared tail policy. Zero-valid-target attempts have no optimizer/schedule update and count toward a finite attempted-batch cap. Use disjoint validation documents and a fixed evaluation-context policy.

The paper uses AdamW, peak rate $3\times10^{-4}$, initial/final rate $3\times10^{-5}$, weight decay 0.01 and global gradient-norm clipping at 1.0. The smaller/larger runs use approximately 0.5M/2M tokens per update and 0.5B/1B warm-up tokens, followed by cosine decay over 15B/100B total tokens. Record actual integer effective counts rather than interpreting rounded “M” as an exact power of two. For the tutorial choose Adam coefficients $(0.9,0.95)$ and denominator constant $10^{-8}$; these are declared completions, not recovered paper settings. Decay matrix weights and embeddings; exclude bias and normalization scales as an explicit grouping choice.

For committed-token clock $n$, total budget $T$ and warm-up $W$, interpolate linearly from the initial to peak rate over $0\leq n<W$, then use $\eta_{\min}+(\eta_{\max}-\eta_{\min})[1+\cos(\pi(n-W)/(T-W))]/2$. Apply the same clock convention to all comparisons; do not advance on a failed attempt. In AdamW, update first/second moments from the clipped gradient, bias-correct by the successful-update count, apply decoupled weight decay and subtract the adaptive update. Keep moments/master parameters in float32, and save any loss-scaler state.

~~~~text
Initialize parameters, optimizer moments/counts, token clock, data cursor and random state.
For each planned update:
    keep parameters fixed while processing all contributing sequences/microbatches;
    compute globally token-normalized loss and all parameter gradients;
    reduce gradients once, unscale if necessary, and check the resulting gradients;
    compute a stable global norm; reject a nonfinite norm before clipping;
    clip only a finite norm exceeding the threshold;
    form candidate parameters, moments and clocks;
    check loss, gradients, moments and all candidate parameters for finiteness;
    if invalid: discard the entire attempt, keep the last valid checkpoint and stop;
    otherwise commit together and advance by the actual valid targets consumed.
At recorded validation checkpoints, sum token losses/counts using the fixed policy.
Select lowest validation mean loss; keep the earlier checkpoint on ties.
Return selected weights, architecture, tokenizer and evaluation/generation contract.
~~~~

Before any valid validation checkpoint, failure returns no selected model; random weights are not a successful trained result. On later failure return the last valid selection plus failure status. Save optimizer groups, moments/counts, data order, random state and token clock for resumption. Cached states computed with old weights are not exact states of updated weights. Recompute them from the recorded prefix or discard them; do not silently keep them across optimizer updates.

For the paper's long-context variant, split a 24K sequence into twelve consecutive 2K segments. Carry each segment's final state into the next, but detach at segment boundaries. A complete portable schedule keeps weights fixed across all twelve segments and commits one token-weighted accumulated update afterward; it avoids stale-state ambiguity. Other optimizer boundaries are possible but are separate policies. Full-gradient training retains boundary gradients instead. Neither computing a different kernel chunk size nor recomputing activations justifies detaching the state. [P1, Section 5.2]

### 6. Return predictions and manage streaming state

Perplexity is $\exp(\text{total negative log likelihood}/\text{valid target count})$, never the mean of sequence perplexities. Zero valid targets yield no metric/selection. For multiple-choice scoring, reject empty candidate tokenizations and consume each nonempty candidate continuation from an independent copy of the same prompt cache and sum its token log probabilities. State whether a length-normalized score is used; it can change the selected answer. Choose the largest score with a stable candidate-index tie rule. This is a concrete evaluation convention, not a reconstruction of every historical harness template.

For generation, process each real prompt token, obtain next-token logits, then greedily choose the maximum logit, breaking ties by vocabulary ID, or use an explicitly chosen normalized sampling rule. A complete reference uses greedy decoding, ending on the ending token or a recorded maximum token count. Keep all layer/head caches, stream identity, model fingerprint and processed-token count together. Each token consumption stages every layer's candidate cache, residuals, final norm and vocabulary logits. Commit only after all are finite; otherwise return the last valid prefix and retain the same pending input token for retry. Append a generated token to the returned prefix only after consuming it successfully, including the terminal token. Empty prompts require a beginning token; an empty padded stream does not update anything.

Prefill can use the chunk algorithm, but the whole-model cache transaction must still cover every layer and the processed prefix. Beam/request reordering copies or permutes all layer states consistently. Changing model weights, gate policy, head grouping or tokenizer invalidates caches; replay the prefix. C0's evaluation branch does not provide this complete carry-state contract, and C1's in-place cache writes do not provide the proposed rollback guarantee.

### 7. Check an error-revealing boundary analytically

Use a scalar **core before head normalization**, with $S_0=0$, $q_2=k_1=v_1=1$, $k_2v_2=2$ and $\alpha_2=1/2$. Then $S_1=1$, $S_2=2.5$ and $o_2=2.5$. Reading the decayed old state before the write gives 0.5; decaying the new write too gives 1.5. Splitting between these tokens must retain $S_1$, yielding the same 2.5. For loss $\mathcal L=o_2$, the derivative with respect to $a_2=\log\alpha_2$ is $+0.5$, resolving the manuscript's conflicting sign. Inserting padding between tokens must not halve $S_1$ again.

For a two-token chunk with nonzero incoming state, the incoming contribution at token two is $\alpha_2\alpha_1 S_{\mathrm{in}}$, while the token-one write has only $\alpha_2$. The final write has no decay. These three different factors catch prefix/suffix swaps and missing initial-state gradients. These are derivations, not executed numerical tests.

### 8. Account for all costs

Per head, the recurrent core costs $O(LNM)$ and stores $NM$ decoding numbers. Chunked computation adds roughly $O(LC(N+M))$ local-interaction work; diagonal subtiles use $O(LcN)$ non-matrix-product work. Materialized chunk boundaries require $O((L/C)NM)$ storage, versus $O(LNM)$ for all token states. Query/key/value/output activations, local score buffers, recomputation and the rest of the network still consume sequence-dependent training memory.

At fixed $D_k,D_v$, all-head cache size is $D_kD_v/H$ per layer and stream. Fewer heads therefore increase cache and core arithmetic, even with similar projection parameter counts. Full costs include low-rank and output gates, feed-forward layers, vocabulary projection, master weights, gradients, two Adam moments, validation and data movement. A method-preserving chunk change may need no statistical retuning, but a numerical precision change can alter gradients. No GPU speedup is inferred from these operation counts.

## Use and adapt the method

### Match information and outputs across domains

Text is the original setting. For offline sequence classification, consume every valid observation and fit a new linear class head (weights drawn by the ordinary nonzero rule, bias zero) on the final valid hidden vector; train the head and stack by mean example cross-entropy, select highest held-out accuracy with earlier ties, and return the label of the highest logit using a fixed class order. Use the sensor input mapping below for numeric inputs, the same update/failure rules and a scratch control for weight reuse. Empty sequences have no valid final feature and are rejected. This reuses architecture, not automatically useful text weights. Whole-sequence bidirectionality requires a different input contract and is unsuitable for a causal forecasting deployment.

For a concrete sensor-forecasting adaptation, split by deployment time and entity. Compute per-channel mean and scale from observed training values only, with scale floor $10^{-6}$; reject channels without training observations or remove them explicitly. At each timestamp concatenate standardized observed values (zero where missing), their binary observation mask and finite nonnegative elapsed time scaled by the median strictly positive training gap (use one declared clock unit if none exists). Use zero elapsed time for the first item after a reset. Project this vector to $D$ with new weights and use the same causal stack. A new biased linear head predicts the next timestamp's standardized channel values. Minimize squared error summed over observed next-step channels and divided by their global valid count; an all-missing target adds zero loss and count, but the real current input still advances memory and may influence later supervised targets. Skip the optimizer and scheduler only if the whole attempted update has no observed targets. Return inverse-standardized point predictions, with channel order and units, not calibrated intervals.

Initialize new input/head weights with the ordinary nonzero rule and zero bias, reset states/moments, and train all layers from scratch for an architecture-transfer baseline. If testing text-backbone reuse, keep its compatible blocks but replace input/output maps; lower the reused-block rate relative to new maps and compare with the scratch baseline under equal budget. Select the lowest pooled mean squared error in training-standardized coordinates across observed validation targets; report physical-unit root mean squared error separately for each channel with observations, with earlier-checkpoint ties and the same failure rules. Feeding elapsed time to a gate does not make it an exact continuous-time model. Permuting the order of a graph's nodes or an unordered point set arbitrarily is an invalid mapping: the recurrent history and outputs change with the permutation.

### Couple structural changes to training

For changes that alter the function, first measure immediate output/validation changes, then unchanged-recipe continuation, then a bounded retuning comparison. A declared pilot can use 10,000 successful updates, 1,000 warm-up updates and cosine decay to one tenth of the chosen peak. Compare peaks at 0.1 and 0.3 times the original peak for reused parameters; initialize new parameters with zero moments and compare their rate at one or three times that reused rate. These are proposed search starts, not universal transfer ratios. Reset moments for both changed and unchanged continuation controls unless explicitly testing a state-preserving continuation. Record actual target counts, clip rate, gate saturation, state norms, update-to-weight ratios and task performance by relevant delay/load. A failed retuning attempt does not prove a representational cause.

| Change | Construction, weights and first learning | Coupled decisions and comparisons |
| --- | --- | --- |
| Change chunk/subchunk size | Keep the recurrence, all weights and gradient boundaries. Recompute local cumulative logs; keep the tail and sequence resets correct. | Retain optimizer/schedule initially. Compare outputs, state and gradients across chunk layouts before timing full updates; no model-quality gain is implied. |
| Change gate timescale | Retain projections and replace $\tau$; old gate outputs and historical weighting generally change immediately. Clear/replay caches. The gate-logit derivative also changes by $1/\tau$. | Prioritize gate gradients/saturation, long-delay retention and conflicting-write behavior; jointly select gate-bias/rate, warm-up and duration. Bigger $\tau$ is not always better because irrelevant history persists. |
| Change gate rank | To increase rank, copy old factors, add random columns to $A$ and zero matching rows to $B$. This exactly retains logits initially; new $B$ rows can learn first, new $A$ columns after them. | Preserve old bias, reset new moments and caches after weight changes. Compare rank increase to equal-budget old-rank tuning; low rank constrains gate-logit dependence, not necessarily the dimension of stored memory. |
| Change head count | Repartitioning changes independent state blocks and per-head normalization. Construct the new head layout, reuse compatible projection arrays only as an initialization, and reset caches/optimizer state. | No function-preserving claim. Compare state size, task loss, memory and wall-clock at equal parameter and tuning budgets. Recheck query scale and normalization widths before rates. |
| Add a block | Initialize internal projections independently; zero both new residual output matrices. The inserted block initially returns its input. Their gradients can be nonzero immediately; internal branches learn after the output matrices move. | Copy old layers unchanged, create zero moments for new weights, and replay caches. Use the pilot's parameter groups and compare extra depth with equal-cost extra training. Deleting a trained nonzero block has no reverse identity guarantee. |
| Replace head LayerNorm with RMSNorm or remove the output gate | These change scale/centering and the nonlinear output path, even with matching shapes. Replace the selected operation, initialize new norm scales to one and discard removed parameters/moments. | Recheck readout scale, peak rate and warm-up before attributing a score to the memory rule. C0 and C1 already represent different choices; their weights require their own wrapper. |
| Extend training contexts | Carry state across chunks; choose full boundary gradients or explicit truncation. Keep weights fixed over the declared accumulation unit. | Retain total token budget for a controlled comparison, then retune schedule if budget changes. Track retrieval by distance alongside position-bucket perplexity and complete update memory. |

For a precise key-width expansion with unchanged residual/value widths and head count, increase each head from $N$ to $N'$. Copy old keys/gate rows, add **zero key projection columns** and independently initialized nonzero query columns. Multiply copied raw-query columns by $\sqrt{N'/N}$ to compensate for the new $1/\sqrt{N'}$ scale. Copy old gate-factor outputs and biases, add ordinary independent gate-output columns and zero biases. New state rows remain zero initially, so old head outputs, head normalization and the whole network function are preserved in real arithmetic after prefix replay. New key columns receive gradients through the new queries and values; new query/gate rows need accumulated nonzero new memory before they can influence the loss. Do not zero both new queries and keys. Reset moments for the changed query array and new parameters under the declared restart policy. Compare the expanded model against equal-budget continuation and a head-count change; cache and core work grow with $N'$, while feed-forward width stays fixed. Shrinking or changing value width does not inherit this guarantee, especially because head normalization changes.

## Specific limits and candidate improvements

### Row decay cannot independently control every stored association

Two associations that use overlapping key coordinates share some forgetting. Row selection is finer than scalar selection, but it does not explicitly identify and replace a retrieved old value. Increasing width may reduce collisions at higher cost; it cannot guarantee arbitrary exact recall.

A concrete **fresh-training research variant** removes the original query-width scaling and normalizes each raw projected key/query by $\max(\|x\|_2,10^{-6})$, computes $S^-_t=\operatorname{Diag}(\alpha_t)S_{t-1}$, sets $\beta_t=\sigma(u_tw_\beta+b_\beta)$, and replaces the write by

$$
e_t=v_t-k_tS^-_t,\qquad S_t=S^-_t+\beta_t k_t^\top e_t,\qquad o_t=q_tS_t.
$$

Use one write gate per head, initialized with zero weights/bias so $\beta=1/2$; retain the declared head/output/residual wrapper and all loss/update/output rules. Initialize the remaining model freshly, with nonzero independent key/query/value maps. Do not claim a pretrained conversion: normalizing keys/queries and changing the write both alter the function. Gradients flow through the retrieved value, normalized key, write gate and old state. The write gate can learn immediately when its correction affects a later read. Compare an otherwise identical normalized additive control that uses $e_t=v_t$; otherwise normalization itself confounds the result. Use the pilot procedure, prioritizing write-gate saturation, correlated-key interference, state norms and recall at equal update/tuning cost.

This is an implementable sequential proposal inspired by targeted-write work, not a reproduction or novelty claim for Gated DeltaNet. The featurewise decay followed by a key-dependent matrix correction no longer fits the original GLA diagonal chunk algorithm. Differentiate this explicit recurrence through time, saving or recomputing states; a new efficient parallel matrix-transition algorithm would require separate work. Reject the proposal if retrieval gains vanish with matched controls or its training cost exceeds the deployment value.

### Add value-coordinate decay when rows alone are insufficient

Appendix C permits $S_t=\operatorname{Diag}(\alpha_t)S_{t-1}\operatorname{Diag}(\beta_t)+k_t^\top v_t$. Introduce a separate low-rank projection for length-$D_v$ logits and let $\beta=\exp(\log\sigma(z_\beta)/\tau_v)$, using $\tau_v=16$ as a declared start. Initialize its first factor randomly, its second factor to zero, and bias to $\operatorname{logit}(0.99^{16})$. Initial column retention is 0.99, so this is an approximate-behavior initialization, not exact preservation: after 100 transitions the additional retention factor is $0.99^{100}\approx0.366$, with a half-life of about 69 transitions. The second factor and bias can learn first; its first factor learns after the second moves. Reuse old parameters, clear caches and reset moments under the pilot policy. The source reports only marginal/no gain from this greater flexibility, so retain a row-only control and prioritize forgetting-rate interactions before adding more capacity.

For a complete chunk construction let $d_j=\sum_{i\leq j}\log\beta_i$, with the earlier $c_j$ for rows. The old-state output is $[(Q_j\odot\exp c_j)S_{\mathrm{in}}]\odot\exp d_j$. A local key/value contribution to output $i$ is $[\sum_fQ_{if}K_{jf}\exp(c_{if}-c_{jf})]\,[V_j\odot\exp(d_i-d_j)]$ for $j\leq i$. The outgoing old state is scaled by $\exp c_C$ on rows and $\exp d_C$ on columns; each write uses row suffix $\exp(c_C-c_j)$ and value suffix $\exp(d_C-d_j)$. Evaluate only nonpositive causal differences or use the sequential recurrence as the reference; do not copy Appendix C's inconsistent final division.

The recurrent backward keeps the same read and write derivatives; first set $S^-_t=\operatorname{Diag}(\alpha_t)S_{t-1}\operatorname{Diag}(\beta_t)$, before the current write. For total state adjoint $R$ (including this token's read), the log-row gradient is the row sum of $R\odot S^-_t$, the log-column gradient is its column sum, and the preceding-state adjoint is $\operatorname{Diag}(\alpha_t)R\operatorname{Diag}(\beta_t)$. Propagate the returned initial-state gradient only for a differentiable supplied initial state; a fixed zero initial state has no trainable parameter. Thus both gates are trainable without undefined operations. Two-sided tiling needs both sets of prefix/suffix factors; row-only kernels cannot be reused unchanged. Reject the extra gate if it only raises cost or destroys useful long-delay retention under equal tuning.

### Preserve an explicit recent-token retrieval path

For exact access within a bounded recent window, insert a new pre-normalized residual softmax-attention block after a chosen existing layer. Project independent queries/keys/values, use scores $q_i k_j^\top/\sqrt{d_h}$, add negative infinity for other documents, future positions and positions outside $\max(t_{\mathrm{start}},i-W+1)\leq j\leq i$, where $W\geq1$ counts the current token, then softmax over permitted keys. Each real query includes itself. Concatenate head outputs and use a **zero-initialized** output projection back to $D$; this initially preserves the old model. Its output matrix learns first; its internal projections learn after that matrix moves. Keep old GLA weights, create new moments, and rebuild both recurrent and window key/value caches.

Choose insertion positions and $W$ from the actual latency/cache budget before comparing; the block has no added positional encoding in this concrete proposal. Train with the same shifted objective and pilot schedule, evaluating retrieval inside and outside the window. Do not apply the GLA chunk recurrence to this softmax branch. Storage now includes the last $W$ projected keys and values per inserted block; processing a token costs attention over that window. Compare equal-budget wider GLA, extra GLA depth and the hybrid. The branch guarantees access to its retained vectors, not perfect learned retrieval or improved task scores. Larger unbounded attention sacrifices bounded decoding memory.

## Remaining gaps and sources

Exact historical token order, optimizer coefficients, per-experiment checkpoint mapping, exact training tokenizer artifact and benchmark prompts remain unrecovered. The two official snapshots differ in normalization, initialization, labels, scaling and state APIs; neither is evidence that all paper experiments ran that exact snapshot. Full source-to-binary kernel correctness, numerical tolerance, timing and training effectiveness remain unverified. None of the proposed adaptations has measured benefit here.

- **P1:** supplied [arXiv revision 6](https://arxiv.org/abs/2312.06635v6), substantive main text and Appendices A–D; all consequential figures, algorithms and tables inspected. Source errors are reconciled above rather than silently copied.
- **C0:** [original standalone repository](https://github.com/berlino/gated_linear_attention/tree/9d83fa0beb21db02309e1c07810864d3f4dc53d6), March 2024 snapshot; its external FLA dependency is unpinned.
- **C1:** [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention/tree/739ef15f97cff06366c97dfdf346f2ceaadf05ce), August 2024 snapshot. Exact retained paths/hashes and partial kernel-inspection scope are recorded in the source manifest.
- **M1:** [Mao, EMNLP 2022](https://aclanthology.org/2022.emnlp-main.697.pdf), Sections 2–3.1 and the surrounding fine-tuning comparison, read for predecessor operations and state-storage assumptions.
- **R1:** [Gated Delta Networks revision 1](https://arxiv.org/html/2412.06464v1), Sections 1–3.1, read for the distinction between decay and targeted correction. Its full method and experiments are outside this report's reconstruction.
- Reused maintained [Linear Attention](linear-attention-2020-autoregressive-transformers.md) and [Mamba-2](mamba2-2024-state-space-duality.md) findings under their recorded limits. No earlier accepted report was changed by this study.

## Review status

Only a complete current version without blocking issues enters the maintained catalog. Documentation acceptance does not establish model correctness, reproduced results, stability, adoption or measured benefit.
