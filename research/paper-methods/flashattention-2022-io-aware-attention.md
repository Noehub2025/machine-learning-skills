# FlashAttention: exact attention through memory-aware execution

## Conclusion and scope

FlashAttention changes how attention is computed and differentiated. It preserves dense softmax attention while avoiding a stored matrix of all query–key interactions. Tiles of scores and probabilities live briefly in fast on-chip memory; an online normalization update combines their contributions, and backward recomputes each needed probability tile. This can reduce both device-memory use and training time even though recomputation adds arithmetic. It does not make dense attention's arithmetic linear in sequence length, remove the inference key/value cache, or improve a fixed model's representational capacity.

The implementable unit here is the attention operation, its backward pass, and its integration into a trainable model. The report also teaches block sparsity, packed sequences, longer contexts, cross-attention and a trainable score bias. Hardware tiling choices and changes to the attention graph are different decisions: the former should preserve the function; the latter usually require adaptation training. All proposed adaptations are untested.

The supplied 34-page manuscript is arXiv:2205.14135v2, revised 23 June 2022, including Appendices A–E. Its cover is dated 24 June. Publication is [NeurIPS 2022](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html). The [supplied-version record](https://arxiv.org/abs/2205.14135v2), source inspection and fresh skill invocation establish the reading scope. Historical code means the official repository at commit [f66603c](https://github.com/Dao-AILab/flash-attention/tree/f66603cb6fa8414705e55985d43672a4a4febbb7), from June 2022, not a current installation recommendation.

## Method coverage

| Part | Treatment and reason |
| --- | --- |
| Dense scaled softmax attention | Reconstructed through online forward, analytical backward, dropout replay, masks and complete output/state contracts. |
| Memory hierarchy and kernel fusion | Explain storage, tile ownership, synchronization and complete cost. Original scheduling is distinguished from later work. A pseudocode loop alone does not guarantee fast execution. |
| Block-sparse extension | Reconstruct Algorithm 5 for a specified block graph, including backward and metadata. Provide an explicit local-plus-global example. Exact historical butterfly experiment configuration remains unrecovered. |
| Training and inference | Keep the surrounding model and objective; teach projection gradients, token-loss normalization, update/resume state, validation and returned model. Include decoding with cached keys and values. |
| BERT, GPT-2, Long Range Arena and document tasks | Preserve consequential recipes and attribution limits. These are applications of the primitive, not new model architectures to invent from incomplete experiment manifests. |
| Later implementations | Use predecessors and later analyses to distinguish memory footprint, traffic, arithmetic and parallel efficiency. No claim of novelty or production suitability for the tutorial extensions. |

## Construction and development

For one sequence and head, let queries, keys and values be $Q,K,V\in\mathbb{R}^{N\times d}$. Each row is one token; $d$ is head width. With fixed score multiplier $\tau=d^{-1/2}$, ordinary attention forms $S=\tau QK^\top$, applies exclusions before row softmax, obtains $P$, and returns $O=PV$. During training, independent inverted dropout multiplies each probability by $Z_{rc}\in\{0,(1-p)^{-1}\}$, with keep probability $1-p$, giving $O=(P\odot Z)V$. A retained probability is not renormalized after dropout. The surrounding projections and residual/feed-forward blocks are inherited from Transformers.

The straightforward implementation writes scores and probabilities to high-bandwidth memory (HBM), the graphics processing unit's (GPU's) large device memory. Fast on-chip static random-access memory (SRAM) is much smaller. The expensive intermediate has $N^2$ entries per head, while inputs and output have only $Nd$ entries. Saving that matrix for backward also extends its lifetime.

[Milakov and Gimelshein, 2018](https://arxiv.org/pdf/1805.02867), Algorithm 3, already combined a running maximum and exponential sum to calculate stable softmax normalization with fewer reads. [Rabe and Staats, December 2021 revision](https://arxiv.org/html/2112.05682v2), Sections 2–5, already showed memory-efficient exact attention, block summaries and checkpointed differentiation. Their small auxiliary-memory claims exclude input/output storage. These precedents prevent attributing either online softmax or exact low-memory attention alone to FlashAttention.

FlashAttention combines those ideas with GPU-sized tiles, a continuously updated output, fused operations and an explicitly derived backward pass that reconstructs probabilities without recomputing every temporary output. The original paper's Appendix B.5 explains these distinctions. Apex's fused multihead attention was also the implementation starting point; fusion itself was not new. Appendix E.4 contrasts its saved attention matrix with FlashAttention's recomputation.

The important design choice is therefore to spend extra matrix multiplication on data already available on chip, avoiding much larger intermediate transfers. The contribution is a complete execution strategy, not an approximation to the softmax kernel.

## What the diagrams establish

All eight figures and Algorithms 0–5 were checked against text and equations; tables were inspected with their comparison conditions. Page numbers below refer to the supplied PDF.

| Location | Read the visual this way | Engineering consequence |
| --- | --- | --- |
| Figure 1, p. 2 | Red outer arrows scan key/value columns; blue inner arrows scan query/output rows. The dotted score matrix is conceptual. The memory pyramid contrasts bandwidth and capacity. | Preserve the original key-outer traversal when teaching Algorithm 1. The total SRAM shown across the GPU is not the storage available to one tile. The right-hand bar is an attention measurement, not whole-model training speed. |
| Algorithm 1, p. 5; Algorithms 2–4, pp. 20–21 | Running maximum, sum and output are rescaled together. Dropout follows the undropped normalization; backward restores its random choices. | A blockwise softmax followed by summation is wrong. Backward needs saved normalization and output, not just the inputs. |
| Figure 2, p. 6 | More arithmetic accompanies less HBM traffic. Increasing tile size eventually stops reducing runtime appreciably. Sparse runtime depends on retained blocks. | Neither fewer floating-point operations nor fewer transfers alone predicts runtime. Tile size must also respect registers, shared memory and parallel occupancy. |
| Figure 3, p. 9 | Runtime uses a logarithmic vertical axis; dense FlashAttention bends upward with sequence length. The memory panel is a different measurement. | Linear storage does not imply linear runtime. Approximate methods can cross below dense runtime. |
| Algorithm 5, p. 25 | The sparse variant skips excluded blocks but preserves normalization over every included block in each row. | Exclusion changes the model; gradient traversal must use the same graph. |
| Figure 4, p. 27 | Validation perplexity curves are plotted against training steps and nearly overlap. | Supports implementation equivalence in those GPT-2 runs; does not prove bitwise identity or a universal convergence guarantee. |
| Figures 5–8, pp. 28–30 | Device, head width, masking and dropout differ. Figure 8 separates combined forward/backward from forward-only. | Preserve the configuration and denominator when interpreting speed. A forward-only gain cannot stand in for training speed. |

The complete visual inventory and source discrepancies are in the supporting record.

## Evidence and possible causes

**The strongest causal account is reduced intermediate traffic with preserved attention semantics.** Figure 2 reports standard versus FlashAttention combined forward/backward at sequence length $1024$, head width $64$, sixteen heads and batch size $64$ on A100: $66.6$ versus $75.2$ billion floating-point operations, $40.3$ versus $4.4$ GB of HBM reads/writes, and $41.7$ versus $7.3$ ms. This supports a traffic explanation under that configuration. Fusion, launch overhead and tile scheduling are also part of the intervention; the table does not separately identify each contribution.

**A stronger predecessor changes the size and even sign of the speed comparison.** Appendix E.4, Table 7, compares Apex fused attention at short sequences. At length $128$, combined runtime is $0.27$ ms for Apex and $0.28$ ms for FlashAttention; at $512$, it is $2.95$ versus $2.81$ ms. FlashAttention's backward is slower in all three listed short-sequence cases. This is consistent with recomputation paying off differently depending on traffic and baseline fusion. It rules out a universal “recomputation is faster” rule.

**Whole training results retain their own scope.** BERT-large reaches the same masked-language-model accuracy target of $72\%$ from the provided MLPerf initialization in $20.0\pm1.5$ versus $17.4\pm1.4$ minutes, averaged over ten runs on eight A100s (Table 1). Appendix E.1 specifies LAMB, learning rate $3.75\times10^{-3}$, batch $448$, at most $7100$ steps and mixed precision. The ratio is about a $1.15$-fold time-to-target speedup, or $13\%$ less time. This does not measure throughput at equal completed work or a fifteen-percentage-point quality gain.

For GPT-2 small, Table 2 gives $9.5$, $4.7$ and $2.7$ days for Hugging Face, Megatron-LM and FlashAttention, respectively, with perplexity $18.2$ in all three. For medium, the times are $21.0$, $11.5$ and $6.9$ days and perplexities $14.2$, $14.3$, $14.3$. These are implementation comparisons, not a kernel-only speed decomposition. Appendix E.2 uses effective batch $512$, $400{,}000$ steps, AdamW, weight decay $0.1$, rates $6\times10^{-4}$ for small and $1.5\times10^{-4}$ for medium, mixed precision, and one shared random OpenWebText validation split. These historical values are not defaults for a different architecture or token budget.

**Longer-context quality is a separate intervention.** Table 4 changes GPT-2 small from $1024$ to $4096$ tokens and perplexity from $18.2$ to $17.5$, while remaining faster than the shorter Megatron baseline. The appendix's effective batch and fixed-step recipe does not establish equal token exposure across those lengths. Both available context and training exposure can matter. Table 5's document results are not monotone: European Court of Human Rights micro-F1 peaks at length $8192$, then drops at $16384$. Longer input can add distractors and change the optimization problem.

Path-X uses transfer from Path-64, changed positional embeddings and extended fine-tuning. Appendix E.3 describes gridwise duplication of positional embeddings, whereas Section 4.2 calls it spatial interpolation. It also adds another $200$ epochs to the selected Path-X model, contributing about four accuracy points. Thus $61.4\%$ Path-X accuracy and $63.1\%$ sparse Path-256 accuracy demonstrate an enabled training pipeline, not an isolated kernel-induced capability. Preserve this unresolved interpolation/duplication distinction when attempting historical reproduction.

**Benchmark rankings have implementation conditions.** Appendix E.6 times only attention, excluding query/key/value projections, with batch $16$, eight heads, width $64$, A100 40 GB, and $100$ timing measurements. Some sparse baselines ran without masking because their backward failed; Local Attention used full rather than half precision. Some missing long-sequence entries are implementation limits, not out-of-memory observations. Memory Table 21 excludes dropout and masks even though the runtime plot includes them. Long Range Arena accuracy can also reuse stronger earlier results when a run could not reproduce them; speed is a geometric mean over tasks. These distinctions prevent treating the figures as matched algorithm rankings.

[FlashAttention-2](https://arxiv.org/abs/2307.08691) subsequently identifies non-matrix arithmetic and work partitioning as additional limits. Its Sections 3.1–3.3 reduce repeated normalization, parallelize query tiles and reduce communication between warps. This supports checking occupancy and synchronization alongside traffic; it does not retroactively isolate the original speedup.

The original Proposition 3 only excludes one uniformly better asymptotic bound over every allowed memory size, using the large-memory endpoint. [Saha and Ye](https://arxiv.org/html/2402.07443v1), Section 1.2, later distinguish large and small cache regimes: with standard matrix multiplication, the bound is $\Theta(\min(N^2d/\sqrt{M},N^2d^2/M))$. FlashAttention's bound is optimal in their large-cache regime, not automatically for every small cache. These are computational-model statements, not latency guarantees on a device.

## Implement the method

### 1. Define the contract before tiling

Start with finite $Q,K,V$, integer sequence lengths and a Boolean eligibility predicate $A(b,h,r,c)$ for batch, head, query and key indices. An allowed pair has score $s_{rc}=\tau q_r k_c^\top$; a disallowed pair contributes zero probability. Use zero-based indices and row vectors. Batch/head dimensions are independent in the original operator. The primary tutorial uses self-attention, equal query/key lengths, positive $d$, fixed $\tau$, and $0\leq p<1$. Later subsections extend this contract explicitly.

Causal self-attention allows $c\leq r$. Padding excludes invalid keys; invalid query outputs are zeroed and excluded from the objective. The final partial tile masks out-of-range entries before any maximum or sum. Never represent exclusion by multiplying a score by zero: zero is a perfectly eligible logit.

Define an all-excluded row as output zero, log-normalizer $-\infty$, and zero input gradients through that row. This is an explicit safe extension of an otherwise undefined softmax, not a claim that the original kernel accepts every empty-row configuration. A genuinely empty example contributes no loss and is omitted from a packed invocation. Do not compute $-\infty-(-\infty)$ and hope a subsequent mask will repair it.

Use higher-precision accumulation for maxima, sums, output accumulation and gradient accumulation. Scores may use low-precision matrix products, but finite inputs can still overflow that product: check or bound its computed result before exponentiation. Stabilizing the exponential cannot repair an already infinite score. Abort an invocation on a nonfinite eligible score or a nonfinite computed summary/output, without returning usable output or backward context; the effective training update then follows its failure policy. Excluded logits and the declared empty-row sentinel are intentional infinities, not failures. Exactness means the same real-arithmetic function; reduction order, intermediate precision and dropout indexing can change floating-point results.

### 2. Derive a tile update

For a query row, the processed keys are summarized by maximum $m$, shifted exponential sum $\ell$ and normalized output $o$. Initialize $m=-\infty$, $\ell=0$, $o=0$. For a new nonempty tile, compute its maximum $\widetilde m$, weights $w_c=\exp(s_c-\widetilde m)$ on eligible entries and zero elsewhere, sum $\widetilde\ell=\sum_c w_c$, and dropped weighted value $u=\sum_c w_cZ_cv_c$.

Let $m'=\max(m,\widetilde m)$, $a=\exp(m-m')$ when $\ell>0$ and $a=0$ otherwise, and $b=\exp(\widetilde m-m')$. Then

$$
\ell'=a\ell+b\widetilde\ell,\qquad
o'=\frac{a\ell o+bu}{\ell'}.
$$

The old contribution is multiplied by its old denominator before being combined. Dropout affects $u$, never $\widetilde\ell$. Skip a tile row with no eligible keys; it leaves the old summary unchanged. Once all tiles finish, save $L=m+\log\ell$ for nonempty rows, where $L$ is the log-sum-exp of the **undropped** logits. Saving $L$ is equivalent to saving final $m,\ell$ for reconstruction; the historical implementation already stores it.

An analytical trace exposes a common bug. Take one query, two scalar values $v_1=2,v_2=8$, equal scores $0,0$, and one key per tile. After the first tile, $(m,\ell,o)=(0,1,2)$. After the second, $(0,2,5)$. Summing independently normalized tile outputs would give $10$, which is wrong. If dropout probability is $1/2$ and only the first key is kept, output is $2$, since its original probability $1/2$ is multiplied by $2$; the denominator remains $2$. If the first key is masked instead, its tile leaves the empty summary unchanged, and the second tile returns $8$.

### 3. Original key-outer forward and storage

The following is original explanatory pseudocode for the paper's traversal, not copied CUDA. Capitalized arrays use the shapes above; a row statistic broadcasts across the tile's value dimension. A tile operation is vectorized over its rows, applying the empty-row branch separately.

~~~text
forward_attention(Q, K, V, eligibility, dropout_probability, invocation_rng):
    initialize O to zero, maximum to -infinity, denominator to zero in device memory
    choose legal query/key tile sizes; allocate only tile-sized score workspace
    for each key tile J, in a fixed order:
        load K[J], V[J] into fast storage
        for each query tile I:
            load Q[I], O[I], maximum[I], denominator[I]
            for i in valid indices of I:
                keys = [j in J within sequence bounds satisfying eligibility(i,j)]
                if keys is empty: continue
                s[j] = multiplier * dot(Q[i],K[j]) for j in keys
                mt = max(s); w[j] = exp(s[j]-mt); lt = sum_j w[j]
                Z[j] = keep(invocation_rng,i,j)/(1-dropout_probability) if dropout else 1
                vt = sum_j w[j]*Z[j]*V[j]
                m = max(maximum[i],mt)
                a = exp(maximum[i]-m) if denominator[i]>0 else 0; b = exp(mt-m)
                l = a*denominator[i] + b*lt
                O[i] = (a*denominator[i]*O[i] + b*vt)/l
                maximum[i],denominator[i] = m,l
            store updated O[I], maximum[I], denominator[I] to device memory
    L[i] = maximum[i]+log(denominator[i]) for rows with denominator[i]>0
    for empty i: O[i]=0; L[i]=-infinity; mark empty for backward
    return O and backward context:
        Q, K, V, O, L, eligibility metadata, multiplier,
        dropout probability, invocation_rng and its indexing convention
~~~

For one row tile $I$ and column tile $J$, score storage is $B_r\times B_c$, query/output storage is $B_r\times d$, and key/value storage is $B_c\times d$. Paper Algorithm 1 chooses $B_c=\lceil M/(4d)\rceil$ and $B_r=\min(B_c,d)$ with $M$ measured in stored elements. This is an asymptotic construction, not a byte-accurate allocator for mixed precision. Actual sizes must account for accumulator precision, double buffers, registers, shared-memory reuse and backward workspace; clip tails and validate occupancy. All device SRAM cannot be assigned to one thread block.

Keep score, mask, exponential, dropout and value multiplication within a fused tile execution. A high-level loop that sends each intermediate to device memory may preserve mathematics while losing the intended traffic reduction. Synchronize cooperating threads before consuming a shared tile and before overwriting its storage. The sequential key-outer schedule has one owner for each output update; independent batch/head work can run concurrently. Parallel key tiles cannot overwrite the same running output without a defined merge.

### 4. Reconstruct backward without saving probabilities

Let $G=\partial\mathcal L/\partial O\in\mathbb R^{N\times d}$ be the upstream gradient. Save the **attention output before the output projection/residual** for this derivative. Define $D_r=\sum_aG_{ra}O_{ra}$, a scalar per query row. Reconstruct each eligible probability with $P_{rc}=\exp(s_{rc}-L_r)$ and set excluded/empty-row entries directly to zero. Let $\widehat P=P\odot Z$ with the same dropout multipliers as forward. Then

$$
\begin{aligned}
\nabla_V&=\widehat P^\top G,&
R&=(GV^\top)\odot Z,\\
E&=P\odot(R-D),&
\nabla_Q&=\tau EK,&
\nabla_K&=\tau E^\top Q .
\end{aligned}
$$

Here $D$ broadcasts over keys, $R$ is the gradient with respect to undropped probabilities, and $E$ is the gradient with respect to scaled logits. The identity $D_r=\sum_cP_{rc}R_{rc}$ still holds with dropout because $O$ already contains that same dropout. A dropped edge can have nonzero logit gradient through normalization of the retained edges; do not simply discard it from $E$.

~~~text
backward_attention(G, saved_context):
    verify the context belongs to this forward and has unchanged inputs and mask metadata
    compute D as the rowwise dot product of G with saved O
    initialize dQ, dK, dV to zero
    for each key tile J, in the original sequential order:
        load K[J], V[J]
        initialize local dK_J and dV_J to zero in accumulator precision
        for each query tile I:
            load Q[I], G[I], L[I], D[I] and current dQ[I]
            reconstruct scaled scores and the same eligibility
            reconstruct P from L only on valid, nonempty rows
            regenerate the exact forward dropout multipliers Z
            accumulate dV_J from transpose(P * Z) times G[I]
            compute R from G[I] times transpose(V[J]), then multiply by Z
            compute E from P times (R minus the row statistic D[I])
            accumulate dQ[I] from multiplier times E times K[J]
            accumulate dK_J from multiplier times transpose(E) times Q[I]
            store dQ[I]
        store dK_J and dV_J
    return dQ, dK, dV; release per-invocation context when no longer needed
~~~

For the dropout trace above and scalar upstream gradient $1$, $P=(1/2,1/2)$, $Z=(2,0)$, $D=2$, and $R=(4,0)$. Thus $E=(1,-1)$, including the dropped second edge. Value gradients are $(1,0)$. This separates a dropout derivative from removing an edge before softmax.

Store a per-invocation random seed and counter allocation, plus a stable mapping from batch/head/query/key indices to counters. Reserve a distinct counter range for each new forward; checkpoint recomputation and backward reuse that invocation's range without advancing the global stream again. In this tutorial, logical pair indexing includes masked positions, so skipping a tile does not shift later random choices. Other mappings are valid if forward and backward agree. Saving only a seed is insufficient when counters, tile order or concurrent calls differ. The historical wrapper saves/restores CUDA random state around backward; this is evidence of replay intent, not a requirement to mutate a global generator in a new design.

Backward has five principal tile matrix products, including the recomputed query–key product, versus two in forward. It also has gradient reductions and writes. If key tiles are parallelized, their contributions to the same query gradient need atomic accumulation or separately stored partial gradients followed by an ordered reduction. The latter can use substantially more memory. Keep the sequential tutorial baseline until those ownership rules are defined; changing traversal can also change reproducibility.

### 5. Connect the primitive to learning and final outputs

For input hidden rows $X\in\mathbb R^{T\times D_{\mathrm{model}}}$ across valid tokens, compute raw projections $[Q_0,K_0,V_0]=XW_{\mathrm{qkv}}+b_{\mathrm{qkv}}$, split into heads, and apply the host's position or other intervening transformations to obtain the actual attention inputs $Q,K,V$. Apply attention, concatenate its head outputs into $C$, and compute $Y=CW_o+b_o$. Projection weights have shapes $D_{\mathrm{model}}\times3D_{\mathrm{model}}$ and $D_{\mathrm{model}}\times D_{\mathrm{model}}$, with $D_{\mathrm{model}}=Hd$. Preserve the host's normalization, residual order and transformations.

Gradients through concatenation/splitting are inverse reshapes; $\nabla_{W_o}=C^\top\nabla_Y$ and $\nabla_C=\nabla_YW_o^\top$. Attention backward returns derivatives with respect to $Q,K,V$. **Differentiate every intervening host transformation before obtaining gradients of $Q_0,K_0,V_0$.** Automatic differentiation through the preserved transform is one valid route. For a fixed row-vector rotation $q=q_0R_r$, the raw derivative is $g_{q_0}=g_qR_r^\top$; apply the corresponding key rotation at the original key position. With $R_r=\left[\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right]$ and $g_q=(1,0)$, the raw derivative is $(0,1)$, not $(1,0)$. Preserve gradients into any learned transformation parameters as well. Fixed position identifiers receive no gradient.

Only then concatenate the raw-projection gradients into $G_{\mathrm{qkv}}$; $\nabla_{W_{\mathrm{qkv}}}=X^\top G_{\mathrm{qkv}}$ and $\nabla_X=G_{\mathrm{qkv}}W_{\mathrm{qkv}}^\top$, plus any residual-path contribution. Bias gradients sum over token rows. No gradient flows into lengths, masks, random choices or the fixed scale. Packing preserves the original transform identifiers for both forward and backward; inference caches store the already transformed keys and do not apply that transformation again.

For a concrete causal-language-model integration, token $x_r$ predicts $x_{r+1}$. Keep document boundaries and positional indices; never allow attention across unrelated documents merely because they share a packed buffer. With vocabulary logits $z_r$ from the host model, minimize the sum of negative log probabilities divided by the total number of valid target tokens. Mask padding and targets that cross document boundaries. Compute stable log-softmax, not the logarithm of rounded probabilities.

For gradient accumulation, divide all microbatch loss sums by the **same effective-update token count**. Across workers, sum gradients and token counts; if the communication primitive averages gradients, compensate for that factor exactly once. Averaging each microbatch's mean gives a different objective when token counts differ. Skip an effective update with zero valid targets before division.

~~~text
training_update(effective_batch, committed_model_and_optimizer_state):
    establish valid targets and their total count across microbatches and workers
    if count is zero: return unchanged state with a no-target status
    clear accumulated gradients
    for each microbatch:
        run the existing model with tiled attention and fresh invocation random contexts
        accumulate backward from token-loss sum divided by the total target count
        release contexts after backward, or retain their random identity for checkpoint replay
    synchronize gradients once; undo loss scaling if used; check finite loss and gradients
    clip only if the host recipe specifies it
    form the proposed optimizer update, moments and derived learning-rate state
    check proposed parameters and optimizer state before committing
    on failure: discard this update; keep the last valid parameters and moments;
                record failure, clear gradients and follow the declared scaler/retry policy
    on success: commit parameters and optimizer state, advance the successful-update counter
    validate at the declared interval with attention dropout disabled
    select the checkpoint with lowest finite validation token-loss mean;
        on ties keep the earlier checkpoint
~~~

For a newly written tutorial host using Adam with decoupled weight decay (AdamW), moments start at zero and the successful-update counter starts at zero. For each parameter group, define $\eta_g(t)=m_g\eta_{\mathrm{peak}}s(t)$ and its decay coefficient $\lambda_g$. With gradient $g_t$, use $a_t=\beta_1a_{t-1}+(1-\beta_1)g_t$ and $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$, and propose $\theta_t=(1-\eta_g(t)\lambda_g)\theta_{t-1}-\eta_g(t)\widehat a_t/(\sqrt{\widehat v_t}+\epsilon)$. For a parameter being updated, bias correction uses its proposed next moment age $u=u_{\mathrm{committed}}+1$: $\widehat a=a/(1-\beta_1^u)$ and $\widehat v=v/(1-\beta_2^u)$. On a successful update, increment the age of each parameter actually updated, including a present zero gradient; frozen parameters and parameters with no gradient retain their weights, moments and age. Initially all active parameters have $u=t$; added parameters start at $u=0$ before their first update, while the global schedule continues. Parameters, moments and ages commit together. An explicit warmup/cosine choice is $s(t)=t/W$ for $t\leq W$, followed by $\rho+(1-\rho)[1+\cos(\pi(t-W)/(T_{\mathrm{end}}-W))]/2$; $0\leq W<T_{\mathrm{end}}$, and omit the first branch when $W=0$. These are tutorial definitions, not recovered GPT-2 scheduler details. Match or select peak rate, duration and floor using the host's validated recipe.

Checkpoint model weights, optimizer moments/groups and per-parameter ages, successful step, schedule definition, loss-scaling state, random streams, data position and selected-validation metadata. On a skipped mixed-precision update, the tutorial consumes the data and its random draws, changes the scaler as declared, and does not advance optimizer/scheduler time. Exact resumption requires the same policy. If validating proposed parameters requires a copy, budget the extra parameter/moment storage, or retain a restorable committed snapshot before mutation. No “finite gradient” test guarantees the proposed update is finite.

At termination return the selected finite checkpoint, tokenizer/input schema, positional/mask conventions, model configuration, validation score and failure status. If none was valid, return no selected model and the last recoverable state; do not silently label the latest weights best. Teacher-forced validation aggregates token-loss sums and counts over the whole split. Perplexity is the exponential of that mean, not an average of per-batch perplexities. Inference disables dropout and gradients and returns vocabulary probabilities or generated token IDs under a declared decoding rule. An example deterministic rule is greedy selection with the smallest token ID on ties, stopping at end-of-sequence or a fixed limit.

These host contracts are sufficient to connect the attention implementation to learning. They do not reconstruct every original tokenizer, augmentation or optimizer default. Swapping a validated host's attention kernel does not require replacing that host's optimizer with this illustrative one.

### 6. Read the historical interface narrowly

The inspected Python interface accepts packed self-attention input with shape $(T,3,H,d)$, cumulative sequence offsets, maximum length, dropout and a causal flag. The higher-level padded wrapper packs valid rows and scatters outputs back into zero-filled padding. The C++ interface supports head widths $16,32,64,128$; backward at $128$ requires its SM80 path, while the high-level multihead wrapper accepts only $16,32,64$. The inner `FlashAttention` wrapper rejects arbitrary attention masks, but the high-level `FlashMHA` accepts its `attn_mask` argument without forwarding or checking it: that mask is silently ignored. The block-sparse inner/multihead pair has the same distinction. Requests for attention weights are rejected. Validate eligibility at the actual entry point; passing arbitrary masks, positional bias or cross-attention through these wrappers is not established by the paper's general algebra.

The normal path saves output and log-normalizers without a dense probability tensor. The debug path explicitly allocates a square score-shaped return buffer and ignores gradients into its auxiliary returns. Do not use that path as a differentiable attention-map loss, or retain its memory claim. The block-sparse mask converter rejects causal conversion, uses fixed rectangular block units, and pads per-column row-index lists to the full row count. Its metadata is not inherently linear in sequence length. These are pinned-release limitations, not claims about current packages.

## Use and adapt the method

### Choose the mapping before choosing the kernel

| Scenario | Objects, objective and output | Conditions and changes |
| --- | --- | --- |
| Existing text or image Transformer | Tokens/patches already produce $Q,K,V$; preserve language/classification objective and logits. | Best candidate for function-preserving replacement. Copy all projections and host state; match scale, positions, exclusions and dropout semantics. |
| Variable-length sensor sequences | Each valid timestamp is a row; predict a per-sequence target after the host's declared pooling. | Pack only valid rows, preserve times and segment IDs, and scatter gradients. For regression use the same target normalization and mean-squared-error reduction as the baseline. Attention speed does not validate the sensor encoding. |
| Image-to-text cross-attention | Text rows are queries; image patches are keys/values; output remains one vector per text query. | Separate query and key lengths/offsets and position systems. Image keys are usually all eligible; a text causal flag is not automatically appropriate. Requires an extended interface. |
| Autoregressive decoding | One new query attends to previous cached keys/values; return next-token logits and an enlarged cache. | Keep absolute positions, append each new key/value once, and attend only within the same sequence. Work per token remains proportional to cache length. |
| Arbitrary graph message passing | Nodes/edges may require edge-dependent values, sums, degree normalization or nonlinear messages. | Invalid as an automatic replacement: shape-compatible dot-product attention need not preserve the graph operator. Dense graph biases can also remain quadratic storage. First specify the actual message and normalization contract. |

### A. Replace execution without changing the learned architecture

Copy query/key/value and output projections, biases, normalization parameters, positional state, optimizer moments and scheduler time unchanged. There are no new learned attention parameters to initialize. Keep the old objective, global token batch, peak rate, warmup and remaining schedule initially. In exact arithmetic the initial output and gradients match when scores, allowed pairs and dropout multipliers match; finite precision and a different random mapping weaken this to a numerical/statistical comparison.

The first diagnostic order is operator output, input/projection gradients, then an entire optimizer update under matched state. Check partial tiles, unequal lengths, all-excluded rows, causal boundaries and dropout. Only then investigate loss-curve or quality differences. Lowering the learning rate should not be used to conceal a wrong scale or mask. Compare the original host, the tiled host under the same recipe, and any subsequently retuned host at matched token and tuning budgets. There is no mechanism-based reason to invent a new warmup solely because intermediate storage changed.

### B. Change tile scheduling and precision

Retain all learned and optimizer state. Initialize only temporary summaries and accumulators afresh for each invocation. Tile dimensions affect storage and scheduling, not model width. Select among legal tiles using complete forward/backward time and peak memory for the actual batch/head/length distribution. Include packing and any gradient reduction; a faster forward can have slower backward. Hold the training recipe fixed while checking numerical agreement.

An independently derived query-owned alternative keeps an unnormalized numerator $U$ on chip, initialized to zero alongside $\ell=0,m=-\infty$. For each nonempty tile row use $m'=\max(m,\widetilde m)$, $a=\exp(m-m')$ with the empty-state branch, and weights $W=\exp(S-m')$ on eligible pairs. Update $\ell'=a\ell+\operatorname{rowsum}(W)$ and $U'=aU+(W\odot Z)V_J$; divide once at the end, $O=U/\ell$, only for nonempty rows. Empty rows retain the declared zero output and log-normalizer sentinel. Each query tile owns its output and can run independently. This follows directly from the summary invariant above. Later FlashAttention-2 uses this style of reduced rescaling and query parallelism; it is not a new proposal here.

Changing accumulator precision is different: it changes rounding and overflow behavior. Keep the score scale, check computed finite scores before exponentials, and compare outputs/gradients across long rows and large magnitudes before adjusting the learning rate. Reducing precision has no unconditional function-preservation guarantee. Do not assume the same forward tile fits the larger backward working set.

### C. Pack sequences without changing the participants

For lengths $n_b$, store offsets $c_0=0$, $c_{b+1}=c_b+n_b$. Gather valid rows in sequence order, process each interval $[c_b,c_{b+1})$ separately, then scatter back using saved original indices. Gradients apply the inverse gather/scatter. Never compute attention on the concatenation as if it were one sequence. For lengths $3$ and $1$, offsets are $(0,3,4)$; packed query index $3$ belongs to the second example and can attend only key index $3$ in self-attention, not keys $0,1,2$.

Preserve positional identifiers when padding has holes or left padding. Compute position-dependent query/key transformations using those identifiers, not blindly using packed offsets. For causal eligibility compare original time positions within the same sequence. With full self-attention, packing preserves valid-token outputs; losses and pooling must ignore the scattered zero padding. With block sparsity, packing can change which tokens share a block: build the graph from preserved identities or explicitly accept a changed operator.

No weights or optimizer state change. Keep token-normalized loss and effective token batch fixed; retune data loading or microbatch sizes only after equivalence. Removing padding can change the number of examples per update if batching is redesigned; that is a training change with its own schedule comparison.

### D. Increase context or change the attention graph

Longer sequences preserve projection shapes but add keys to softmax denominators and may exceed position representations. Reuse projections and old positional parameters; define new positions explicitly. The supplied paper's document-classification transfer repeats RoBERTa positional embeddings (Section 4.2, p. 9). A concrete extension of that mechanism copies old rows exactly and initializes new rows by repeating the old table periodically. This preserves old-length inputs but not longer-input behavior, aliases distant positions initially, and is not a universal good extrapolator. The following optimizer policy is a proposal, not a recovered historical recipe: keep old and new rows in separate parameter tensors, dispatch position lookup to the appropriate tensor, retain old moments and ages, and initialize new moments and ages at zero. Concatenate the tables for inference export. New rows receive distinct gradients through their different token contexts; if symmetry in data prevents differentiation, initialization alone does not solve it.

Start with the established peak rate for unchanged parameters, a separately tracked new-position group, and a finite continuation budget. Select the new group's rate by position-gradient and update magnitudes relative to the retained table; compare frozen-old-table and joint-training starts. If updates or loss spike when longer examples arrive, first check positions, mask alignment and token-loss scaling, then consider a transition warmup or smaller peak. Define the schedule in successful updates or processed tokens, and keep that unit fixed. Shortening a run requires a new decay endpoint rather than simply cutting off the original schedule. Compare old context/original recipe, new context/original recipe, and new context with targeted retuning; use equal token exposure as well as equal wall-clock budgets.

For block-sparse attention, define a block graph before kernel execution. A concrete proposed bidirectional graph uses square token blocks of size $B$, local radius $w$ in block units, and a small declared set $G$ of global block indices. Allow block pair $(i,j)$ when $|i-j|\leq w$, $i\in G$ or $j\in G$. Include the diagonal; intersect with token-level padding. This is a reproducible local/global example, not the paper's unrecovered butterfly configuration.

~~~text
build_graph(number_of_blocks, radius, global_blocks):
    validate global indices and nonnegative radius
    for each key block J:
        if J is global: enumerate every query block once in order
        otherwise: merge the clipped local query interval with sorted global indices
                   remove duplicates during this ordered merge
        store that list and its offset in a compact column adjacency structure
sparse_forward_or_backward:
    use the dense tiled procedure, but visit only stored block pairs
    keep one normalization across all eligible keys of a query
    in backward, use exactly the saved graph and regenerate dropout by logical pair ID
~~~

This graph is fixed, not differentiated. Copy dense model weights, but output is generally changed immediately because excluded keys leave the denominator. There are no new learned kernel weights; existing projections receive gradients under the new graph on the first step. Fine-tune with the same recipe as a direct-replacement baseline, then prioritize graph connectivity/radius before rate and duration. Diagnose long-range-task degradation against a denser graph at matched training effort. Lower loss after extra tuning does not prove that a lost interaction was restored. The graph stores $O(T_b(1+w+|G|))$ edges for $T_b$ blocks when $|G|$ is small. After sorting global indices once, construction takes work proportional to those edges, including the diagonal at zero radius. Each retained block costs $O(B^2d)$ attention arithmetic in forward and similar-order backward work, with partial tails masked. Do not materialize a square Boolean matrix or scan every block pair to generate adjacency.

### E. Cross-attention, decoding and a trainable bias

For cross-attention use $Q\in\mathbb R^{N_q\times d}$ and $K,V\in\mathbb R^{N_k\times d}$. Query summaries have length $N_q$; key loops have length $N_k$; backward returns the corresponding unequal shapes. Supply separate sequence offsets and eligibility. For cached decoding with a prefix of length $p_0$ and a new query chunk, query row $r$ has absolute position $p_0+r$ and can attend to keys at positions $c\leq p_0+r$. For one query after a three-token prefix, all four keys including the new token are eligible. Using $c\leq r$ with local query index zero would wrongly retain only the first key.

At each layer, compute and position-transform new keys/queries once; append keys/values to that layer's cache once. Do not append again when replaying the same forward. Training teacher forcing normally has no persistent inference cache; truncated streaming training must explicitly state whether gradients through old cached states are detached. This execution extension assumes an already specified cross-attention or causal host layer; reuse its source/target projections and optimizer state. Adding an entirely new cross-attention layer is a separate architecture change. The inference proposal detaches the whole cache because it runs without gradients. Cache identity includes model version and positional conventions; invalidate it after weights or positions change. Standard same-layer caching also assumes earlier hidden states are causal, so future tokens cannot change their stored keys.

An optional score-bias extension addresses spatial or temporal structure without a dense bias array. Let $r_{rc}\in\mathbb R^k$ be a small, fixed feature vector computed from pair coordinates, for example signed time difference and its absolute value divided by a fixed positive time unit, and add $b_{rc}=w_h^\top r_{rc}$ to scaled scores **before** masking and softmax. Generate these features per tile. Initialize each head's new $w_h=0$ so the initial function matches the unbiased model; copy all old weights. Backward adds $\nabla_{w_h}=\sum_{r,c}E_{rc}r_{rc}$ over eligible pairs; no score multiplier is applied to this bias derivative. The existing query/key derivatives still include $\tau$.

Unlike a zero-gated branch, the new linear bias weights can receive nonzero gradients immediately, provided features vary across eligible keys and the task supplies a relevant gradient. A feature constant across every key in a row cancels under softmax and has zero effective gradient. Give the new group zero moments and moment age, keep the old group state, and choose its rate from bias-logit changes relative to content logits. Compare unchanged recipe and a targeted warmup/rate adjustment. If $r$ is instead produced by a trainable feature network, zero $w_h$ blocks that network's initial gradient; either accept the staged onset explicitly or initialize a small nonzero final weight and relinquish exact preservation.

Dense pair-feature evaluation adds $O(N_qN_kk)$ work per head in forward and backward, with $O(Hk)$ learned weights and corresponding gradients/moments. Tilewise feature storage is $O(B_rB_ck)$ if materialized; generate one feature at a time to reduce that workspace. A learned feature producer adds its own activations, parameters and backward cost. This bias proposal is implementable algebra, not functionality verified in the historical wrapper. An arbitrary trainable $N_q\times N_k$ bias needs both its own storage and gradients; attention fusion does not remove that quadratic state.

## Specific limits and candidate improvements

**Dense work remains quadratic.** For fixed head width and hardware, forward costs $O(N^2d)$, and backward adds a similar-order workload. The paper's HBM traffic bound is $\Theta(N^2d^2/M)$ for $d\leq M\leq Nd$, plus the unavoidable input/output boundary; its “subquadratic” traffic language must not be read as subquadratic growth in $N$ with fixed $M,d$. Auxiliary softmax state is $O(N)$, while saved inputs/outputs, gradients and projection activations remain $O(Nd)$ per head. The host also stores parameters, optimizer moments, feed-forward activations and validation/checkpoint state. A dense external mask or debug probability return can restore quadratic storage.

**Removing edges reduces work by changing information access.** The local/global graph above is one concrete remedy; the maintained [BigBird report](bigbird-2020-sparse-attention.md) supplies a separately reviewed sparse-attention alternative. Choose it only when the task's needed interactions can be reached within the available layers. A long-range failure under a sparse graph is an operational limitation, not merely missing evidence. The [Performer report](performer-2021-random-feature-attention.md) instead changes the computation through random-feature approximation, with different numerical and fidelity obligations. Neither is a free speed flag on exact dense attention.

**Incomplete parallel occupancy can dominate even after reducing traffic.** The query-owned numerator update above remedies output ownership and exposes query parallelism. It can reread keys/values more often, and backward still needs a safe query-gradient reduction. Reject it for a target configuration if complete update time or memory worsens despite a faster forward. This is an execution improvement to evaluate, not a new learned mechanism; retain initialization and training settings.

**Exact all-pair outputs have an unavoidable output-size cost.** If a downstream loss requires every attention probability, returning the full matrix costs $O(N^2)$ memory regardless of how probabilities were computed. A concrete alternative is to stream a specified reduction. For example, to add a mean penalty $\gamma\sum_{r,c}P_{rc}^2/N_{\mathrm{valid}}$ over eligible probabilities, accumulate its scalar value tilewise using saved $L$. In backward add $2\gamma P/N_{\mathrm{valid}}$ to $R$, and replace $D$ by $\operatorname{rowsum}(P\odot R)$ including that contribution. Compute its extra row sum in a separate streamed pass; the shortcut $G\cdot O$ alone no longer suffices. Here $N_{\mathrm{valid}}$ counts nonempty, valid query rows over the effective batch and all penalized heads; skip the penalty if that count is zero. This derivation changes the objective and adds probability reconstruction work. Retain model/optimizer state, use $\gamma=0$ as the unchanged-objective baseline, and select a nonnegative coefficient using held-out task performance and the added gradient magnitude. Keep the original schedule first; retune only against equal-budget controls if the added gradient changes update scales. It removes the need to return the matrix but cannot satisfy consumers that need every entry simultaneously.

**Model growth is not tile growth.** Changing head width, number of heads, depth or projection parameterization changes the learned function, scaling and optimizer state. This report prioritizes execution, context, graph and bias changes because they directly use the innovation. It does not claim exact checkpoint conversion for arbitrary resizing; the host architecture needs a separate parameter mapping and initialization design. Simply setting a new tile size cannot implement a wider model.

**Portability depends on the memory and compute system.** The historical release's supported dimensions and devices are narrower than the algebra. Compilers, asynchronous schedules and hardware-specific kernels are possible implementation routes, but no particular current runtime was installed or validated here. A concrete adoption comparison must include complete optimizer updates, variable-length packing, validation, cached decoding if used, device synchronization and any host-to-device traffic. Saving attention memory may allow a different batch size, but that new training regime needs its own comparison.

## Remaining gaps and sources

The core operation, dropout derivative and proposed extensions are specified without requiring model execution. Exact historical butterfly layout parameters, all experiment launch manifests, the Path-X positional-transfer discrepancy and every delegated library default remain unresolved. They limit score/job reproduction, not the defined dense or specified sparse operator. No task accuracy, numerical tolerance, memory measurement or speedup has been reproduced.

Primary sources are the supplied manuscript, its [version page](https://arxiv.org/abs/2205.14135v2), [official pinned implementation](https://github.com/Dao-AILab/flash-attention/tree/f66603cb6fa8414705e55985d43672a4a4febbb7), [online softmax predecessor](https://arxiv.org/pdf/1805.02867), [memory-efficient attention predecessor](https://arxiv.org/html/2112.05682v2), [FlashAttention-2](https://arxiv.org/abs/2307.08691), and [later I/O analysis](https://arxiv.org/html/2402.07443v1).

## Review status

Document acceptance does not establish successful implementation, measured speed or model effectiveness.
