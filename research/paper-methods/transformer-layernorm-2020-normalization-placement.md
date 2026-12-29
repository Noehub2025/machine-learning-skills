# Layer normalization placement and warmup in Transformers

## Conclusion and scope

Xiong et al. compare two existing Transformer designs. Post-LN normalizes the **sum** of each residual connection and its branch. Pre-LN normalizes the **input to the branch**, adds the branch output to the unnormalized residual stream, and applies a separate normalization at the top of the stack. Under a simplified initialization model, the authors obtain a depth-dependent upper bound on the gradient of the last feed-forward output matrix in Pre-LN. Their translation and language-pretraining experiments show that selected Pre-LN recipes could start at their chosen learning rate without an initial ramp. The paper's contribution is the analysis and the controlled investigation of early training; the placement itself predates the study. [ICML 2020 paper, §§1–4](https://proceedings.mlr.press/v119/xiong20b/xiong20b.pdf)

## Method coverage

| Operation | What changes |
| --- | --- |
| Residual attention and feed-forward branches | The attention calculation and learned maps can have the same shapes in both variants. The placement of each distinct LayerNorm changes its input and the shortcut derivative. |
| Top of stack | Pre-LN adds a final LayerNorm before the prediction head. An encoder–decoder implementation can also normalize the finished Pre-LN encoder memory before decoder cross-attention. |
| Early optimization | Schedule the rate actually used for each update. A no-warmup trial can still have subsequent decay. Changing warmup duration, peak and decay shape changes the entire rate trajectory. |
| Theorem and empirical probe | The theorem controls one matrix-gradient norm under specific assumptions. The empirical measurement averages gradients elementwise over minibatches before computing matrix norms. |
| Trained checkpoint | Moving a norm changes the function immediately in general. A transfer procedure must specify the final normalization, copied parameters, optimizer state and what output is initially preserved. |

## Construction and development

For a residual branch $F$ and a per-token LayerNorm $N$, Post-LN computes $N(x+F(x))$. Pre-LN computes $x+F(N(x))$. For a single token and a fixed differentiable branch, their Jacobians are $J_N(x+F(x))(I+J_F(x))$ and $I+J_F(N(x))J_N(x)$ respectively. In the first expression the normalization also acts on the shortcut gradient. The second expression retains a direct identity term at each block; the network still has a final normalization and a downstream loss. The earlier Transformer used Post-LN. Pre-LN was already in prior Transformer implementations and studies, including Nguyen and Salazar's low-resource translation work. Xiong et al. isolate placement as one explanation for differences in the warmup requirement. [Paper, §2 and Table 1](https://proceedings.mlr.press/v119/xiong20b/xiong20b.pdf) · [Nguyen and Salazar, 2019](https://aclanthology.org/2019.iwslt-1.17/)

**What Theorem 1 bounds.** Let $L$ be stack depth, $d$ hidden width, and $W^{2,L}$ the second matrix that projects the last block's feed-forward hidden activations back to model width. Let $\widetilde{\mathcal L}$ be the average prediction loss over the sequence positions. At initialization, Theorem 1 reports the following upper bounds on the Frobenius norm, which is the square root of the sum of squared matrix entries:

$$
\left\|\frac{\partial\widetilde{\mathcal L}}{\partial W^{2,L}}\right\|_F
\le O(d\sqrt{\ln d})\quad\text{for Post-LN},\qquad
\left\|\frac{\partial\widetilde{\mathcal L}}{\partial W^{2,L}}\right\|_F
\le O\!\left(d\sqrt{\frac{\ln d}{L}}\right)\quad\text{for Pre-LN}.
$$

The analysis uses single-head, square $d\times d$ attention and feed-forward matrices, zero query/key matrices (hence uniform attention at initialization), Gaussian inputs and independent Xavier-normal draws for the other analyzed weight matrices. Biases start at zero, and LayerNorm uses unit gain and zero offset. The analysis assumes bounded relevant derivatives and concentration of the squared norms of the final pre-normalization hidden vectors. Specifically, the paper calls a nonnegative $Z$ $(\epsilon,\delta)$-bounded when $(Z-\mathbb EZ)/\mathbb EZ\le\epsilon$ with probability at least $1-\delta$. Its printed conclusion states probability at least $0.99-\delta-\epsilon/(0.9+\epsilon)$ under the stated assumptions. Two steps in the published proof require additional control. In supplementary Eq. 27 the ideal normalization Jacobian has denominator $\lVert Px\rVert_2$, where $P=I-\mathbf1\mathbf1^\top/d$ centers the vector. Eq. 28 replaces this by $\lVert x\rVert_2$. At $x=C\mathbf1+(-1,0,1)$ the Jacobian stretches the tangent direction $(1,-2,1)$ by $\sqrt{3/2}$ for every $C$, even as $\sqrt3/\lVert x\rVert_2$ approaches zero. A high-probability lower bound on the **centered** norm, or an argument relating it to the raw norm in this random model, is needed. In supplementary Eqs. 40–43 and 51, the proof uses an absolute-deviation event and a lower-tail inequality whose lemma assumes an almost-sure upper bound. The printed definition controls only an upper deviation with high probability. For example, a variable equal to zero with probability 0.99 and 100 otherwise has mean one and satisfies that definition with $\epsilon=0.1,\delta=0.01$, yet no high-probability positive lower bound follows. A suitable lower-tail estimate under the actual model, or a justified conditioning argument with tail control, would address this step. These examples identify limits of the printed derivation; they do not disprove the reported gradient scaling in the model. The two upper bounds do not order every realized pair of gradients, establish a matching Post-LN lower bound, or imply that arbitrary no-warmup learning rates converge. [Theorem 1 and Definition 1](https://proceedings.mlr.press/v119/xiong20b/xiong20b.pdf) · [Supplement, proofs](https://proceedings.mlr.press/v119/xiong20b/xiong20b-supp.pdf)

The mechanism uses a difference in *where* the norm grows. For Post-LN, Lemma 2 gives an expected squared norm $3d/2$ immediately before the block's second normalization. The normalized block output itself has squared norm $d$ in the idealized model. For Pre-LN, the authors bound the expected squared norm of the residual stream at layer $l$ between $(1+l/2)d$ and $(1+3l/2)d$. The derivative of the final normalization attenuates gradients when the spread of that growing stream increases. For real LayerNorm this spread is measured after centering: adding a large common offset alone cannot shrink the Jacobian. The formal proof addresses the final feed-forward matrix. Results about other layers are preliminary analysis and measurements. [§3.3, Lemmas 1–3](https://proceedings.mlr.press/v119/xiong20b/xiong20b.pdf)

## What the diagrams establish

Figure 1 shows two branches per illustrated layer. In Post-LN the green normalization box lies above each addition. In Pre-LN the green box feeds attention or the feed-forward map and the vertical shortcut runs directly to each addition. Table 1 specifies the final Pre-LN operation, which is outside the repeating diagram. Figure 2 varies the learning rate and warmup of **Post-LN** on IWSLT. At 500 warmup steps the two Adam peak rates produce very different BLEU curves. This makes the pair of rate and duration consequential. The supplementary small-rate curve shows that Post-LN can make progress without warmup at $10^{-4}$, reaching validation loss around 4.3 in 27 epochs; progress is slower than with the well-tuned warmup. [Figures 1–2 and Table 1](https://proceedings.mlr.press/v119/xiong20b/xiong20b.pdf) · [Supplement §8 and final-page figure](https://proceedings.mlr.press/v119/xiong20b/xiong20b-supp.pdf)

Figure 3(a,b) shows the norm of the expected gradients for the six feed-forward input and output matrices. The bars for freshly initialized Post-LN increase toward the top; its post-warmup bars are much smaller. The Pre-LN bars are comparatively level. Panels (c,d) measure only the final output matrix as depth increases from 6–6 to 14–14 encoder–decoder layers. The axes have different scales. Post-LN stays near 1.6 while Pre-LN declines. The general-model experiments repeat over ten initialization seeds. The paper also reports an empirical $(0.1,0.125)$ concentration observation. Neither a finite collection of minibatches nor these ten seeds proves the theorem's assumptions for all models. [§3.4 and Figure 3](https://proceedings.mlr.press/v119/xiong20b/xiong20b.pdf)

Figure 4 compares validation loss and BLEU against **epochs**, under architecture-specific schedules. The IWSLT Pre-LN ninth checkpoint approximately matches the Post-LN fifteenth. Figure 5(a) places the orange Pre-LN curve below the blue Post-LN curve at common BERT update counts. The §4.2 text assigns a loss of 1.69 at 500,000 updates to Post-LN and a similar loss at 700,000 to Pre-LN; those model labels reverse the ordering in the plotted curves and contradict the accompanying speedup interpretation. The chart supports earlier attainment by Pre-LN in this comparison. Treat the quoted 40% and its denominator as unresolved, and keep update counts distinct from wall-clock speed. Figures 5(b,c) show validation accuracy on MRPC and RTE across checkpoints, with uncertainty over fine-tuning seeds. [Figures 4–5 and §4.2](https://proceedings.mlr.press/v119/xiong20b/xiong20b.pdf)

## Evidence and possible causes

| Comparison | What ran and what follows |
| --- | --- |
| IWSLT14 German–English Post-LN warmup sweep | Adam with $(\beta_1,\beta_2)=(0.9,0.98)$, peak $5\times10^{-4}$ or $10^{-3}$, and ramp lengths 1 (paper's no-warmup convention), 500 or 4,000. The best no-warmup score reported is 8.45 BLEU against around 34 with warmup. At 500 steps the respective peaks yield 31.16 and 2.77. Plain SGD at $10^{-3}$ or $5\times10^{-3}$ also benefited from warmup, although its absolute performance was worse. This challenges an explanation confined to Adam's early adaptive variance. |
| IWSLT14 placement comparison | Six encoder and six decoder layers, width 512, four heads, feed-forward width 1,024, dropout 0.1, 4,096 tokens per batch, about 153k/7k/7k training/validation/test pairs. Pre-LN starts at $5\times10^{-4}$ and multiplies by 0.1 at epoch 8. Post-LN warms up for 4,000 steps to the same peak then uses inverse-square-root decay. Rectified Adam with linear decay can train Post-LN without warmup here. Its curve did not erase the observed Pre-LN advantage in the displayed comparisons. |
| WMT14 English–German | About 4.5 million pairs, six layers on each side, width 512 and eight heads, 8,192 tokens per GPU on 16 P40s. Pre-LN starts at $7\times10^{-4}$ or $1.5\times10^{-3}$, changes rate at epoch 6 then uses inverse-square-root decay. Post-LN uses matched peaks after a 4,000-step ramp. The paper does not specify the epoch-6 jump factor. The curve shows competitive final scores and earlier progress in the tested runs. |
| BERT pretraining | Twelve encoder layers, width 768, twelve heads; roughly 3.4 billion words from Wikipedia and a separately collected book corpus with a 199:1 document split. Post-LN has a 10,000-step warmup to $10^{-4}$. Pre-LN starts at $3\times10^{-4}$ with linear decay and no warmup. The authors report divergence for Post-LN at the larger rate. The peak, ramp and placement all change. The study does not establish that moving LayerNorm alone causes the entire gap. |
| Downstream fine-tuning | MRPC paraphrase and RTE entailment accuracy on validation data. The supplement reports batches 16/32, rate search $10^{-5}$ to $10^{-4}$, 3–8 epochs, six seeds and 95% confidence intervals. Repeated fine-tuning seeds do not measure variation from independently pretraining every model six times. |

A useful discriminator is a placement-by-warmup experiment with common peak, common decay after a fixed update boundary, equal token exposure and identical seeds. Then tune each recipe with the same budget. Separately log data gradients and actual optimizer displacements: different Adam moments can change update sizes even when two raw gradient norms match. [Paper §§3.2–4](https://proceedings.mlr.press/v119/xiong20b/xiong20b.pdf) · [Supplement §1](https://proceedings.mlr.press/v119/xiong20b/xiong20b-supp.pdf)

## Implement the method

### 1. Place LayerNorm on the correct side of every residual addition

Inputs are hidden arrays of shape $[B,T,d]$, with $H$ heads dividing $d$, positive numerical stabilizer $\varepsilon$, and independent learned scale and offset vectors for each sublayer (drawn initially as ones and zeros). Engineered models use ordinary initialized queries and keys; the theorem's zero values are confined to its analytical construction. Each attention site owns query/key/value/output affine projections. An encoder–decoder host uses source padding masks, a causal decoder self-mask, and a source-key mask for cross-attention. A bidirectional encoder for pretraining lets each valid query see all valid keys. Dropout is inverted during training and disabled at evaluation. Matrix products below are along the final feature or key dimensions.

~~~text
LN(x,N):
    centered = x - mean(x,last_axis,keep_axis=True)
    return N.g * centered/sqrt(mean(centered^2,last_axis,keep_axis=True) + N.epsilon) + N.b

att(A,qin,kv,mask,train):
    q,k,v = split_heads(A.Q(qin)), split_heads(A.K(kv)), split_heads(A.V(kv))
    score = q @ transpose_keys(k) / sqrt(d/H)
    P = zeros_like(score)
    for each example, head and query:
        keys = indices of allowed keys in its mask
        if keys nonempty: P[row,keys] = stable_softmax(score[row,keys])
    out = A.O(merge_heads(dropout(P,A.attention_dropout,train) @ v))
    set out to zero on rows having no allowed key, including any output bias there
    return out

apply_site(x,site,mode,memory,mask,train):
    u = LN(x,site.norm) if mode==PRE else x
    if site.type==SELF: branch = att(site,u,u,mask,train)
    if site.type==CROSS: branch = att(site,u,memory,mask,train)
    if site.type==FFN:
        h = site.activation(site.linear1(u))
        branch = site.linear2(dropout(h,site.hidden_dropout,train))
    y = x + dropout(branch,site.residual_dropout,train)
    return y if mode==PRE else LN(y,site.norm)

stack(x,layers,mode,final_norm,memory,masks,train):
    for layer in layers in order:
        for site in layer in order:
            x = apply_site(x,site,mode,memory,masks[site.type],train)
    return LN(x,final_norm) if mode==PRE else x

translation_logits(M,src,prefix,train):
    # encoder: SELF, FFN; decoder: SELF, CROSS, FFN; unequal source/target lengths allowed
    srcmask[b,i,j] = valid(src[b,i]) and valid(src[b,j])
    tgtmask[b,i,j] = valid(prefix[b,i]) and valid(prefix[b,j]) and j<=i
    cross[b,i,j] = valid(prefix[b,i]) and valid(src[b,j])
    mem = stack(embed_source(src,train),M.encoder,M.mode,M.enc_final,None,
                masks(SELF=srcmask,FFN=None),train)
    dec = stack(embed_target(prefix,train),M.decoder,M.mode,M.dec_final,mem,
                masks(SELF=tgtmask,CROSS=cross,FFN=None),train)
    return M.vocabulary_readout(dec)
~~~

Embedding includes token and position features and the host's input dropout. The encoder memory already has its chosen stack treatment; cross-attention normalizes only the decoder query input on the Pre-LN side. Each skip still adds the **original** $x$. With a zero branch, Post-LN returns $N(x)$ while Pre-LN returns $x$ before any stack-final normalization. For translation, the portable reconstruction applies the final norm to each Pre-LN stack, as historical fairseq does with both normalization-before flags and decoder final normalization enabled. The theorem specifies one final norm before its modeled vocabulary head. The encoder/decoder implementation path is a source-backed host example; a training-code snapshot for Xiong et al.'s exact experiments was not identified in the publication, supplement or Microsoft project listing. [Table 1](https://proceedings.mlr.press/v119/xiong20b/xiong20b.pdf) · [Historical fairseq encoder and decoder](https://github.com/pytorch/fairseq/blob/5d00e8eea2644611f397d05c6c8f15083388b8b4/fairseq/models/transformer.py)

### 2. Drive training, inference and the comparison schedule

Inputs are an update number $t$ starting at 1, positive peak rate $r$, a total update budget $U$, and one of the named schedules. For epoch-based changes, $s$ is the global index of the first update in the named epoch and is calculated from the actual batch/accumulation plan. For WMT let $0<c\le1$ be an explicitly supplied epoch-6 factor (setting $c=1$ gives a continuous transition as a portable control). LINEAR starts at the full rate. WARM_LINEAR is an explicitly specified reconstruction of the BERT baseline's warmup/decay, with the horizon shared by both runs. Exact endpoint conventions can shift one update. Adam state is separate per model; use the same optimizer settings in a matched experiment.

~~~text
rate(t,r,U,kind,w=None,s=None,c=None):
    require 1<=t<=U
    if kind==WARM_INVSQRT:
        require w>=1; return r*t/w if t<=w else r*sqrt(w/t)
    if kind==IWSLT_PRE: return r if t<s else 0.1*r
    if kind==WMT_PRE: return r if t<s else r*c*sqrt(s/t)
    if kind==CONSTANT: return r
    if kind==LINEAR: return r if U==1 else r*(U-t)/(U-1)
    if kind==WARM_LINEAR:
        require 1<=w<U
        return r*t/w if t<=w else r*(U-t)/(U-w)

translation_step(M,state,src,target,lr):
    # target has valid words followed by EOS, with right padding; START is the host decoder-start ID
    for each example: teacher_prefix = [START] + its valid target except final EOS; right-pad rows
    logits = translation_logits(M,src,teacher_prefix,True)
    select all nonpadding label positions; require their total n>0
    logp = log_softmax(logits,last_axis)
    loss = sum over the n positions of (-0.9*logp[gold] - 0.1*mean(logp over vocabulary))/n
    clear gradients; differentiate loss; apply one chosen optimizer step at lr to all trainables
    return M,state,loss

train(M,state,batches,recipe,U):
    for global update t from state.completed+1 to U:
        batch = next(batches); lr = rate(t,recipe.peak,U,expand recipe.schedule)
        M,state,loss = translation_step(M,state,batch.src,batch.target,lr)
        state.completed = t; record lr and loss; save state on the shared evaluation schedule
    return M,state

translate_one(M,src,START,EOS,PAD,max_tokens):
    prefix = [START]; require max_tokens>=1 and at least one admissible target ID
    repeat up to max_tokens:
        z = translation_logits(M,src,prefix,False)[last prefix position]
        choose highest logit among allowed vocabulary excluding PAD; break ties by smallest ID
        if chosen==EOS: break
        append chosen to prefix
    return prefix excluding the starting symbol
~~~

For $w=4$ the Post-LN schedule uses $r/4,r/2,3r/4,r$ on the first four updates. Section 3's $w=1$ no-warmup arm starts at $r$ and decays immediately afterward. It is distinct from a constant-rate training run or a Pre-LN arm that holds the rate to an epoch boundary. For labels [A,B,EOS], inputs [START,A,B] predict them in that order, and the query predicting A cannot see B. The teaching decoder is greedy. The IWSLT evaluation instead used beam width five and length penalty 1.2. Use the identical vocabulary, start convention, beam policy, preprocessing and scorer for a matched BLEU comparison. The fairseq translation collator uses EOS in the role of START. A standalone host may reserve a separate beginning symbol. [Supplement §1.1](https://proceedings.mlr.press/v119/xiong20b/xiong20b-supp.pdf) · [Fairseq collation](https://github.com/pytorch/fairseq/blob/5d00e8eea2644611f397d05c6c8f15083388b8b4/fairseq/data/language_pair_dataset.py)

For a bidirectional BERT-style encoder, the same SELF and FFN placement wraps each branch. To compare schedules without changing supervision, keep the same corrupted input, masked positions, original token labels, sentence-pair labels and task heads. The reconstruction below uses the original BERT pretraining objectives. The Xiong supplement gives the corpus, architecture and fine-tuning search but does not publish the exact model implementation. [Xiong et al., §4 and supplement](https://proceedings.mlr.press/v119/xiong20b/xiong20b-supp.pdf) · [Devlin et al., §3.1](https://aclanthology.org/N19-1423/)

Inputs are prepared corrupted sentence pairs with a classification token at position zero, distinct valid masked prediction positions and their original IDs, and binary next-sentence labels. A token at a masked prediction position can attend bidirectionally to valid corrupted inputs. The masked-token head transforms each selected hidden vector through a learned width-preserving affine, Gaussian error linear unit, head-specific LayerNorm, tied vocabulary projection and vocabulary bias. The sentence head applies a learned tanh pooler at position zero and a binary classifier. The token, type and position embeddings are summed, then passed through a separate learned embedding LayerNorm and dropout in both portable arms. Its affine parameters, the branch norms, the stack-final norm and the masked-token head norm are all distinct. Both heads are independent of the stack-final LayerNorm. For the trace and portable loss require a nonempty batch and at least one active masked position across the batch.

~~~text
bert_features(M,pairs,train):
    E = M.token_table[pairs.ids] + M.segment_table[pairs.type_ids] + M.position_table[positions]
    A = dropout(LN(E,M.embedding_norm),M.embedding_dropout,train)
    mask[b,i,j] = valid(pairs[b,i]) and valid(pairs[b,j])
    return stack(A,M.encoder,M.mode,M.enc_final,None,masks(SELF=mask,FFN=None),train)

bert_update(M,state,pairs,masked_indices,gold_tokens,next_labels,lr):
    H = bert_features(M,pairs,True)
    V = gather H at each (example,position) of masked_indices in gold-token order
    Z = LN(GELU(M.masked_dense(V)),M.masked_head_norm) @ transpose(M.token_table) + M.vocab_bias
    S = M.sentence_classifier(tanh(M.pooler(H[:,0,:])))
    m = count(gold_tokens); require m>0
    masked_loss = sum_cross_entropy(Z,gold_tokens)/(m+1e-5)  # historical weighted-count stabilizer
    loss = masked_loss + mean_cross_entropy(S,next_labels)
    apply chosen optimizer to all trainables using gradient(loss) at lr; return M,state,loss

pair_task_logits(M,pairs,task_head,train):
    H = bert_features(M,pairs,train)
    pooled = tanh(M.pooler(H[:,0,:]))
    return task_head(dropout(pooled,0.1,train))   # fresh task affine; dropout off in evaluation

pair_finetune_step(M,head,opt,pairs,gold,lr):
    z = pair_task_logits(M,pairs,head,True); loss = mean_cross_entropy(z,gold)
    optimize active encoder, pooler and task head using gradients(loss) and lr
    return M,head,opt,loss

pair_prediction(M,pairs,task_head):
    return argmax(pair_task_logits(M,pairs,task_head,False), over=task_classes)
~~~

For two pairs with two and one supervised token positions, respectively, the masked-token loss sums three gathered rows and divides by $3+10^{-5}$ as in the original BERT code. The sentence loss averages over two examples. A constant row in the summed embeddings yields the embedding norm’s learned offset before dropout. Omitting this norm changes what survives on the initial Pre-LN shortcut. A padded slot in a fixed-size mask-index array must be removed or assigned zero weight before reduction. Fine-tuning replaces the binary pretraining classifier with the task head, retaining the backbone and pooler, and updates the task head and encoder against the task's labels. MRPC and RTE are sentence-pair decisions.

### 3. Measure the gradient statistic

Inputs are matched checkpoint/configuration pairs at initialization and, if needed, after warmup, a fixed collection of equally weighted minibatches per seed, a fixed loss/normalization rule, and the ordered $W^{1,l},W^{2,l}$ parameter matrices. For a depth sweep collect the specified final matrix at each depth. The original text says ten initialization repetitions and minibatch averaging; it does not specify an exact minibatch count or raw underlying measurements. The portable comparison averages the per-seed statistics after taking each norm and retains the separate seed results.

~~~text
probe(models_by_seed, batches):
    for each seed and model M:
        for each selected parameter W: G[W] = zeros_like(W)
        hold M and its optimizer state fixed for the complete probe
        for batch in batches:
            clear gradients
            compute chosen average supervised loss on batch using declared dropout policy
            for each selected W: G[W] += gradient(loss,W)
        require number_of_batches>0
        for W: stat[seed,W] = Frobenius_norm(G[W]/number_of_batches)
    return stat per seed and matrix, and its mean over seeds at each depth/layer
~~~

For two scalar gradients $+2$ and $-2$, the norm of their mean is zero. Taking per-batch norms and averaging would yield two. Adding gradient clipping, momentum, weight decay or Adam preconditioning before measuring changes the question. Report these update quantities separately when testing whether a large raw gradient actually causes a harmful displacement. For the theorem's single-head construction set query/key weights and biases to zero so softmax puts $1/n$ on each of the $n$ unmasked positions; use the ordinary learned initialization and masks when probing the practical translation model.

## Use and adapt the method

For a new residual sequence model, choose the position from scratch and place the extra final norm deliberately. Keep attention masks, embedding scaling and tying, readouts, initialization distribution, dropout, token count and optimizer groups matched. Initially compare the same rate shape, then test the warmup difference at a common peak. Record losses and actual displacements in the first updates, validation quality at matched token counts and synchronized time to a prespecified quality. Report nonfinite runs and seed spread. If Pre-LN is stable but learns slowly, compare peak and decay timing at the same total update budget. If a Pre-LN model diverges, zero warmup is not mandated by the theorem. For a low-resource translation comparison, Nguyen and Salazar additionally varied initialization and validation-based decay, showing that placement and the surrounding schedule can interact. [Nguyen and Salazar](https://aclanthology.org/2019.iwslt-1.17.pdf)

For a trained Post-LN checkpoint, a direct copy can initialize the projection matrices, each branch's affine normalization parameters, embeddings and readout in a shape-compatible Pre-LN model. Add a fresh, independent final normalization per selected stack with unit gain and zero bias. This is **not** an identity map: that final layer still subtracts the mean and divides by the standard deviation. Nor does moving the old affine parameters commute with a nonlinear branch. Consider a single branch $F(x)=(x_1,0,0)$ and input $(1,2,3)$. Post-LN first forms $(2,2,3)$, so its first two outputs are equal with unit gain and zero bias. Pre-LN first normalizes $(1,2,3)$, giving a negative first coordinate; adding that branch result to the original vector leaves the first two entries unequal. Even a final LayerNorm preserves that distinction. If there is exactly one residual addition with a zero branch, a Post-LN directly after it and the same Pre-LN terminal normalization have identical outputs. Additional normalization sites and active branches require separate checks.

A proposed gradual transfer can preserve predictions at the handoff by blending the old and new **logits** for a fixed task and identical vocabulary. Use this only when the extra forward pass fits the budget. The old model remains an evaluation-mode teacher; a copied student has independent parameters and no shared mutable state, apart from weight tying **within** each model. The warm-start proposal is separate from the paper's from-scratch comparisons.

Inputs are a trained Post-LN model, a target task with identical aligned logits, a finite training set, a positive transition length $K$ and an agreed optimizer schedule. Run a direct-copy control and continued Post-LN fine-tuning with the same data/validation budget. The assumed host exposes all its normalized branches and permits the extra final norm. The student optimizer starts fresh, with zero moments. The explicit evaluation at handoff uses deterministic forwards.

~~~text
prepare(old,K):
    require K>=1 and matching prediction locations and class/token ID meaning
    teacher = frozen evaluation copy(old)
    student = independent deep copy(old), preserving internal ties
    change all selected stacks to PRE; move each norm to its matching branch input
    create new final norms with gain one, offset zero and chosen matching epsilon
    return teacher,student,new optimizer over all student parameters,completed=0

adapt(teacher,student,opt,completed,batch,K):
    a = min(completed/K,1)
    if a==0:
        out = teacher(batch.inputs,eval); loss = task_loss(out,batch.labels)
        return student,opt,completed+1,loss       # no optimizer or scheduler tick at the handoff
    if a==1: out = student(batch.inputs,train)
    else:
        zs = student(batch.inputs,train); zt = stop_gradient(teacher(batch.inputs,eval))
        out = (1-a)*zt + a*zs
    loss = task_loss(out,batch.labels)
    take a student optimizer step at the next scheduled rate using gradients of loss
    return student,opt,completed+1,loss

adapted_predict(teacher,student,completed,K,inputs):
    a = min(completed/K,1)
    if a==0: z = teacher(inputs,eval)
    elif a==1: z = student(inputs,eval)
    else: z = (1-a)*teacher(inputs,eval) + a*student(inputs,eval)
    return original task prediction rule(z)      # classification or fixed teacher-forced input

adapted_translate_one(teacher,student,completed,K,source,START,EOS,PAD,max_tokens):
    require K>=1, max_tokens>=1, same vocabulary/mask policy and source encoding conventions
    a = min(completed/K,1); prefix = [START]
    repeat up to max_tokens:
        if a<1: zt = translation_logits(teacher,source,prefix,False)[last position]
        if a>0: zs = translation_logits(student,source,prefix,False)[last position]
        z = zt if a==0 else zs if a==1 else (1-a)*zt+a*zs
        next = highest allowed z excluding PAD; break ties by smallest token ID
        if next==EOS: break
        append next to the single shared prefix
    return prefix after START
~~~

When the teacher favors word A and the student favors word B, choose once from the mixed logits. Both models then condition on the chosen word. Separate histories would mix incompatible conditional distributions. The greedy loop recomputes both models’ own representations for that shared prefix. At completion count zero the first pass uses the teacher alone and preserves its outputs. Skipping the optimizer avoids a change from momentum or decay with no supervised signal. At a positive mixture weight the student receives the mixture loss's logit gradient multiplied by $a$; copied parameters and the new final norms can then learn. The gradient algebra does not guarantee an Adam parameter step exactly proportional to $a$. At $a=1$ the student owns the output and agreement with the teacher must be measured. Save both model identities and states, internal ties, transition count, optimizer and scheduler counters until the transition ends. Compare direct transfer and gradual transfer at the handoff, at equal student updates and at equal total wall-clock budget. Reject the extra teacher computation when the task metric or time to quality does not improve.

## Specific limits and candidate improvements

Centering a Post-LN residual sum removes the token’s mean exactly. Adding a common offset to all features leaves the normalized token unchanged. The effect on scale depends on $\epsilon$. For a nonconstant token with population variance $v$, ideal normalization at $\epsilon=0$ also removes its positive centered scale. With $\epsilon>0$, undoing known coordinatewise biases and nonzero gains gives an output variance $u=v/(v+\epsilon)$. In exact arithmetic the next branch could recover the centered variance as $v=\epsilon u/(1-u)$. For example, at $\epsilon=1$, inputs $(-1,1)$ and $(-2,2)$ give variances $1/2$ and $4/5$ before the affine transform. When $v$ greatly exceeds $\epsilon$, $u$ approaches one and this recovery becomes ill-conditioned. Pre-LN carries the raw sum into the next residual addition. The next branch receives a normalized view of that sum. A model that consumes intermediate hidden states, pooled vectors or a key/value cache therefore has a different interface after moving its norms. Rebuild state from the prefix at each model change, and preserve every externally consumed head or treat it as an additional named conversion target. Mixing unrelated vocabulary indices or averaging already-decoded strings is invalid.

The two placements use essentially the same number of within-block feature reductions, attention products and feed-forward operations. Pre-LN adds one terminal feature reduction per chosen stack plus its gradient reduction and affine parameters. Removing warmup does not remove a forward or backward pass per update. Its practical value is lower tuning cost or fewer updates to a given quality, both dependent on the optimizer and task. A gradient probe adds full backward passes at fixed weights, so use the same measurement budget in both arms. The transfer proposal retains two sets of weights and doubles some forward work during the transition, while only the student needs training activations and optimizer moments. Validation and autoregressive decoding also consume work; compare them at the same frequency and beam settings.

## Remaining gaps and sources

The supplied ten-page ICML article and seven-page publisher supplement give the theorem and experiment settings. The published materials do not specify the WMT epoch-6 rate jump, all backend defaults, the precise minibatch collection for the gradient plot or a consistent numerical BERT speedup example. The pseudocode identifies the portable choices, the independent host implementation, and the proposed transfer procedure. Source and implementation record
