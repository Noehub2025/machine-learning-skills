# Learning transferable visual models from natural language supervision

## Decision and scope

Contrastive Language–Image Pre-training (CLIP) learns two functions whose outputs can be compared directly. A photograph and the text paired with it supply a training example. At deployment an engineer can substitute a description for each candidate class, cache one vector per class and classify images by similarity. This works when text can express a visible distinction and the paired training distribution covers it. A class list defines the choices available to the model. A winning score alone does not answer whether any candidate is present.

This report reconstructs the vision-transformer variant from scratch through zero-shot prediction, explains the alternate residual image tower, and distinguishes frozen probes and retrieval. The supplied 16-page ICML paper ends in references. The separately published supplement supplies evaluation and model settings. The longer arXiv manuscript numbers the figures differently. The public repository provides encoders, tokenization, preprocessing and weights. Its inference code cannot recover the historical corpus or complete trainer. [ICML paper and supplement](https://proceedings.mlr.press/v139/radford21a.html) · [Long manuscript](https://arxiv.org/pdf/2103.00020) · [Official release](https://github.com/openai/CLIP)

## What changed, and what the evidence permits

Earlier visual n-gram systems used words predicted from images to build classifiers. ConVIRT already trained separate image and report encoders against batch negatives in both directions, weighting image-to-text by 0.75 with fixed temperature 0.1. The batch construction builds on multi-class N-pair loss. It sampled a sentence from each report and used nonlinear projections; its clinical text tower started from pretrained weights with only its upper six transformer layers unfrozen. CLIP retains this alignment problem, removes the nonlinear embedding head in favor of a linear projection, trains from scratch, and uses natural-language class descriptions across many tasks. Its web collection contained approximately 400 million pairs gathered with some 500,000 text queries and a per-query cap. That sampling strategy changes both which concepts are present and their frequencies. ALIGN independently obtained transfer with a similar two-tower approach and a different, noisier corpus. This supports the compatibility of simple paired training with scale. It cannot identify how much of CLIP's result came from its objective, corpus, architecture or prompts. [Supplied §§2–3](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf) · [ConVIRT, 2020 preprint and Appendix A](https://arxiv.org/pdf/2010.00747v1) · [ALIGN, §§3–5](https://proceedings.mlr.press/v139/jia21b.html)

Figure 1 (supplied p. 2) has three panels. The diagonal in the square training matrix connects corresponding image and text rows. The two encoders do not exchange tokens. At transfer, text takes class descriptions, and a new image supplies one row against all class columns. Figure 3 (p. 3) resolves two details absent from the arrows: divide each projected example by its own norm and normalize the loss separately along each matrix axis. This leaves neither a caption decoder nor a learned fixed downstream class head.

Figure 2 (p. 3) plots zero-shot ImageNet accuracy against **images processed**. At the marked score the switch from predicting bag-of-words targets to comparing bag-of-words embeddings reduced required images by about a factor of four. This controlled comparison concerns the preliminary bag-of-words branch. It does not assign the same advantage to every transformer or establish wall-clock savings. Table 1 reports ImageNet top-1 of 76.2% for ViT-L/14 after one additional epoch at 336 pixels against 11.5% for Visual N-Grams under different training systems. Figure 4 (p. 5) is more informative for adoption: CLIP wins on 16 of 27 datasets against supervised logistic regression on fixed ResNet-50 features, yet trails by 37.1 percentage points on EuroSAT. Figure 5 (p. 6) compares the zero-shot classifier with linear probes trained on 1–16 labeled examples per class on 20 eligible tasks. Zero-shot performance approximately matches the four-shot probe on the same features on average. Figure 6 (p. 7) plots **linear-probe** score over 12 and 27 tasks against forward computation per image. Figure 7 (p. 8) shows a curve across seven shifts and separately compares two models matched at 76.2% ImageNet accuracy. Among the tested CLIP families, the authors estimate that the vision transformers require about one third of the forward computation for a comparable average linear-probe score. This is an inference-cost comparison across trained systems. At matched 76.2% ImageNet accuracy, zero-shot CLIP reaches 60.2% on ImageNet Sketch and the ImageNet-trained ResNet-101 reaches 25.2%. This identifies a shift on which the complete CLIP system retained more accuracy. Architecture, pretraining data, training objective and prompt-based evaluation vary together. Neither result establishes a causal benefit of replacing a convolutional tower with a transformer at fixed training cost. These panels answer different questions. Neither lower pair loss nor faster inference establishes better transfer to a new label set. [Supplied figures and Table 1](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf)

A matched-corpus comparison narrows this attribution. Section 3.1 reports a CLIP ResNet-50 trained from scratch on filtered YFCC100M reaching Visual N-Grams' reported ImageNet accuracy within one V100 GPU-day. Supplement G compares the same architecture trained for 32 epochs on equal-sized filtered YFCC and WebImageText subsets. Zero-shot averages are 29.6% and 30.0%, respectively. Flowers102 favors YFCC by 26.9 points and Stanford Cars favors WebImageText by 7.1. WebImageText includes some YFCC data. This motivates inspecting coverage of the actual concepts a deployment needs. The comparison does not isolate the effect of corpus size at 400 million pairs. The long manuscript also compares bare class names with engineered/ensembled prompts on the same model family, improving mean zero-shot score by nearly five points across 36 datasets. On ImageNet the 80-prompt ensemble adds 3.5 percentage points over the single default photo prompt. Prompt construction is part of the classifier and can confound comparisons between encoders. [ICML supplement, Table 12](https://proceedings.mlr.press/v139/radford21a/radford21a-supp.pdf) · [Long manuscript §3.1.4](https://arxiv.org/pdf/2103.00020)

## Build a reference pair of encoders

1. Keep a stable pair identifier. Apply image crops before batching and carry the matched caption through shuffling, filtering and distribution. The paper trained with random square crops from resized images. At inference the release resizes with bicubic interpolation, center crops, converts to RGB and applies the checkpoint's channel means and standard deviations. Preprocessing is part of a reusable checkpoint. A random crop that cuts away the named object introduces genuine ambiguity.
2. For the base vision transformer with 32-pixel patches, map each nonoverlapping RGB patch of a 224-pixel square to width 768 with a learned patch projection. Flatten in raster order, prepend the learned class token, add a learned vector at each of the 50 positions and apply input layer normalization. Repeat 12 pre-normalized residual attention and feed-forward blocks with 12 attention heads. The image attention is bidirectional. Normalize the final class state and linearly map it to 512 dimensions. The 16-pixel-patch base variant instead sees 197 positions. The alternative modified ResNet uses a three-convolution stem, average pooling for downsampling and a final attention pool: prepend the mean spatial feature, add position embeddings, and use the mean token's query to read keys and values from the full sequence. The head returns one projected image vector.
3. Encode lowercased captions with the checkpoint's 49,408-entry byte-pair vocabulary, a start and end token, and padding to its context length (77 slots in the release). Reserve an end slot when truncation is permitted, otherwise reject overlong input. Embed each token and add its learned position vector before the causal stack. For the base configuration use 12 transformer blocks of width 512 and 8 heads. A causal mask allows each text position to read only its prefix. In each tower a block adds attention to its input, then adds a two-layer feed-forward transformation of the normalized updated state. The release uses QuickGELU between the two linear maps. Read the final normalized **end-token** representation and project it to 512 dimensions. The release locates this token by the maximum token ID. With another vocabulary use the recorded end position. For example, changing the ID ordering can silently make a correctly shaped vector represent a word halfway through the phrase.
4. Load matching weights, class and position tokens, normalization parameters and projections together when using a checkpoint. One portable scratch initialization is independent variance-scaled matrices, zero biases, unit normalization gains, zero normalization offsets and small independent position, token and class embeddings. Avoid an all-zero projection in either tower: it has no initial direction to normalize. The public implementation specifies more precise depth-dependent projection scales for text. A scratch teaching recipe is not a historical weight reconstruction. Initialize the common log scale $a=\log(1/0.07)$. [Release, model and initializers](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/model.py) · [Preprocessing and tokenizer interface](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/clip.py) · [Model sizes in the long manuscript, Appendix F](https://arxiv.org/pdf/2103.00020)

For a block of width $w$ and $h$ heads, normalize each token across features and apply three learned projections. Reshape each result into heads of width $d_h=w/h$. For each head, compute $\operatorname{softmax}(QK^\top/\sqrt{d_h}+M)V$, with a rowwise softmax and a mask $M$ equal to zero on allowed positions and negative infinity elsewhere. Concatenate heads, apply the output projection and add the original tokens. Normalize this result, expand to $4w$, apply $x\,\sigma(1.702x)$ elementwise, project back to $w$ and add the residual. Class and end positions are read **after** all blocks. For released text initialization, the input attention and text-output projections have standard deviation $w^{-1/2}$. The first feed-forward projection uses $(2w)^{-1/2}$, and both residual output projections use $(2wL)^{-1/2}$ for $L$ blocks. Checkpoint buffers take precedence on reload. [Model definitions and initializers](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/model.py)

~~~text
# Alternate residual tower: blocks include the three-convolution stem and residual stages
# specified below. The final pooling rule determines which image feature is exported.
Z = flatten_spatial(residual_stages(stem(I)))
X = prepend(mean(Z,axis=spatial), Z) + pool_position
Q = split_heads(pool_Q(X[:,0:1])); K,V = split_heads(pool_K(X)),split_heads(pool_V(X))
projected_image = pool_out(merge_heads(softmax(Q @ transpose_last_two(K) /
                          sqrt(head_width),axis=key) @ V))[:,0]
~~~

The alternate ResNet-50 has four bottleneck stages with 3, 4, 6 and 3 blocks. The three stem convolutions have $3\times3$ kernels; the first downsamples by two and a final average pool halves the resolution again. A bottleneck reduces channels with a pointwise convolution, mixes nearby pixels with a $3\times3$ convolution and expands channels fourfold with another pointwise convolution. Each uses batch normalization; rectifiers follow the first two and the final shortcut addition. For a stage transition, average-pool the main path after its spatial convolution and the shortcut before its pointwise projection, with matching stride. The attention pool's query, key, value and output projections replace the learned linear class head. Padding and stage widths must match the chosen checkpoint. [ModifiedResNet, Bottleneck and AttentionPool2d](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/model.py)

~~~text
# Base vision-transformer path. The two stacks use separate parameters.
tower(tokens, blocks, causal):
    for p in blocks:
        Z = layer_norm(tokens,p.norm1)
        Q,K,V = split_heads(affine_Q(Z)), split_heads(affine_K(Z)), split_heads(affine_V(Z))
        S = Q @ transpose_last_two(K) / sqrt(width_per_head)
        if causal: S[query_position < key_position] = -infinity
        tokens += p.attn_out(merge_heads(softmax(S,axis=key) @ V))
        Y = p.expand(layer_norm(tokens,p.norm2))
        tokens += p.contract(Y * sigmoid(1.702*Y))
    return tokens
image_encoder_with_projection(I):
    grid = conv2d(I,patch_kernel,stride=patch_size)
    seq = prepend(class_token,flatten_in_raster_order(grid)) + image_position
    H = tower(input_norm(seq),image_blocks,false)
    return output_norm(H[:,0]) @ image_projection
text_encoder_with_projection(ids):
    H = text_final_norm(tower(token_table[ids]+text_position,text_blocks,true))
    e = argmax(ids,axis=position)  # released vocabulary assigns its largest ID to end-of-text
    return H[batch_indices,e] @ text_projection
~~~

[Author model, VisionTransformer.forward, CLIP.encode_text and CLIP.forward](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/model.py)

## Train and return the model

Let $B$ be the number of aligned pairs in one **logical** batch and $d$ the projection width. For image vectors $u_i$ and text vectors $v_j$ after unit normalization, the logit is $s_{ij}=\exp(a)u_i^\top v_j$. Use the same positive pair for the two directions. With aligned rows the stable loss is

$$
L=\frac{1}{2B}\sum_{i=1}^{B}\left[\operatorname{LSE}_{j}(s_{ij})-s_{ii}+\operatorname{LSE}_{j}(s_{ji})-s_{ii}\right],
$$

where $\operatorname{LSE}$ is log-sum-exp, evaluated after subtracting the maximum and adding it back. Both towers receive gradients as query and as candidate. If $R$ and $C$ are row and column softmax probabilities, then $\partial L/\partial s_{ij}=(R_{ij}+C_{ij}-2\mathbf{1}_{i=j})/(2B)$. Normalization projects the gradient perpendicular to each raw projected vector. A feature of zero or nonfinite norm is an error in this implementation. A batch of one gives exactly zero loss and alignment gradient for every input.

~~~text
# Portable distributed trainer. Each rank owns aligned pair rows with distinct row IDs.
# U,V are unit row vectors. differentiable_concat gathers in rank order and sums remote
# candidate gradients back to owners. Replicated parameter gradients are averaged over R ranks.
unit(x):
    n = norm(x,axis=feature,keepdim=true)
    require all(isfinite(n) & (n > 0))
    return x/n
for batch in accepted_update_budget:
    before = snapshot(model,optimizer,schedule,sampler,rng,forward_buffers,scaler)
    for attempt in range(3):
        I,text,pair_ids = replay_aligned_rows(before)
        raw_i = image_encoder_with_projection(I); raw_t = text_encoder_with_projection(text)
        local_ok = all_finite_positive_row_norms(raw_i,raw_t) and finite(forward_buffers)
        if not all_ranks_agree(local_ok): restore(before); return FAILURE(before,pair_ids)
        u = unit(raw_i)
        v = unit(raw_t)  # causal end-token readout
        U,V = differentiable_concat(u), differentiable_concat(v)
        sizes = all_gather(len(u)); B = sum(sizes); require B > 0
        target = sum(sizes[:rank]) + arange(len(u))
        scale = exp(a); require isfinite(scale) and scale > 0
        si = scale * u @ transpose(V); st = scale * v @ transpose(U)
        li = logsumexp(si,axis=1) - si[local_rows,target]
        lt = logsumexp(st,axis=1) - st[local_rows,target]
        loss = (sum(li)+sum(lt))*R/(2*B)
        g = average_replicated_gradients(unscale(backward(loss*loss_scale)))
        proposal = adamw_candidate(model, optimizer, g, schedule[step])
        raw_ok = finite(loss,g,proposal.parameters,proposal.moments,forward_buffers)
        proposal.a = min(proposal.a, log(100))       # portable post-update cap
        ok = raw_ok and finite_positive(exp_in_scoring_dtype(proposal.a))
        if all_ranks_agree(ok):
            commit(proposal,forward_buffers); advance(step,sampler); break
        restore(before)
        if attempt == 2 or failure_is_not_scaler_overflow: return FAILURE(before,pair_ids)
        loss_scale = smaller_scale_for_next_attempt(attempt,before.scaler)
return image_encoder_with_projection, text_encoder_with_projection, a, tokenizer, preprocessing
~~~

Distributed implementation: with equal local sizes compute local image queries against *every* text, and local text queries against *every* image. Use a differentiable all-gather whose backward sums candidate gradients on the owning rank. A mean per rank followed by averaging parameter gradients gives the global mean in this equal-size case. For unequal sizes, sum local anchor losses and multiply by the worker count divided by twice the **global** number of pairs before averaging parameter gradients. Use the global offsets or pair IDs for positive columns. A detached gather loses remote candidate gradients. Gradient accumulation of independent local softmaxes optimizes a different objective. Two identical pairs from different rows are treated as competing candidates by the original loss. A single independently shuffled modality breaks supervision even if all shapes match.

For example let two unit image directions be orthogonal and let the two corresponding texts equal them. With scale one each matched probability is $e/(e+1)$ in both directions. Swapping the text order without permuting the target changes each matched probability to $1/(e+1)$. Computing two separate one-pair minibatches instead returns zero in both. These checks distinguish bad alignment from insufficient negatives without training a model.

The published base ViT used a peak learning rate of $5\times10^{-4}$, 2,000 warmup updates, 32 epochs, global batch 32,768, cosine decay, and Adam with decoupled weight decay, ViT moments $(0.9,0.98)$ and numerical offset $10^{-6}$. The multiplier cap is 100; the released inference forward simply exponentiates the stored scale. For a portable recipe, apply decay of 0.2 to weight matrices, exclude biases and normalization parameters, and leave log scale unregularized. Use a linear warmup then cosine to zero over accepted updates. Store optimizer moments, scale, scheduler, sampler order/cursor, augmentation randomness, loss scaler and mutable tower buffers for resumption. Changes to batch size change the negative distribution and number of updates per epoch. Match pairs seen and report steps separately. Validate and cap the candidate scalar before committing a successful update to avoid exponentiating a large value in the next forward. A retry also needs the same crop and text, and restored batch statistics if using a residual tower. [Long manuscript §2.5 and Appendix F](https://arxiv.org/pdf/2103.00020) · [Release forward](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/model.py)

## Produce classifications, retrieval results or a probe

For each class, bind its human-readable meaning into one or several prompts appropriate to the domain. Encode and normalize each prompt, average vectors within that class and normalize the result again. Use evaluation mode for both towers. Cache class vectors together with their class IDs, language, template list, tokenizer and text checkpoint. For each image, normalize its projected embedding, take a matrix product against the cached rows and multiply by the learned scale. Return logits and ordered class IDs. A softmax across that *particular* candidate set yields relative probabilities. Removing or adding classes changes those probabilities. Deterministically break exact ties by declared class order. Reject an empty class list, a class with no usable prompts or an undefined averaged direction. Rescore when the image tower changes, regenerate prototypes when their producing inputs or text tower change. The scale changes probabilities but a common positive multiplier preserves ranking.

For retrieval, encode the actual candidates separately. The supplement's Flickr30k and COCO evaluations prefixed captions with “a photo of”. Rank captions per image and images per caption as separate query sets. Return top-ranked identifiers by cosine with a stable tie rule. Compute recall against all known matches when several captions describe one image. For the published ViT linear probe, take the normalized class state before its contrastive linear projection. The supplement describes penultimate features generally. For a portable ResNet implementation, name the exact pooling/projection tap in the experiment so a future reader can reproduce it. Extract these fixed image features for labeled training examples, fit an $L_2$-regularized logistic regression classifier with an intercept on those labels, select penalty by held-out performance and report the selected head's held-out metric. The supplementary protocol caps the L-BFGS solver at 1,000 iterations, selects the penalty on validation data starting at seven powers from $10^{-6}$ through $10^6$ spaced two decades apart, then halves the interval around the best setting until reaching eight steps per decade, and reports the dataset-specific metric on an unused split. Never choose prompts on the reported test labels and call the result untouched zero-shot transfer. [Long manuscript §3.1.4](https://arxiv.org/pdf/2103.00020) · [Supplement Appendix A](https://proceedings.mlr.press/v139/radford21a/radford21a-supp.pdf)

~~~text
for c in ordered_classes:
    P = unit(text_encoder_eval([template(c) for template in templates[c]]))
    require rows(P) > 0
    prototype[c] = unit(mean(P,axis=prompt))
U = unit(image_encoder_eval(images)); logits = exp(a)*U @ transpose(prototype)
predictions = ordered_classes[first_argmax(logits,axis=class)]
V = unit(text_encoder_eval(candidate_captions))
scores = U @ transpose(V)
return predictions, softmax(logits,axis=class), stable_topk_ids(scores,axis=caption),
       stable_topk_ids(transpose(scores),axis=image)
~~~

The authors' ImageNet notebook fixes the multiplier at 100 for top-k evaluation. The model's stored scale sets the probability values in the procedure above. [Author evaluation notebook, zeroshot_classifier and test loop](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/notebooks/Prompt_Engineering_for_ImageNet.ipynb)

~~~text
# Independent evaluation: topk is the directional retrieval output above.
for direction in [image_to_caption,caption_to_image]:
    hits = [bool(set(topk[q]) & true_ids[q]) for q in queries[direction]]
    recall[direction] = mean(hits)
# Frozen ViT probe: take the final normalized class-token state before the contrastive projection.
F = stop_gradient(image_final_norm(image_transformer_eval(images)[:,0]))
for c in validation_penalty_grid:
    W[c],b[c] = fit_logistic_regression(F[train],labels[train],L2_penalty=c)
c_star = first_argmax(validation_metric(F[val] @ W[c] + b[c],labels[val]) for c in validation_penalty_grid)
return recall, task_metric(F[test] @ W[c_star] + b[c_star],labels[test])
~~~

## Change the method deliberately

**Several correct captions or views.** If stable source identities establish that different text rows match one image, construct a Boolean match matrix before encoding. Use each row's uniform distribution over verified positives as the cross-entropy target and do the same after transposing. The denominators still include every candidate. Reject an anchor without a known positive or explicitly exclude it and renormalize by the surviving directional anchor counts. No weights change at conversion. The first gradients change from a one-hot target to a distribution, so the update stops pushing known synonyms apart as strongly. An average of log-probabilities penalizes every missed positive; logging the sum of positive probabilities would permit one easy caption to dominate. Compare the original loss, ID-aware loss and deduplicated batches at equal image/text exposure. Monitor per-identity recall, rare meanings and candidate counts. Incorrectly merging unrelated captions introduces false positives. This adaptation requires identities, not just similar strings.

**Increase embedding width without breaking cached rankings.** Let both existing final projections append zero columns. All old inner products and normalized outputs in the original subspace are preserved, provided the encoders and original channel ordering stay fixed. If both new slices remain exactly zero, the dot-product gradient into either new slice is zero even after normalization: there is no partner direction. To learn extra coordinates, initialize one tower's new slice with small independent weights and the other's with zeros. The perturbed tower's norm now changes, so conversion preserves old scores only approximately. Copy optimizer moments for retained coordinates, zero new moments, retain the old log scale, and rebuild caches with compatible width. Measure step-zero score drift, first projection gradients and per-slice norm before choosing peak rate and warmup. Try a lower rate for pretrained blocks and an independently warmed projection group if these gradients upset old scores. Compare against an unchanged-width run with the same pair exposure and tuning budget.

**Change global batch or communication.** Exact original logits take $O(B^2d)$ comparison work and $O(B^2)$ scalar storage if fully materialized. Process candidate tiles, update row and column log-sum-exp with running maxima, keep the positive logits, then revisit the tiles in backward to form the exact probabilities and accumulations. This reduces score workspace while retaining all comparisons and encoder gradients. Explicitly include encoder activations or recomputation, optimizer states, and the communicated embeddings. Alternative: switch to SigLIP's pairwise logistic loss. Use signs $y_{ij}\in\{-1,1\}$ and per-pair logits $z_{ij}=\exp(a)u_i^\top v_j+b$. Sum $\operatorname{softplus}(-y_{ij}z_{ij})/B$ over selected pairs. Retain encoders and initialize the new scalar bias, e.g. from the log odds of the selected positive fraction when initial dot products are small. The later paper used bias $-10$ and scale 10 in its reported setting. Varying selected negatives changes the loss and the bias gradient. Keep a full-pair reference and separately compare fewer negatives at matched image exposure, training time and memory. A common bias does not alter retrieval rank. [SigLIP §§3–4](https://arxiv.org/pdf/2303.15343)

**Transfer to a new modality.** For paired product images and catalog descriptions, keep both towers and test whether text mentions the distinction, such as a visible connector type. Verify retrieval by product family and hold out suppliers to detect shortcut text. For an audio/text system replace the image tower with a spectrogram encoder using a recorded sample rate, hop and frame mask. Use matched time intervals and keep a text-aligned projection width. A reasonable training start freezes the text encoder in evaluation mode, trains the new tower and its randomly initialized nonzero projection, then unfreezes text only if held-out retrieval stalls and known prompts remain stable. Frozen text supplies candidate values but no parameter updates. A label set made only of opaque SKU numbers with no descriptions or example pairs offers no semantic mapping for zero-shot transfer. A global vector also loses *where* an object occurs. For region retrieval, supervise region/text pairs or define a multiple-instance objective and use per-region features. Compare the proposed region readout with a whole-image control at equal annotation effort. Image-level captions alone do not identify a unique bounding box.

### Boundary calculations for the proposed changes

For exact tiling initialize one log normalizer per image and one per text to negative infinity. For running log-normalizer $l$ and finite tile log-normalizer $t$, merge with $m+\log(\exp(l-m)+\exp(t-m))$, where $m=\max(l,t)$; skip empty tiles. For each tile merge its row log-sums into the corresponding running row entries with log-add-exp and repeat columnwise. Save these values, the diagonal logits and the embeddings. Recompute each tile during backward. Exponentiate each logit minus its saved row or column normalizer, form the tile derivative $G=\partial L/\partial S$ from the two softmax directions. With multiplier $\alpha=\exp(a)$, accumulate $\alpha G V$ into the image-vector gradients and $\alpha G^\top U$ into the text-vector gradients, using only the matching rows and columns of each tile. For a fixed logit adjoint, taking $\alpha=2$ doubles both vector contributions relative to multiplying by the opposite embedding alone. Accumulate the log-scale derivative by summing the product of each derivative with its original logit. Backpropagate once through the projections, normalization and towers, including any gradient to remote candidates. The comparison stage stores two $B\times d$ arrays, $O(B)$ scalars and one tile, in addition to encoder state. It trades a second score pass for reduced peak storage. Keep weights, moments, learning rate, warmup, update count and pair ordering identical for an exact-tile diagnostic. Investigate discrepancies in the loss and **both** gradients before interpreting speed differences.

~~~text
# Exact tiled comparison, fixed encoders/embeddings during both passes.
row_lse = full(B,-infinity); col_lse = full(B,-infinity); diag = zeros(B)
for I,J in rectangular_tiles(B,B):
    S = exp(a)*U[I] @ transpose(V[J])
    row_lse[I] = logaddexp(row_lse[I],logsumexp(S,axis=column))
    col_lse[J] = logaddexp(col_lse[J],logsumexp(S,axis=row))
    for i in intersection(I,J): diag[i] = S[local_row(i),local_column(i)]
L = sum(row_lse+col_lse-2*diag)/(2*B)
dU,dV,da = zeros_like(U),zeros_like(V),0
for I,J in rectangular_tiles(B,B):
    S = exp(a)*U[I] @ transpose(V[J])
    G = (exp(S-row_lse[I,None])+exp(S-col_lse[None,J])-2*(I[:,None]==J[None,:]))/(2*B)
    dU[I] += exp(a)*G @ V[J]; dV[J] += exp(a)*transpose(G) @ U[I]; da += sum(G*S)
backpropagate_through_unit_vectors_and_towers(dU,dV); accumulate(log_scale_gradient=da)

# Proposed multi-positive variant on the full score matrix.
M = (image_identity[:,None] == caption_identity[None,:])
require all(sum(M,axis=1)>0) and all(sum(M,axis=0)>0)
P = M/sum(M,axis=1,keepdim=true); Q = M/sum(M,axis=0,keepdim=true)
Lmulti = -sum(P*logsoftmax(S_full,axis=1)+Q*logsoftmax(S_full,axis=0))/(2*B)
~~~

This averaging over positive log-probabilities follows the outside-the-log supervised contrastive construction, here with cross-modal identities. If either directional count vanishes, discard the uncommitted batch and report the malformed IDs. [Supervised Contrastive Learning, Eq. 2](https://arxiv.org/pdf/2004.11362)

For multiple positives, retain the checkpoint and moments if continuing the same optimizer. Begin with the old recipe as a control; if a changed number of positives alters gradient norms, compare a warmed projection group with the old peak rate at matched pair exposure. For SigLIP, retain the encoder weights, reset moments for the changed scale and new bias, and compare retaining versus resetting tower moments with the same warmup and compute. For the sigmoid loss the bias gradient is the sum of $\sigma(z_{ij})-\mathbf{1}_{y_{ij}=1}$ over participating pairs divided by $B$. Inspect the initial mean probability, positive/negative gradient contributions and retrieval on a fixed candidate set before varying the peak rate. Fix the negative sampler while testing rates or duration. Each comparison separates the immediate effect, a fixed-recipe outcome, and budgeted retuning with equal search effort for the original model.

FILIP supplies a concrete image-level comparator: project patch and word tokens, for each valid token take the largest cosine across the other modality, then average over the querying tokens separately per direction. This yields token correspondences without a box target. [FILIP, §3.1.1, Eqs. 3–4](https://arxiv.org/pdf/2111.07783)

For a supervised region variant, take rectangles and their matched descriptions from training examples. Crop each rectangle using the checkpoint preprocessing, keep the source region IDs and train the dual encoders as above, using the multi-positive loss when identities provide more than one correct description. At inference supply proposals from the same region policy, encode them, rank them against a query and return both the image ID and rectangle. Reusing a checkpoint preserves its response to a given crop at conversion but changes the distribution relative to whole images. Start with frozen encoders and measure region recall. If crops remove context, compare adding a fixed surrounding margin against an unchanged whole-image baseline at equal proposal count. Then compare warmed projections and unfreezing upper blocks, controlling region exposure and annotations. Cost scales with number of crops. Regions absent from the proposal set cannot be retrieved. If only image-level captions exist, region supervision and its match identities are missing; this specific supervised procedure cannot identify them from the supplied data alone.

For retrieval with multiple true matches, define recall at cutoff here as the fraction of queries with **at least one** relevant item in the first $k$ ranks. The fraction of all relevant items retrieved for a single query is a different metric. Use disjoint training, validation and final test examples for a probe, choose regularization only on validation data, refit on training plus validation if the protocol specifies it and score once on the test split. A class cache occupies $O(Cd)$ floats for $C$ classes. One image requires one image-tower pass and $O(Cd)$ scoring work. An exact retrieval comparison over $N$ images and $M$ captions requires $O(NMd)$ similarity work after encoding; streaming top-$k$ avoids storing every score. Evaluating a probe adds labeled feature extraction, solver work at each candidate penalty and held-out scoring.

If an input or projection norm is invalid, reject the batch before normalization and retain the last committed model. Compute logits and normalizers in sufficient precision and verify loss, unscaled gradients and new state. For an overflow retry, restore sampler, augmentation randomness and any forward-mutated buffers as well as uncommitted weights and moments. Check the multiplier on initialization and resume as well. Permit at most two scaler retries of a given batch in this teaching recipe; if any rank still fails, abort and return the last accepted state with the failed pair IDs and reason. An invalid input, corrupt checkpoint or repeatedly nonfinite update needs diagnosis; stop at the last valid state when lowering the loss scale cannot address the cause. Training terminates at the declared accepted update budget, or on a recorded unrecoverable failure. Never export a partially updated encoder paired with an old text head.

## Limits for reuse

The corpus identities, historical batch order and trainer are unavailable here. The supplied figures establish outcomes in their named data regimes. Gains after changing sample identities, candidate counts, prompts or optimizer settings need separate evidence. The decision to deploy should include domain-specific false matches and omissions. A restricted candidate set can force the model to pick a label even on an unrelated image. Rejecting such cases requires a threshold calibrated with held-out in-domain and out-of-set examples and a declared coverage/error tradeoff. Sections 4–5 also check suspected near-duplicates and sensitivity to downstream class sets. Imperfect recall of the overlap detector leaves unobserved matches possible. Adding a label can change assignments across demographic groups, so the class inventory belongs in any evaluation record. No model or training run was executed for this study.
