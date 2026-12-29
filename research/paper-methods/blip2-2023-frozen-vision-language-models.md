# BLIP-2: Learning a Bridge Between Frozen Vision and Language Models

## 1. Conclusion and scope

BLIP-2 makes an image usable by a pretrained language model through learned query tokens. First, a Querying Transformer (Q-Former) learns text-relevant image features through three coordinated objectives. Second, its projected features learn to act as continuous input tokens for a frozen language model. Freezing saves parameter-update work, but the second stage still needs differentiation through the language model to train its visual inputs.

Use this construction when suitable pretrained visual/language models exist and paired supervision can teach their interface. It cannot recover information already discarded by a frozen image encoder. Fluent answers do not establish visual grounding. Query count, question conditioning, resolution, freezing and language-model identity are coupled decisions.

The supplied source is Li et al., *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*, ICML 2023, arXiv revision 3 dated June 15, 2023, thirteen pages. P1 denotes that PDF; C1 denotes the inspected May 25, 2023 official LAVIS snapshot.

The report reconstructs both pretraining stages, retrieval, captioning and visual question answering (VQA). It specifies a portable teaching variant where historical details are incomplete or undesirable. It explains inherited pretrained components through their required contracts rather than retraining BERT or the visual/language backbones. Private corpus construction, caption-generator training, historical checkpoint reproduction and complete benchmark software are excluded. New adaptations are untrained.

## 2. Construction, diagrams and evidence

### 2.1 What changes from the predecessors

BLIP already combined contrastive alignment, image-text matching and image-conditioned generation, hard negatives and caption filtering. Its image-grounded text could cross-attend directly to visual features. BLIP-2 routes image access through queries and shares query/text self-attention. BLIP's encoder/decoder sharing pattern differs; copying it indiscriminately does not construct Q-Former. [R1, §§3.1–3.3; P1, §§3.1–3.2]

Flamingo already froze visual/language backbones and compressed image features with learned latent queries. It injected their output through new gated cross-attention inside the language model and trained on interleaved visual/text sequences. BLIP-2 instead uses projected input prompts and a separate representation-learning stage. These interfaces have different initialization and sequence-length contracts. Chronology alone establishes neither influence nor priority. [R2, §§3.1–3.2]

The contribution is the restricted visual route, shared masked Q-Former and two-stage combination, not the invention of Transformers, contrastive classification or linear projection. Later LLaVA uses a simple linear visual connector with a different policy: frozen-backbone alignment followed by language-model updating. This alternative is not a matched ablation proving BLIP-2's queries or first stage unnecessary. [R4, §§4.1–4.2]

### 2.2 What the diagrams establish

| Inspected location | Operations and engineering consequence |
| --- | --- |
| P1 p. 1, Figure 1 | Two trained stages connect frozen components. This is not inference-only composition. |
| P1 p. 3, Figure 2 | Query/text paths share self-attention but have separate feed-forward paths. Queries read images every other block. Three masks define distinct information contracts. |
| P1 p. 4, Figure 3 | Decoder-only generation uses a visual prefix. Encoder-decoder generation puts visual features and caption prefix in the encoder and predicts the suffix. Target shifts differ. |
| P1 pp. 5, 12, Figures 4, 6 | Selected successes and failures illustrate possible behavior, not a success rate or confidence estimate. The main text misidentifies the failure figure as Figure 7. |
| P1 p. 7, Figure 5 | The horizontal axis counts second-stage iterations; first-stage work is outside it. Panels use different vertical ranges and show no seed variation. |
| P1 p. 13, Figure 7; §4.3 and Table 8 | The figure sends the question to both Q-Former and the language model. Its image-encoder snowflake conflicts with §4.3, which explicitly fine-tunes that encoder; Table 8 also specifies visual-layer learning-rate decay. The procedure below follows the text and table for visual unfreezing. |

### 2.3 Interpret the results conditionally

Table 2 reports VQAv2 test-dev scores of $65.0$ for ViT-g/FlanT5-XXL and $56.3$ for Flamingo-80B, an $8.7$ percentage-point difference. BLIP-2 is lower on OK-VQA: $45.9$ versus $50.6$. Backbones, language training, data, prompts and resources differ, so this does not isolate Q-Former's causal value. The headline $54$-fold trainable-parameter comparison uses $188$ million versus $10.2$ billion. Second-stage variants list roughly $103$–$108$ million because unused text-side components are removed. Total model storage remains billions of parameters.

FlanT5 improves the reported VQA settings relative to OPT, but architecture and instruction training change together. A stronger visual backbone does not improve every cell: GQA is $44.4$ for ViT-L/FlanT5-XL and $44.2$ for ViT-g/FlanT5-XL. Treat backbone replacements as candidates requiring alignment.

P1 uses 129 million images, including curated pairs and 115 million LAION images. For web images it generates ten captions with a fixed BLIP-large captioner, ranks those and the original caption by CLIP ViT-L/14 similarity, retains two and samples one per training step. This ranking policy differs from the original BLIP matching filter. A reconstruction can consume recorded image/caption candidates and rankings; reproducing the original corpus or captioner is outside scope. P1 first-stage batches are $2{,}320$ or $1{,}680$ for ViT-L/ViT-g; second-stage batches are $1{,}920$ or $1{,}520$ for OPT/FlanT5. These exposure conditions qualify the recipe. [P1, §3.4]

Figure 5 supports representation pretraining under the tested second-stage recipes, but does not separate extra exposure/optimization from the specific objectives. The paper calls OPT's falling curve “catastrophic forgetting.” Since OPT weights are frozen, the curve cannot establish knowledge loss through changes to those weights. A changing visual prompt can make an unchanged language model answer worse. Compare conditioning distributions, initialization and equal total training budgets before adopting a stronger explanation.

Captioning Table 3 includes COCO fine-tuning with the visual encoder updated; NoCaps is transfer without NoCaps fine-tuning, not untouched pretraining. ViT-g/FlanT5-XL reports NoCaps CIDEr $121.6$ and SPICE $15.8$. Retrieval Table 5 similarly fine-tunes on COCO and transfers to the $1{,}000$-image Flickr30K test setting: ViT-g recall at rank one is $97.6$ for image-to-text and $89.7$ for text-to-image.

Table 6 adds generation during COCO retrieval fine-tuning: image-to-text recall at rank one changes from $84.5$ to $85.4$ and text-to-image from $67.2$ to $68.3$. This supports that joint recipe, not extraction of every relevant detail. A discriminating comparison holds backbone, captions, query count, exposure and tuning effort fixed while comparing the three objectives, removed objectives and an equally trained simpler connector. Preserve task metrics beside pretraining losses.

## 3. Implement the query bridge

### 3.1 Inputs and initialization

Each item contains an image, stable image identity and a caption known to describe it. Keep one image's captions in the same split. The basic batch has $B\geq2$ distinct image identities and one caption per image; known positive duplicates must not become negatives. Reject corrupt images, empty processed captions, nonfinite features and impossible sequence budgets before computing losses.

Use the selected checkpoint's feature layer and preprocessing. P1 uses $224\times224$ images and penultimate visual-transformer features; C1 constructs $23$ CLIP ViT-L blocks or $39$ EVA ViT-g blocks. Retain class and spatial tokens, without the former final visual normalization, then apply a new trainable feature LayerNorm. The resulting $V\in\mathbb R^{B\times N\times d_v}$ has $N=257$ and $d_v=1024$ for ViT-L at this resolution. A pooled contrastive embedding is not a substitute.

A concrete teaching preprocessing policy converts to RGB, samples crop area uniformly from $[0.5,1]$ and log aspect ratio uniformly between $\log(3/4)$ and $\log(4/3)$, tries ten valid rounded crops, then uses the largest centered square. Resize bicubically and flip with probability $0.5$ only when labels permit. Evaluation resizes deterministically to the declared square. Scale pixels to $[0,1]$ and use C1 means $(0.48145466,0.4578275,0.40821073)$ and standard deviations $(0.26862954,0.26130258,0.27577711)$. This is not asserted pixel-identical to a historical library. C1's generic processor adds random augmentation beyond P1's crop/flip description; the tutorial does not silently add it.

Initialize Q-Former from BERT-base: width $h=768$, twelve blocks, twelve heads of width $64$, feed-forward width $3072$, Gaussian error linear unit (GELU) activation and absolute text positions. Copy text embeddings, language head, shared self-attention and text feed-forward parameters. Copy each text feed-forward block into its separate query counterpart. Learned queries $Q_0\in\mathbb R^{M\times h}$ use P1's $M=32$ and independent $\mathcal N(0,0.02^2)$ draws; they receive no text-position embeddings. Add an independent $\mathcal N(0,0.02^2)$ [DEC] vocabulary row and a zero new output bias, retaining the language head's embedding tie.

New image cross-attention occurs at zero-based block indices $0,2,4,6,8,10$, with query width $h$ and key/value input width $d_v$. Initialize its maps independently from $\mathcal N(0,0.02^2)$, biases zero and LayerNorm gain/offset one/zero. Preserve pretrained values elsewhere. The inspected BERT configuration uses dropout $0.1$ and LayerNorm epsilon $10^{-12}$; compute normalization in full precision. Use epsilon $10^{-5}$ for the external vision normalization.

Separate contrastive projections map query outputs and the text [CLS] state to $d_c=256$. A matching head maps queries to two logits. Initialize these heads by independent Xavier-uniform draws, biases zero: an explicit convention differing from C1's framework-default linear initialization. Freeze the visual backbone's weights and stochastic behavior during pretraining; keep its external normalization trainable.

### 3.2 Blocks and masks

An attention head projects receiving states to queries and allowed source states to keys/values. Divide dot products by $\sqrt{d_h}$, subtract the largest allowed logit and apply softmax over allowed keys only. For $n_r$ receivers and $n_k$ source rows, projected queries have shape $n_r\times d_h$ and keys/values have shape $n_k\times d_h$. During training, apply independent attention-probability dropout with keep-rescaling after softmax; the selected BERT rate is $0.1$. Multiply those probabilities by the projected values: $O=\operatorname{Dropout}(\operatorname{Softmax}_{\mathrm{allowed}}(QK^\top/\sqrt{d_h}))V$, yielding $n_r\times d_h$. Probability and output dropout are disabled in evaluation. Concatenate these value-weighted head outputs to restore width $h$, apply output affine map and dropout, add the residual, then LayerNorm. Cross-attention has distinct projections and residual normalization. Feed-forward computation is affine expansion, GELU, affine contraction, dropout, residual addition and LayerNorm. Query/text feed-forward maps differ; their self-attention and its normalization are shared.

Text states are token embeddings plus text positions beginning at zero regardless of query count. Prepend query vectors and apply BERT's input LayerNorm/dropout. Do not add text positions to queries or shift Q-Former text positions by $M$. The downstream language model has its own positional convention.

Each block performs masked shared self-attention; scheduled image cross-attention then affects query rows only; separate feed-forward paths follow. Text receives new image information through subsequent shared self-attention with queries, not direct image cross-attention.

| Objective | Query reads query | Query reads text | Text reads query | Text reads text |
| --- | --- | --- | --- | --- |
| Image-text contrastive learning (ITC) | All queries | Never | Never | All valid text |
| Image-text matching (ITM) | All queries | All valid text | All queries | All valid text |
| Image-grounded text generation (ITG) | All queries | Never | All queries | Current and earlier inputs |

Compose permissions with padding masks. Every valid receiver needs an allowed key. Skip padded receivers or give them a harmless self entry and zero their output; they are never valid keys, targets or pooled outputs. Generative inputs are shifted relative to targets, so attending the current input does not reveal its next-token target.

~~~text
QFORMER(image_features, query_rows, text_ids, valid_text, mode):
    Hq = query_rows
    Ht = token_embedding(text_ids) + text_positions(start_at_zero)
    H = input_dropout(input_layer_norm(concat(Hq, Ht)))
    for receiver i, source j:
        both_q = is_query(i) and is_query(j); both_t = is_text(i) and is_text(j)
        if mode==ITM: permit = true
        elif mode==ITG: permit = both_q or (is_text(i) and is_query(j)) or (both_t and j<=i)
        else: permit = both_q or both_t    # unimodal contrastive or query-only
        allowed[i,j] = permit and valid_key[j]
    for block in stored_order:
        H = post_norm_residual_attention(H, H, allowed, shared_parameters)
        Hq, Ht = split_at_query_count(H)
        if block_has_image_access:
            Hq = post_norm_residual_attention(
                Hq, image_features, valid_image_keys, cross_parameters)
        Hq = post_norm_residual_feed_forward(Hq, query_parameters)
        Ht = post_norm_residual_feed_forward(Ht, text_parameters)
        H = concat(Hq, Ht)
    return query_rows(H), text_rows(H)
~~~

Omit absent paths rather than introducing fake valid tokens. Shared parameters are the same objects across objectives; add their gradients before updating.

### 3.3 Contrastive and matching losses

Encode queries and captions independently under the unimodal mask. Let $z_{im}$ be query $m$ for image $i$ and $t_j$ the [CLS] state for caption $j$. With $\operatorname{norm}(x)=x/\max(\lVert x\rVert_2,10^{-6})$, compute

$$
c_{ij}=\max_{1\leq m\leq M}
\left\langle\operatorname{norm}(W_vz_{im}+b_v),
\operatorname{norm}(W_tt_j+b_t)\right\rangle,\qquad S_{ij}=c_{ij}/\tau.
$$

Train rows of $S$ to identify matching captions and rows of $S^\top$ to identify matching images. Average both cross-entropies over anchors. Unique-pair label smoothing is $0.9$ on the positive plus $0.1/B$ on every candidate. With multiple known positives, distribute the concentrated part uniformly over them. The maximum sends each pair's derivative through its winning query; use the lowest index for exact ties. Other objectives can train nonwinning queries.

The tutorial learns $a=\log\tau$, starts at $\log0.07$ and projects staged $a$ into $[\log10^{-3},\log1]$ before commit. This declared constraint differs from C1's unconstrained scalar temperature. Inspect bound saturation and negative-selection sharpness before changing the constraint.

The tutorial differentiates both sides of every global-batch similarity. Distributed gathering must return gradients and respect global counts. C1's multiworker contrastive gather detaches candidates; equal forward scores do not imply equal gradients.

For ITM, detach sampling weights, exclude every known positive, and sample one negative caption per image and one negative image per caption with probabilities proportional to the corresponding softmax similarities plus $10^{-4}$ on allowed candidates. Renormalize after exclusions. Reject a batch without an available negative.

Run bidirectional Q-Former on $B$ positives and $2B$ negatives. Average the two-logit vectors over queries before softmax:

$$
\ell_{ij}=\frac1M\sum_{m=1}^{M}(W_{\mathrm{itm}}z_m^{(i,j)}+b_{\mathrm{itm}}).
$$

Use ordinary two-class cross-entropy over the $3B$ pairs, positive class one. Sampling choices have no gradient, but selected computations do. Do not detach the trainable vision normalization or an unfrozen encoder when selecting negative images.

### 3.4 Grounded generation and first-stage update

Tokenize with BERT, reserve a terminator, and form targets as caption content followed by [SEP]. Inputs are [DEC] followed by all but the last target. Use the causal multimodal mask. The inherited language head applies affine transformation, GELU, LayerNorm and the tied vocabulary map plus bias. Use label smoothing $0.1$: $0.9$ on the target token plus $0.1/|\mathcal V|$ on each entry of the active vocabulary $\mathcal V$, including the added [DEC] row. Average over valid target positions, including [SEP], excluding padding and query positions. Smoothing is a distribution over vocabulary classes, not permission to score padding positions.

Following C1, sum the three losses with unit coefficients:

$$
\mathcal L_1=\mathcal L_{\mathrm{ITC}}+\mathcal L_{\mathrm{ITM}}+\mathcal L_{\mathrm{ITG}}.
$$

C1 reuses query self-attention keys/values from the independent query pass for ITG. This works because generative queries cannot read text. Keep those cached tensors attached for gradients and discard them after the update. A simpler tutorial recomputes the joint causal pass; with dropout it need not reproduce the reused stochastic realization. Recomputing never triggers another optimizer update.

~~~text
FIRST_STAGE_STEP(batch, state):
    clear_parameter_gradients_once_for_this_logical_batch()
    validate identities, captions, shapes and negative availability
    frozen_tokens = visual_encoder(preprocess(images))
    V = trainable_vision_norm(stop_gradient(frozen_tokens))
    Z = QFORMER(V, learned_queries, no_text, ITC).queries
    T = QFORMER(no_image, no_queries, caption_ids, ITC).text_CLS
    norm(x) = x/max(l2norm(x),1e-6)
    U[i,m] = norm(vision_affine(Z[i,m])); F[j] = norm(text_affine(T[j]))
    cosine[i,j] = first_max_m(dot(U[i,m],F[j])); S = cosine/exp(log_temperature)
    positive[i,j] = verified_identity(image[i])==verified_identity(caption[j])
    soft_target(mask) = .9*mask/count_true(mask) + .1/len(mask)
    Lc = mean_i(CE(S[i,:],soft_target(positive[i,:])))/2 +
         mean_j(CE(S[:,j],soft_target(positive[:,j])))/2   # over all global pairs
    pairs = [(i,i,1) for each aligned i]
    for each aligned i:
        for direction in [row i,column i]:
            prob = stop_gradient(softmax(S[direction])+.0001) * (1-positive[direction])
            require sum(prob)>0; j = categorical(prob/sum(prob))
            append (i,j,0) for row or (j,i,0) for column to pairs
    for i,j,y in pairs:
        H=QFORMER(V[i],learned_queries,caption[j],valid[j],ITM).queries
        matching_logits[i,j]=mean_m(itm_affine(H[m]))
    Lm=mean_(i,j,y in pairs)(CE(matching_logits[i,j],y))
    targets=content++[SEP]; inputs=[DEC]++targets[:-1]
    H=QFORMER(V,learned_queries,inputs,valid_input,ITG).text
    logits=LayerNorm(GELU(lm_affine(H))) @ tied_word_table.T + vocab_bias
    Lg=sum_valid(CE(logits,smoothed_onehot(targets,.1)))/global_valid_token_count
    backward(Lc + Lm + Lg)
    checked_optimizer_commit_once(state)
    discard_forward_caches()
    return component_losses, state
~~~

When unfreezing the encoder, remove the stop-gradient at its output. Never detach after its trainable external normalization.

## 4. Connect and train the frozen language model

### 4.1 Stage transition

Archive the complete selected first-stage checkpoint, including text embeddings, text feed-forward layers and language head. Copy selected query/shared parameters and external vision normalization into stage two. C1 removes unused text-side components and auxiliary heads. Keeping them allocated but inactive/frozen preserves the query-only path and supports later restoration; inactive optimizer ages must not advance.

Project query states through $P=ZW_p+b_p$ to the language model's **input embedding width**. Verify that interface rather than assuming an internal hidden width matches. Initialize $W_p$ independently by Xavier-uniform and $b_p=0$. A nonzero projection permits first-step Q-Former gradients when the loss depends on visual input. Zeroing it blocks upstream data gradients initially; neither choice guarantees useful conditioning.

Freeze every language-model parameter, including embeddings/output head, while retaining derivatives with respect to $P$. This tutorial uses deterministic evaluation behavior for the frozen language model; freezing alone does not disable dropout. Do not place its whole computation under a no-gradient context. It needs no optimizer state, but still needs backward activations or recomputation.

Reset the trainable optimizer and schedule for this new stage; do not reuse removed-head moments by shape. Store frozen checkpoint identity, tokenizer, special tokens, input format, precision and context limit with the artifact.

### 4.2 Decoder-only route

For an OPT-like model, concatenate $P$, its native beginning-of-sequence token, an optional prompt and teacher-forced response inputs. Valid visual tokens consume positions according to the language model's convention. Attention is causal over the combined sequence; visual prefix positions inside this decoder read earlier visual positions, even though upstream Q-Former queries interacted bidirectionally.

Score only response content and its terminator. Mask visual and prompt targets. This tutorial uses the native end-of-sequence token and does not score the inserted beginning token. C1 appends a newline and uses its first token as generation termination, a different policy that may alter answer length.

Track validity by lengths rather than masking every occurrence of a numerical token ID: padding and termination may share an ID. Require a nonempty target. Sum negative log-likelihood over valid response tokens and divide by their global logical-batch count. The logit immediately before the first response token predicts it; do not shift twice because a library also shifts labels. Reserve context for the visual prefix, prompt and response before truncation; retain the terminator.

### 4.3 Encoder-decoder route

For a T5-like model, tokenize caption content and split it. This tutorial samples the prefix length uniformly from zero through one less than the content length, leaving a nonempty suffix. C1 receives separate input/output fields; the inspected files do not recover its historical split sampler.

The encoder receives $P$, prefix text embeddings and the native encoder terminator, with bidirectional attention among valid tokens. The decoder input is the native decoder-start token plus shifted suffix content; targets are suffix content plus terminator. Decoder self-attention is causal and cross-attention sees valid encoder outputs. For suffix content [a, b], decoder inputs are [start, a, b] and targets are [a, b, end]; apply this shift exactly once. The decoder-start token remains valid even if its numerical ID equals padding.

For supervised VQA replace the caption prefix by the formatted question and predict the answer; captioning uses its fixed prompt. Do not split an answer unless intentionally changing the task. Both frozen encoder and decoder stay on the input-gradient path.

~~~text
SECOND_STAGE_STEP(batch, state, language_kind):
    clear_parameter_gradients_once_for_this_logical_batch()
    V = trainable_vision_norm(frozen_visual_encoder(images))
    Z = QFORMER(V, learned_queries, no_text, query_only).queries
    P = Z @ projection_weight + projection_bias
    if language_kind == decoder_only:
        Y=response++[EOS]; prefix=[BOS]++prompt
        X=concat(P,embed(prefix++Y[:-1])); positions=len(P)+len(prefix)-1+arange(len(Y))
        logits=frozen_decoder(X,causal_mask_and_valid_lengths)[positions]
    else:
        p=randint(0,len(content)-1) for caption splitting; Y=content[p:]++[EOS]
        X=concat(P,embed(content[:p]++[encoder_end]))
        memory=frozen_encoder(X,valid_lengths); dec=[decoder_start]++Y[:-1]
        logits=frozen_decoder(dec,causal_valid_mask,memory,valid_encoder_rows)
    loss=sum_valid(CE(logits,Y))/global_valid_token_count  # native models retain gradients to P
    backward(loss)
    checked_optimizer_commit_once(state)
    discard_forward_caches()
    return loss, state
~~~

### 4.4 Updates, schedule and selection

Each active parameter $\theta$ with a gradient owns first/second moments $m,v$ and age $u$. New state starts at zero. Frozen/disconnected parameters receive neither decay nor age increments. An active zero gradient can still produce momentum/decay movement. For staged age $u'=u+1$, the explicit AdamW update is

$$
\begin{aligned}
m'&=\beta_1m+(1-\beta_1)g,&v'&=\beta_2v+(1-\beta_2)g^2,\\
\widehat m&=m'/(1-\beta_1^{u'}),&
\widehat v&=v'/(1-\beta_2^{u'}),\\
\theta'&=(1-\eta_g\lambda_g)\theta-
\eta_g\,\widehat m/(\sqrt{\widehat v}+\epsilon).
\end{aligned}
$$

Use $\epsilon=10^{-8}$. Decay matrices and query arrays, excluding biases, normalization gains/offsets and log temperature. Deduplicate tied/shared parameters. P1 pretraining uses $\beta_1=0.9$, $\beta_2=0.98$, decay $0.05$, peak rate $10^{-4}$ and $2{,}000$ warmup steps; it mislabels the second coefficient as another $\beta_1$. It reports $250{,}000$ first-stage and $80{,}000$ second-stage steps, with second-stage minimum rate $5\times10^{-5}$. These large-data settings are reference recipes.

Declare successful-update budget $U$, warmup $0\leq W<U$, group multipliers and final rate. Number updates $t=1,\ldots,U$. For $W>0$ and $t\leq W$, use $\eta_{\mathrm{peak}}t/W$; afterward use $\eta_{\min}+(\eta_{\mathrm{peak}}-\eta_{\min})[1+\cos(\pi(t-W)/(U-W))]/2$. With $W=0$ and $U>1$, use the same cosine with progress $(t-1)/(U-1)$, reaching peak first and minimum last. A single-update run uses one peak-rate update. The tutorial's first-stage final rate is zero, not an asserted recovered P1 value. C1's inspected scheduler is epoch-oriented; this update-count rule is explicit. Changing batch size changes candidate sets and exposure, so reconsider temperature and duration as well as rate.

Clear parameter gradient accumulators once before each logical batch, then accumulate only its intended microbatches; do not carry the preceding update's gradients forward. Aggregate sums/counts before dividing. Ordinary accumulation over smaller contrastive batches does not reproduce global-batch ITC. To do so, retain or recompute all candidate representations with gradients and one consistent negative population. For generation weight microbatches by valid tokens; for matching use pair counts. Account for distributed gradient averaging.

Check input/features, attention logits, losses and gradients for finiteness. First stage moment/age updates and check every moment for finiteness and second moments for nonnegativity before taking square roots or dividing. Then check bias-correction factors and derived denominators, stage parameter updates, project log temperature and check every staged parameter and the derived temperature before committing anything. A finite final parameter does not excuse a nonfinite moment. First moments can be negative. On failure, stop with failure status and the last valid selected model, if any. Never return partially updated state. The tutorial has no implicit clipping, moving average, mixed-precision overflow retry or schedule advancement after failed updates. Add any such policy explicitly.

Validation uses held-out image identities and fixed batches, captions, split boundaries and negative seeds. Select stage one by lowest finite complete three-objective validation loss with matching component normalizations; retain retrieval/grounding diagnostics beside it. Select stage two by lowest finite target-token validation loss, with task metrics separately recorded. Downstream selection uses its declared metric: caption CIDEr, VQA accuracy or mean image/text recall at rank one. Keep the earlier checkpoint on ties and never select on test data.

Validate at fixed intervals and budget end in deterministic modes. If no finite checkpoint exists, return no valid selected model. Save raw parameters, moments/ages, phase, update count, data cursor, random states, vocabulary/preprocessing and frozen identities for exact resumption. The selected inference artifact need not retain optimizer state. Recompute caches after weight, image or prompt changes.

## 5. Produce final task outputs

### 5.1 Generation and supervised transfer

For generation, exclude padding-only and beginning-only token IDs, retain the terminator even if it shares an ID with padding, and allow the remaining native vocabulary unless the task declares a stricter constraint. Require a positive maximum new-token count. At inference, compute the visual prefix once for the image and any Q-Former condition. Generate until the terminator or a declared maximum new-token count. A complete teaching beam policy starts with one empty response of log score zero, expands live beams by all allowed next-token log probabilities, keeps the best $b$ live continuations by cumulative log probability and stores completed sequences separately. At the limit choose from completed and surviving responses using $s/n^\alpha$, where $s$ is summed log probability and $n\geq1$ counts generated tokens, including termination when present. Break ties by token-ID sequence order. Return text, score and termination status; the score is not calibrated correctness.

P1 uses beam width five and length penalty $-1$ for zero-shot VQA, with “Question: … Answer:” for OPT and “Question: … Short answer:” for FlanT5. The declared beam bookkeeping need not reproduce an unpinned library's heuristics. Keep separate language-model caches for each beam and reorder them with beam selection; full recomputation is slower but valid under the same positions and masks.

For COCO-style caption fine-tuning, initialize from stage two, freeze the language model and update image encoder, external normalization, Q-Former and projection. Provide the caption prompt without scoring it. For VQA, additionally restore archived first-stage text embeddings, positions and text feed-forward paths into the selected stage-two shared/query network. Run the **question only** with queries under bidirectional self-attention. Project output query rows only, and also send the question through the language model's tokenizer. The two tokenizations need not agree. Never supply the answer as Q-Former input.

Restore text parameters from the first-stage archive rather than pretending random shape-matched arrays are pretrained. If that archive is unavailable, initialize a compatible BERT text path and declare the changed start; exact historical restoration is unavailable, but the new procedure remains implementable. Reset fine-tuning optimizer state coherently while retaining the chosen stage-two shared/query/projection weights.

For multiple answer annotations, minimize per-question expected token-mean negative log-likelihood, weighting unique answers by annotation frequency and averaging questions equally. This is an explicit tutorial convention, not a recovered exact benchmark trainer. P1 Tables 7–9 give five epochs, $1{,}000$ warmup steps, usually $10^{-5}$ peak rate and decay $0.05$, with resolutions $364$ for captioning/retrieval and $490$ for VQA. Visual layer decay depends on task/model, including $0.9$ for OPT-6.7B VQA. Declare layer indices and use earlier-layer multipliers $\gamma^{D+1-\ell}$, deepest index $D$, with multiplier one for the bridge. Unfreezing needs fresh moments and an active visual gradient path, not cached detached features.

### 5.2 Retrieval uses stage one

Start from the full first-stage checkpoint, not the stripped generator. Fine-tune visual encoder and Q-Former with all three objectives. Compute deterministic image query and text [CLS] features with stable corpus IDs. Rank by unscaled maximum cosine $c_{ij}$, and select $k=\min(128,\text{candidate count})$ independently in each retrieval direction.

Recompute bidirectional ITM for each shortlisted pair. C1 reranks by $c_{ij}+\ell_{ij,1}$, positive-class logit plus cosine, not probability alone. Retain that convention for the source-faithful route. Sort shortlist entries by this score, break ties by corpus ID, and place unselected candidates afterward in original cosine order if a full ranking is requested. Reranking cannot recover an omitted match.

~~~text
for each image-to-text or text-to-image query:
    candidates=sort_by(-cosine,corpus_id); shortlist=candidates[:min(128,len(candidates))]
    for pair in shortlist: rerank_score[pair]=cosine[pair]+mean_m(itm_affine(ITM_query_states[pair,m]))[1]
    return sort(shortlist,by=(-rerank_score,corpus_id)) ++ remaining_cosine_order

# Either language-model path: cache the fixed image/prompt encoder input and exact prefix policy.
live=[([],0)]; done=[]
for step in range(max_new_tokens):
    expanded=[]
    for ids,s in live:
        lp=logsoftmax(language_model_next_logits(fixed_inputs,ids))
        for id in allowed_ids: append (ids++[id],s+lp[id]) to (done if id==EOS else expanded)
    live=first_beam_width(sort(expanded,by=(-score,token_sequence)))
    if live empty: break
return first(sort(done++live,by=(-score/length^alpha,token_sequence))), termination_status
~~~

The positive logit is a ranking heuristic: adding a common offset to both class logits leaves probabilities unchanged but changes this score. A proposed alternative uses margin $\ell_{ij,1}-\ell_{ij,0}$ with a coefficient selected on separate validation data. It changes the ranking rule and needs reevaluation. Fingerprint feature caches by model, tokenizer and preprocessing; invalidate them after relevant changes.

### 5.3 Boundary traces

- With two queries and text inputs [DEC], cat, queries cannot read text in ITG. The [DEC] row reads both queries and itself to predict cat; the cat row additionally reads its predecessor to predict [SEP]. Allowing queries to read cat leaks that target through later layers even with causal text-text attention.
- One image-caption pair supplies no ITM negative. Repeating its caption under another index does not create one. Reject the batch before sampling.
- Captions with one and nine content tokens contribute two and ten terms to token-mean generation after including [SEP]. Averaging their individual mean losses changes the objective. VQA's explicitly question-normalized objective intentionally differs.
- Freezing language weights while detaching its computation from the visual prefix prevents bridge learning. Detaching after trainable visual normalization also blocks that normalization. These are distinct boundaries.
- Appending an all-zero visual token changes attention normalization, context length and often positions. A zero projection does not restore a language-only model.

These are analytical traces, not executed tests.

## 6. Use and modify the method

### 6.1 Decide whether the interface fits

| Scenario | Required mapping and limit |
| --- | --- |
| Captioning or questions in familiar imagery | Image tokens carry evidence; text supplies targets/instructions. Select the correct training stage and output procedure. |
| Documents, microscopy or industrial inspection | Preserve small details, meaningful intensity/color and orientation. Disable invalid crops/flips. Frozen natural-image features may omit text or defects; fluency cannot repair missing information. |
| Ordered observations or video | Preserve frame identity/order in the interface. An unordered pooled collection cannot distinguish reversed motion. |
| Classification with text labels | Score each complete allowed label response, including termination, under the same prompt. Select highest summed log-likelihood with deterministic ties. Validate a separately declared length normalization when labels vary; these scores are not calibrated class probabilities. |
| Numeric or geometric targets | Replace textual output with a supervised head when exact units/coordinates matter. Numeric strings alone do not supply precision or equivariance. Geometry is direction-only until target units, coordinate frame, head and loss are specified. |
| Graphs without a natural visual representation | Reuse the query architecture with a graph encoder and paired supervision. A rendered picture does not automatically preserve graph identity/relations or justify reuse of visual weights. This direction still needs graph features/structure, masks and output supervision; it is not a complete graph recipe. |

A concrete scalar-regression transfer starts from the selected complete **stage-one** artifact and runs its query-only image path. Freeze the visual backbone in evaluation mode. Train the external vision normalization, learned queries, shared self-attention/input normalization, query feed-forward layers and image cross-attention. Omit text-only paths and contrastive/matching/language heads; shared parameters remain active because the query path uses them. Mean-pool the query states, apply a new LayerNorm with gain one and offset zero, and a new Xavier-uniform affine scalar head with zero bias. These new parameters also train. No language model or stage-two projection participates.

Use the training-target mean $\mu$ and population standard deviation $\sigma$; if $\sigma=0$, return the constant $\mu$ without fitting. Otherwise set $s=\max(\sigma,10^{-6})$, fit $(y-\mu)/s$ by example-mean squared error, and return $\mu+s\widehat y$ in original units. Reset all active moments/ages. Use §4.4 with declared update budget, warmup, decay exclusions and separate head/reused-bridge rate multipliers, chosen under equal validation budgets; do not inherit pretraining ages or silently unfreeze vision. Select the lowest finite validation mean squared error in original units, retaining the earlier checkpoint on ties. Record target statistics with the artifact. A separately chosen visual-unfreezing phase needs fresh state, active visual gradients and new rate/warmup selection. This adds neither physical constraints nor calibrated uncertainty.

### 6.2 Query count and compression

Preservation claims below concern deterministic evaluation at insertion, with identical complete inputs, preprocessing, old parameters and positions. They do not guarantee identical stochastic training realizations, subsequent updates or final performance. A new random branch must not change the old branch's random stream if a training-time comparison is attempted.

Changing $M$ changes query-query attention, the maximum in ITC, averaged matching outputs and language-prefix length. For reduction, retain a declared subset of rows and compatible network weights, reset optimization state and realign through both stages. Select subsets under equal adaptation budgets, without claiming exact preservation.

For growth, retain old rows and initialize each new row independently or add distinct noise to copied rows. Exact duplicates can stay symmetric under deterministic training; dropout alone is not a guarantee of specialization. Rows share network weights but own their embeddings. New queries can learn through generation/matching and through ITC when they win the maximum. Inspect winning-query frequency and response sensitivity to image changes.

Use a new phase with fresh optimizer state. Select bridge peak rate, warmup and duration jointly on validation loss and task metrics; use a separate, more conservative candidate rate for reused visual weights if unfrozen. A changed query count is not initially preserving even when added rows or their projection are zero.

For exact initial behavior, retain the old query count/prefix and add a separate correction branch. Copy the selected query-path architecture and weights into a separate branch with its own parameters and independently initialized new query vectors. Run that branch on the same normalized image tokens to obtain image-conditioned states $R$. Compute $A=\operatorname{softmax}((ZW_Q)(RW_K)^\top/\sqrt h)RW_V$ using fresh nonzero maps, then $Z_{\mathrm{new}}=Z+AB+b$ with $B=0$ and $b=0$. Softmax is over new-query keys within each image; the correction has the old number of rows. Add no normalization after it. This separate branch has independent state and no update-trigger side effects. Initially the entire prefix is unchanged; $B$ can learn from a nonzero correction feature, while upstream data gradients are initially zero and open after $B$ moves. New state starts at zero. This adds internal capacity without increasing prefix length; subsequent prefix growth loses that equality.

### 6.3 Depth, image access and width

Removing blocks or image-access layers changes information paths. Preserve retained blocks' original cross-attention identities rather than renumbering and moving access accidentally. Compare shallow versus late removal under equal budgets. Text receives newly acquired visual evidence through subsequent self-attention, so the position of the final cross-attention matters.

For a preserving added block, compute its complete masked output $F(H,V)$ and use $H'=H+\tanh(a)[F(H,V)-H]$ with $a=0$. Place the gate after **all** new post-normalization operations, retain every old block and add no dropout on the bypass. Initialize the branch independently. The gate can receive a data gradient when the residual is nonzero; upstream branch data gradients start at zero. Active branch parameters may still move under regularization. Reset new state and retune gate/branch rates and warmup. Zero attention maps in an ordinary post-normalized block do not make it identity.

For narrower width $h'$, choose a head count dividing it and feed-forward width $4h'$, then rebuild embeddings, query/text feed-forward layers, attention and heads consistently. Incompatible BERT arrays cannot provide exact narrowing. A concrete fresh student uses independent Xavier maps, zero affine biases, identity LayerNorm parameters, independent $\mathcal N(0,0.02^2)$ query/token/position embeddings and the same vocabulary, masks and objectives; copy only shape-and-meaning-compatible arrays. Train both stages. Optionally add teacher-to-student token cross-entropy from a frozen old model on identical caption/answer histories, selecting its coefficient including zero under matched compute. Include teacher inference cost. This is a new student, not preservation of the original trajectory or budget.

### 6.4 Change visual or language backbones

For resolution change at fixed patch size, separate class and spatial position vectors, interpolate the spatial grid to the new dimensions and reattach the unchanged class vector. Declare interpolation and corner conventions; C1's CLIP/EVA helpers differ. Reuse compatible remaining weights. The feature distribution changes, so retune normalization, warmup and visual rates when unfrozen. Fixed query count does not remove the added visual and cross-attention work.

For visual width $d_v'$, replace external normalization and every image cross-attention key/value input map. Initialize them independently, retain compatible shared/query layers as a starting point and rerun representation alignment before language alignment. An adapter to old width is another learned mapping, not proof of semantic compatibility. Nonzero value/output maps permit image-dependent gradients; zeroing several consecutive new maps can create dead paths. Compare frozen versus selective visual unfreezing when the needed information is absent or inaccessible.

For a new language model, replace projection, tokenizer, masks, special tokens, context accounting and generation rules together. Reuse first-stage Q-Former if its visual/text contract fits, initialize a nonzero projection and repeat stage two. Equal embedding width does not mean equal coordinates. Keep the old artifact as baseline. New language weights stay frozen unless a separately declared adaptation changes this boundary; no universal new/old learning-rate ratio follows.

### 6.5 Instruction conditioning and video

The original stage-two image representation is computed without the instruction. Restore the text path as in §5.1, condition it on the instruction and train response-only generation, never placing answers inside Q-Former. InstructBLIP takes this direction. In its v1 Table 2, removing instruction-aware extraction lowers FlanT5-XL GQA from $48.4$ to $45.9$ under its instruction-tuning setup. Data balancing also affects outcomes; a text path alone is not the whole improvement. [R3, §§2.3–2.6, Table 2]

Restoration changes queries immediately. A concrete two-phase transition retains the selected stage-two projection unchanged in phase one; it adds no undefined correction map. Restore archived text embeddings/positions and text feed-forward layers. Train only those restored text-specific parameters first. Freeze learned queries, all shared/input-normalization/query/cross-attention parameters, external vision normalization, projection and both backbones. Keep differentiation through frozen Q-Former and language operations so restored text states can influence later query rows and response loss; freezing weights is not detaching states. Shared arrays belong to the frozen group in this phase even when a text path uses them.

In phase two, jointly train the complete conditioned Q-Former, external vision normalization and retained projection, with both backbones still frozen. Use response-only unsmoothed target-token negative log-likelihood from §4, never Q-Former answer input, in both phases. Reset all active moments/ages at each phase boundary; reinitialize no retained weights. Predeclare phase budgets and schedules using §4.4, and choose restored-text versus reused-bridge/projection rate multipliers, warmup and phase lengths on held-out instruction-response pairs under a fixed total tuning budget. Select the lowest finite response-token validation loss across declared validation points, record its phase and formatting, and report task metrics separately. A validation loss increase or negligible text-to-query gradients calls for inspecting masks and the phase split before increasing rates.

For a separate preserving variant, retain an old query-only path and use a copied **instruction-conditioned** Q-Former as the correction branch in §6.2; restore its text parameters as above and feed only the instruction. Keep the same zero final correction map and original prefix length. Its upstream data gradients initially wait for that map to move. This is a different proposal with extra compute. Adding zero-valued text rows directly to the original path does not preserve attention.

For a concrete video proposal, sample a declared number of frames at uniform timestamps including endpoints. Reject empty clips; duplicate the nearest available frame for requested times when necessary and retain its actual timestamp. Run the same encoder/queries per frame, concatenate projected outputs chronologically and insert existing-token frame-index/timestamp markers. Use an ordered decoder-only language interface for this proposal so markers and positions distinguish frames. Train with video-caption or video-question/answer pairs, scoring only responses; image captions do not invent action supervision.

Reuse visual/bridge weights, reset adaptation state and jointly select frame count, token budget, bridge rate and warmup on temporal validation tasks. Prefix changes mean no initial equivalence. Compare chronological, reversed and shuffled frames on order-dependent questions; static-object accuracy does not assess temporal reasoning. InstructBLIP provides a nearby frame-concatenation example, but this marked training proposal is not asserted to be its exact implementation. [R3, §2.5]

### 6.6 Diagnose a modification

Compare old model/old recipe, changed model/old recipe and changed model/targeted retuning within a fixed budget. Give the old model equal tuning effort when that differs. Track held-out loss, task outputs, image sensitivity, query diversity, temperature, prefix magnitudes and gradient/update norms. If visual prefixes are ignored, check masks and input gradients before enlarging the model. If only tiny rates work, inspect initialization and normalization before attributing failure to capacity.

Immediate equality, performance under the old recipe and performance after budgeted retuning answer different questions. Failed retuning alone does not distinguish unavailable information, capacity, supervision and optimization.

## 7. Specific limitations and implementable improvements

**Caption-relevant compression can omit important details.** Fixed queries need not retain small text, counts or relations unrewarded by captions. Instruction conditioning, resolution and backbone choice address different causes. Compare correct-image, shuffled-image and blank-image responses under identical prompts; insensitivity calls for a gradient/representation investigation.

A proposed auxiliary route reconstructs frozen spatial features from queries. For grid column/row $c,r$ in a width/height $w_g,h_g$, define $x=(c+1/2)/w_g$, $y=(r+1/2)/h_g$ and fixed receiver coordinates $p=(x,y,\sin(2\pi x),\sin(2\pi y))$. A fresh affine map turns $p$ into width-$h$ attention queries; independent maps turn $Z$ into keys/values. Apply scaled dot-product attention over all query rows of that image and an output affine map to width $d_v$. Predict each patch separately; exclude the class token and padding. Targets come from a fixed copy of the selected visual backbone before trainable external normalization, including when the student backbone is unfrozen. Compute fixed per-channel mean and variance over training spatial tokens, subtract that mean from each target channel, and divide by the square root of variance floored at $10^{-6}$. Minimize mean squared error over all valid patch/channel entries; stop target/statistic gradients and account for teacher storage/forward cost. Independently initialize the new attention/maps nonzero and give them fresh state. Select the auxiliary coefficient including zero on task validation with equal time/update budgets; discard the head at inference. This encourages retained detail but cannot recover information missing from frozen target features and may compete with useful compression. Reject it if gains vanish after matching compute or only reconstruction improves.

**Max-query gradients can produce uneven specialization.** A concrete alternative replaces the maximum by $\rho\log\!\left(M^{-1}\sum_m\exp(c_{ijm}/\rho)\right)$, with fixed $\rho>0$ and stable log-sum-exp. Smaller $\rho$ approaches the maximum. Initialize from the original checkpoint, reset temperature/optimizer state and select $\rho$ jointly with contrastive temperature and learning rate, retaining the original max as a candidate. This changes loss and negative selection. Compare task quality and assignment frequencies; uniform query use is not itself a goal. Smooth aggregation is a conventional proposal, not a novelty claim.

**Language knowledge can produce unsupported answers.** P1's failures do not identify the cause of every mistake. For bounded labels use complete candidate scoring; for open generation use evidence/answer supervision and a held-out unsupported-answer assessment. External retrieval would additionally require a defined evidence store, retrieval contract and citation/answer supervision. Those dependencies are absent here, so that extension is outside the implementation scope.

**Single-pair training does not define multi-image causal access.** Arbitrarily concatenated demonstrations can expose future images or consume the context budget. The video procedure above is a complete single-response task. General interleaved generation requires a visual-history mask at every response position and matching multi-image training sequences. Flamingo supplies a nearby design; BLIP-2 does not inherit it automatically. [R2, §3.1.3; P1, §5]

Account for the entire workload. Query self-attention has score/value work $O(M^2h)$ per block, while image cross-attention costs $O(MNh)$ plus key/value projection work $O(Nd_vh)$. Joint matching adds text length and positive/negative pair passes. Contrastive scoring costs $O(B^2Md_c)$ and needs candidate identities/features and gradient return. Frozen vision avoids its backward activations, but the external normalization remains trainable.

Second-stage training retains all frozen language weights and computes input gradients. A decoder's visual prefix increases attention and key/value-cache storage; encoder-decoder routing adds encoder and decoder-cross-attention work. Resolution, queries and frames affect different terms. Unfreezing adds visual gradients, Adam moments and backward activations. Retrieval stores corpus features and runs pairwise reranking. Include preprocessing, validation, generation and complete updates in resource comparisons; the paper's trainable-parameter ratio is not a throughput ratio.

## 8. Remaining gaps and sources

Exact historical manifests, checkpoint identities, tokenizer/library behavior, T5 split sampling and benchmark postprocessing remain unrecovered. C1's detached multiworker candidates, newline termination, removed text branch and preprocessing defaults differ from the explicit tutorial alternatives. Historical corpus reconstruction is excluded. Masks, gradients and preservation arguments were checked analytically, not executed; adaptations have no measured benefit.

Sources inspected November 11, 2026, Asia/Shanghai:

- **P1:** supplied PDF, [arXiv revision 3](https://arxiv.org/abs/2301.12597v3), §§2–5, Figures 1–7 and Tables 1–9; [publication identity](https://proceedings.mlr.press/v202/li23q.html).
- **C1:** [pinned official LAVIS](https://github.com/salesforce/LAVIS/tree/59273f651b9bffb193d1b12a235e909e9f826dda), Q-Former/stage models, visual encoders, gathers, processors and scheduler; exact file URLs/hashes are in the source record.
- **R1:** [BLIP revision 2](https://arxiv.org/html/2201.12086v2), §§3.1–3.3.
- **R2:** [Flamingo revision 1](https://arxiv.org/html/2204.14198v1), §§3.1–3.2.
- **R3:** [InstructBLIP revision 1](https://arxiv.org/html/2305.06500v1), §§2.3–2.6 and Table 2.
- **R4:** [Visual Instruction Tuning revision 2](https://arxiv.org/html/2304.08485v2), §§4.1–4.2.
- **Configuration:** [official BERT-base configuration](https://huggingface.co/google-bert/bert-base-uncased/raw/main/config.json), architectural constants, not a historical dependency lock.

## 9. Review status

Independent reconstruction precedes source checks. A document pass establishes neither executed correctness nor reproduced scores or measured benefit.
