# Method study: Swin Transformer

## Conclusion and scope

Swin provides a useful image backbone when a task needs fine spatial features, several output resolutions, and controlled attention cost. Its important change is a combination: small initial patches, a shrinking feature hierarchy, attention inside shared windows, and alternating window boundaries. The shift creates connections across earlier windows without requiring a separate sliding neighborhood for every query. It is not a guarantee of global communication in one block, arbitrary translation equivariance, or faster execution than every alternative.

For implementation, preserve coordinate identity, the two residual paths, the order of normalization and merging, and the distinction between window-boundary masks and padding. For customization, choose which information must remain accessible before choosing window size or depth. Changes to that accessibility can alter the learned function even when every weight tensor still loads successfully.

This study teaches the original attention backbone, classification learning and prediction, the appendix's shifted-window multilayer perceptron (MLP) variant, a complete semantic-segmentation construction, and concrete structural adaptations. It assumes introductory machine learning. Original pseudocode expresses operations rather than reproducing repository code. Detection is a backbone integration contract for an existing detector, not a new implementation of the four inherited detector families. Their matching, proposal and mask-head algorithms are outside the innovation being extracted; the limits of that handoff are explicit in Section 6.4.

The supplied PDF is **arXiv:2103.14030v2, 17 August 2021**, 14 pages, SHA-256 `dfdc7631fe2a35bb5892080b9c0eeadc4432d55cf1856f84bc88802efa877a7c`. Page references below refer to this file. Source access: 2026-11-09. P1 denotes that manuscript; C1 the pinned classification release; C2 the pinned segmentation release. External sources are listed in Section 10. Later code is evidence about that release, not proof of the exact program behind every paper result. No model was executed, trained or benchmarked for this report.

## 1. Method coverage

| Method or consequential choice | Construction taught | Why it belongs here |
|---|---|---|
| Patch embedding and hierarchical merging | Sections 4.1 and 4.5 | They determine spatial sampling, channels and dense-task interfaces. |
| Window and shifted-window attention | Sections 4.2–4.4 | These are the central interaction and efficient packing mechanisms. |
| Relative position bias | Section 4.3 and modification W | It changes attention scores and has window-dependent parameters. |
| Pre-normalization, MLP and residual learning | Sections 4.1, 4.4 and 5 | Shape compatibility alone does not preserve optimization behavior. |
| Classification, pretraining and fine-tuning | Sections 5 and 6.1 | Features must reach a supervised objective and final class prediction. |
| Swin MLP-Mixer appendix | Section 4.6 | It tests whether the macroarchitecture helps beyond content-dependent attention; its shift implementation differs. |
| Dense prediction | Sections 6.2–6.4 | Normalized stage outputs, label geometry and prediction aggregation are necessary to use the backbone. |
| Structural edits and cross-domain transfer | Sections 7–8 | The guide provides operations, initialization, state and training decisions together. |
| Concrete limits and improvements | Section 9 | The proposals address information paths and loss of detail, not merely missing experiments. |

The optional absolute-position embedding and class-token readout are ablation alternatives, not required components. The taught classifier uses relative bias and average pooling. Detailed detector internals, all later Swin derivatives, and masked-image pretraining are not additional methods introduced by P1. Swin V2 is used to bound scaling advice, not silently substituted for v1.

## 2. Construction and development

Start with a Vision Transformer (ViT) encoder: project image patches to vectors; compute query, key and value projections; mix values according to content-based attention; apply an MLP to each position; use normalization and residual additions. Swin inherits these operations and much of the supervised training recipe. A flat backbone has one spatial resolution and global pairwise attention, which is expensive at the fine sampling needed by dense tasks. P1 Sections 2–3 and Figure 1 identify these problems.

Swin changes the construction in three coupled steps. First, start from smaller patches and reduce spatial resolution between stages while increasing channel width. Second, restrict attention to disjoint windows. Third, offset the window grid in alternating blocks so information can cross old boundaries. Relative offsets contribute a learned attention bias; cyclic shifting is an implementation of the grid change, not a claim that opposite image borders are neighbors. Feature pyramids from convolutional neural networks (CNNs), residual learning, local attention and relative positions predate this combination. Chronology alone does not establish influence or priority.

The contemporary Pyramid Vision Transformer (PVT) is an important comparison: it also produces a shrinking hierarchy, but each query attends to spatially reduced keys and values over the image. Its reduction trades spatial detail for global reach; Swin retains detail inside local windows and obtains wider reach through successive operations. Thus hierarchy alone cannot identify Swin's distinctive contribution. This comparison is about operations, not a controlled performance ranking. [PVT, Section 3.3, Figure 4](https://arxiv.org/pdf/2102.12122v2)

Later LinMapper replaces content-dependent mixing with linear transformations. Its Table 1 uses 200-epoch training and tunes depth/width for non-attention models near a common computation budget. Attention reaches 80.5% for the shift configuration; the linear alternative reaches 79.7%. Table 7 shows that keeping Swin-T width/depth gives a different comparison from widening or deepening the substitute. These results support testing the macroarchitecture separately from its mixer; they do not establish that attention is useless or that hierarchy alone caused the original gains. [LinMapper, Tables 1 and 7](https://arxiv.org/pdf/2107.02174v2)

## 3. Diagrams, evidence and possible causes

### 3.1 What was visually inspected

P1 Figure 1, page 1, contrasts growing patch supports and multiple spatial outputs with a single-resolution ViT. Figure 2, page 2, shows that a shifted block spans boundaries of the previous partition. It does not show complete all-to-all interaction. Figure 3, page 4, fixes four stages, the Tiny depths, two residual additions per block, and normalization before attention and before the MLP. Figure 4, page 5, packs disconnected boundary regions into cyclically shifted windows, masks their unwanted interactions, and reverses the shift. The packing arrows must be interpreted together with the mask.

Tables 1–3 on pages 6–7, Tables 4–5 on page 8, and Tables 7–10 on pages 10–11 were inspected as rendered pages, including footnotes and settings. There are no uncertainty bars in these tables. The inspected later diagrams were PVT Figure 4, Video Swin Figures 1–3, and Swin V2 Figures 1–3. In V2 Figure 2 the vertical axis is logarithmic feature variance, not accuracy; the huge-model pre-normalization trace comes from training before a crash. A visual source log records the inspection scope separately.

### 3.2 Results that affect engineering decisions

DeiT denotes the data-efficient image Transformer baseline; COCO is the Common Objects in Context benchmark. The optimizer used in many comparisons is adaptive moment estimation with decoupled weight decay (AdamW). HTC++ denotes the paper's enhanced Hybrid Task Cascade detector.

| Observation in P1 | Conditions and interpretation |
|---|---|
| Removing the shift changes Swin-T top-1 from 81.3 to 80.2, box average precision (AP) from 50.5 to 47.7, mask AP from 43.7 to 41.5, and mean intersection over union (mIoU) from 46.1 to 43.3. | Table 4, ImageNet-1K, COCO and ADE20K. A relatively direct component comparison under the stated recipes; it supports cross-window communication in these settings. It does not prove that every second block must shift in every task. |
| Relative bias gives 81.3 top-1 and 46.1 mIoU; no positional term gives 80.1 and 43.8. Absolute plus relative bias gives 81.3 and 44.0. | Table 4. More positional mechanisms are not uniformly better. Removing content-dependent dot products still gives 79.3 top-1, but this remains a softmax-based position-dependent mixer, not the appendix's spatial MLP. |
| Swin-T cyclic shifting runs at 755 images/s; naive padding at 670; an optimized sliding implementation at 488. | Table 5, the paper's V100 implementation. Table 6 gives sliding attention 81.4 top-1 versus 81.3 for shifting; shifting is not uniformly more accurate. Packing and kernel reuse are plausible efficiency causes. These are not predictions for current hardware. |
| Swin-T gives 81.3 top-1 at 4.5G operations and 755.2 images/s; DeiT-S gives 79.8 at 4.6G and 940.4 images/s. | Table 1, 224-pixel single-crop evaluation. Swin has higher accuracy and lower throughput here. Similar operation counts do not imply similar latency. Capacity and architecture both differ. |
| With Cascade Mask R-CNN, Swin-T gives 50.5 box AP versus 46.3 for ResNet-50. | Table 2: 86M versus 82M system parameters, 745G versus 739G operations, 15.3 versus 18.0 frames/s. The detector is held fixed, but the backbone and its cost change. DeiT requires an added pyramid adapter. |
| The headline detector reaches 58.7 box AP and 51.1 mask AP. | Table 2(c), COCO test-dev, Swin-L with ImageNet-22K pretraining, HTC++, longer training, stronger augmentation, soft non-maximum suppression, an extra global-attention layer, and multiscale testing. It is a system result, not the shift's isolated effect. |
| UperNet with Swin-L reaches 53.5 validation mIoU and 62.8 test score. | Table 3: ImageNet-22K pretraining, larger training crop and multiscale evaluation. The test score is a different reported measure, with train-plus-validation training; it is not another validation mIoU. |
| The appendix's Swin-Mixer-B improves from 80.3 to 81.3 top-1 when shifting is enabled. | Table 10, same reported 61M parameters and 10.4G operations. Its comparison with global MLP-Mixer also changes macroarchitecture and other settings, so that larger gap is not a clean shift ablation. |

A manuscript inconsistency remains: Table 1 lists Swin-B at 224 pixels as 83.5, whereas the adjacent discussion and Table 8 use 83.3. Do not silently reconcile the numbers. Table 9 also shows that switching a convolutional baseline to AdamW helps one model and hurts another; an optimizer change cannot be assigned one universal contribution.

The defensible attribution is conditional: the direct ablation supports shifting and relative bias within this design; the hierarchy supplies useful dense interfaces; the packing implementation contributes efficiency; capacity, pretraining, augmentation and downstream systems contribute to headline comparisons. To discriminate causes in a new task, hold the hierarchy, data, head and budget fixed when comparing mixers; separately compare alternative cross-window routes at matched cost. If training is retuned, give the baseline the same tuning opportunity. This is an evaluation design, not an experiment performed here.

## 4. Implement the backbone

### 4.1 Define the tensors and basic operations

Let an image batch have shape $B\times H_0\times W_0\times D$, with channels last for explanation. $D=3$ in the original image setting. Normalize each channel with the preprocessing statistics associated with the checkpoint; do not change color order accidentally. Let the patch side be $p$, stage width $C_s$, number of heads $a_s$, head width $d_s=C_s/a_s$, window side $M$, and stage depth $L_s$. These are different quantities: depth counts blocks; a window side counts feature-map tokens, not input pixels. Require integral head width.

For each non-overlapping $p\times p$ patch, flatten channels and spatial positions in a documented order and apply a shared affine projection from $p^2D$ to $C_1$. Apply layer normalization over the channel axis of each token. For a vector $x$ of length $C$, define

$$
\operatorname{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{v+\epsilon}}+\beta,
\qquad \mu=C^{-1}\sum_c x_c,\qquad v=C^{-1}\sum_c(x_c-\mu)^2.
$$

Use positive $\epsilon$ and stable accumulation. The affine scale and offset are learned; there are no running batch statistics. The convolutional patch implementation in C1 has the same linear operation, but checkpoint conversion must match its channel and kernel ordering. The token MLP uses the Gaussian error linear unit (GELU): $\operatorname{GELU}(xW_1+b_1)W_2+b_2$, with widths $C\rightarrow rC\rightarrow C$ and $\operatorname{GELU}(z)=z\Phi(z)$, where $\Phi$ is the standard normal cumulative distribution. An approximation must be declared if exact checkpoint equivalence matters.

For the dense-image profile, **before patch projection**, pad the normalized image on its bottom and right to multiples of $p$, using zero in normalized-input space. With affine channel preprocessing, this corresponds to the preprocessing mean in raw pixel space. Keep the unpadded size and pixel-validity map; a partial edge patch is retained if it contains any real pixel. The initial token grid is $\lceil H_0/p\rceil\times\lceil W_0/p\rceil$. This C2-style operation is separate from external batch padding, temporary attention-window padding and odd-grid merge padding. The tutorial processes different image shapes separately or batches equal shapes; an external padded batch needs its own per-image geometry and pooling contract. Labels and output validity never acquire real supervision merely because the image was padded.

For an input of $225\times224$ with $p=4$, add three bottom rows before projection and obtain $57\times56$ tokens, then stage grids $29\times28$, $15\times14$ and $8\times7$ after ceiling-based merges. A floor-based extractor would discard the last real image row and is a different method. Temporary window padding at the first stage expands to $63\times56$ for $M=7$, then is removed before that block's residual addition. The final pixel prediction is still mapped to $225\times224$.

P1's Tiny configuration is $p=4$, $C_1=96$, depths $(2,2,6,2)$, widths $(96,192,384,768)$, heads $(3,6,12,24)$, $M=7$, and $r=4$. Small increases the third-stage depth to 18. Base starts at width 128 and Large at 192, with the Small depth pattern. All use head width 32, giving Base heads $(4,8,16,32)$ and Large heads $(6,12,24,48)$. These are published configurations, not universal size recommendations. At input size $224\times224$, Tiny produces $56\times56$, $28\times28$, $14\times14$, and $7\times7$ maps.

### 4.2 Construct windows before optimizing their packing

The simplest correct reference is to assign each token with original coordinates $(u,v)$ a logical window:

$$
g_s(u,v)=\left(\left\lfloor\frac{u-s}{M}\right\rfloor,\left\lfloor\frac{v-s}{M}\right\rfloor\right),
\qquad s\in\{0,\lfloor M/2\rfloor\}.
$$

Tokens with equal identifiers may attend to each other. Boundary windows can be smaller. This grouping directly defines the desired nonperiodic geometry. Different images never share a window. Blocks alternate regular and shifted grouping within each stage. C1 disables shifting and reduces the effective window if the fixed stage resolution is no larger than its configured window; for Tiny's final $7\times7$ stage, both blocks therefore attend to the whole stage without a shift.

C2's dense profile instead keeps the configured window and alternating shift, padding dynamically even on small stages. Choose one profile explicitly. The following packing algorithm supports either profile once its effective window and shift are supplied; the two profiles do not promise identical small-stage behavior.

For efficient packing, first extend the feature grid on the bottom and right to dimensions $H_p=M\lceil H/M\rceil$ and $W_p=M\lceil W/M\rceil$. Roll by $(-s,-s)$, partition the resulting grid into contiguous $M\times M$ windows, and flatten each in row-major order. Carry original coordinates with each slot. Within each packed window, allow a pair only if its original coordinates have equal $g_s$. This mask separates the image-border fragments accidentally brought together by cyclic packing. Reverse the partition and roll before cropping back to $H\times W$.

There are two distinct padding policies. **Released dense-backbone compatibility** follows C2: pad normalized features with zeros, use the cyclic-boundary mask, and allow padded slots in attention. Such slots can acquire nonzero keys and values through projection biases. **Strict valid-key masking**, an optional modification, additionally removes padding keys and discards padding query outputs. It changes boundary behavior and is not silently equivalent to C2. The core classification example needs neither policy because its grids divide evenly. A window mask must be rebuilt or cached by spatial dimensions, window, shift, padding policy, device and numeric representation; it is not a learned parameter.

### 4.3 Compute attention and relative positions

For one window with $n=M^2$ slots, project the normalized input to $Q,K,V\in\mathbb{R}^{a\times n\times d}$. C1 uses learned biases for all three. Within head $h$, calculate logits and output:

$$
\ell_{hij}=\frac{Q_{hi}\cdot K_{hj}}{\sqrt d}+T_h[\rho(i,j)],\qquad
A_{hij}=\frac{\exp(\ell_{hij}-m_{hi})}{\sum_{k\in S_i}\exp(\ell_{hik}-m_{hi})},\qquad
O_{hi}=\sum_{j\in S_i}A_{hij}V_{hj}.
$$

$S_i$ is the allowed key set from Section 4.2; other weights are zero. $m_{hi}$ is the maximum allowed logit. Set logits and softmax accumulation to a sufficiently stable precision. A valid query must have an allowed key, normally itself. Skip a query with an empty allowed set and emit zero instead of computing a softmax over all negative infinities. C1/C2 approximate forbidden logits by adding $-100$; an exact Boolean exclusion is the taught mathematical policy and avoids treating that finite number as a theorem.

The learned table $T$ has shape $(2M-1)^2\times a$, shared across windows but **not** across blocks. For local row-major positions $(r_i,c_i)$ and $(r_j,c_j)$ in a packed window,

$$
\rho(i,j)=(r_i-r_j+M-1)(2M-1)+(c_i-c_j+M-1).
$$

Preserve query-minus-key orientation and axis order when loading a checkpoint. Masked pairs do not become valid because they have a bias-table entry. For $M=2$, the pair from local $(0,0)$ to $(1,0)$ has index 1; its reverse has index 7. Swapping the sign silently swaps learned directional preferences.

Concatenate head outputs in their original order and apply a learned $C\times C$ output projection and bias. Relative bias changes attention probabilities; it is not added to token embeddings. Window sharing is parameter sharing, not an average across different images or windows. Gradients accumulate through every use of each block's projections and bias table.

### 4.4 Put attention inside the residual block

```text
SWIN_BLOCK(X, M, s, strict, parameters, training):        # one H × W × C grid
    U = pad_bottom_right(channel_layer_norm(X), to_multiples_of=M, value=0)
    Hp,Wp = grid_shape(U); Y = zeros_like(U)
    for packed window origin a,b in range(0,Hp,M) × range(0,Wp,M):
        for slot i in [0,M*M):
            r[i],c[i] = divmod(i,M)
            u[i],v[i] = (a+r[i]+s) mod Hp, (b+c[i]+s) mod Wp
            valid[i] = u[i]<H and v[i]<W
            group[i] = (floor((u[i]-s)/M), floor((v[i]-s)/M))
            packed[i] = U[u[i],v[i]]
        Q,K,V = split_heads(three_affine_projections(packed))
        for slot i:
            J = [j for j in slots if group[i]==group[j] and (not strict or valid[j])]
            if (strict and not valid[i]) or J is empty: continue     # leaves Y zero
            for head h:
                for j in J:
                    k = (r[i]-r[j]+M-1)*(2*M-1) + c[i]-c[j]+M-1
                    score[j] = dot(Q[h,i],K[h,j])/sqrt(head_width) + table[k,h]
                p = dropout(softmax(score, axis=J), attention_rate, training)
                heads[h] = sum_j(p[j]*V[h,j])
            Y[u[i],v[i]] = dropout(affine(concat(heads)), projection_rate, training)
    X = X + stochastic_depth(Y[:H,:W], training)
    U = dropout(GELU(affine(channel_layer_norm(X))), mlp_rate, training)
    return X + stochastic_depth(dropout(affine(U), mlp_rate, training), training)
```

C1 uses fixed divisible grids and can disable the shift at the last stage. C2 permits normalized zero-padding keys. The optional strict branch removes them before softmax. The releases use a finite boundary penalty where this block excludes a pair exactly. [C1 `WindowAttention`, `SwinTransformerBlock`, and `PatchMerging`](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/models/swin_transformer.py)

Partitioning, bias indexing and the softmax are defined above; the pseudocode does not delegate the innovation to an opaque attention call. An inverse operation restores the same token identities and channel order, not merely a compatible shape. Projection and MLP dropout, if enabled, scale retained elements by the inverse keep probability during training and are disabled at evaluation. Published v1 classification defaults use zero attention/projection dropout.

If attention-probability dropout is enabled, apply independent scaled Bernoulli masks **after softmax and before multiplying by values**. Do not renormalize the surviving probabilities. A nonzero choice changes training noise; evaluation uses the undropped probabilities.

Stochastic depth independently keeps or drops a residual branch for each image: multiply the branch by $z/(1-q)$, with $z\sim\operatorname{Bernoulli}(1-q)$ and $0\le q<1$. Broadcast that factor across its spatial and channel axes. The two branch calls draw independently; windows belonging to one image do not draw separate branch masks. At evaluation use the full branch. C1 increases the drop probability linearly along the complete block list. Deleting or adding blocks therefore also changes a default depth-based schedule unless it is deliberately preserved.

An error-revealing example is a one-dimensional slice of an $8\times8$ grid with $M=4$ and $s=2$. One packed row contains original columns $(6,7,0,1)$. Their logical identifiers are $(1,1,-1,-1)$, so columns 7 and 0 cannot attend. By contrast, original columns 3 and 4 have the same shifted identifier and can communicate. An unmasked roll gets the second property but incorrectly creates the first connection. No training is needed to identify this error analytically.

### 4.5 Merge patches and expose stage outputs

After every stage except the last, collect each $2\times2$ neighborhood in the order top-left, bottom-left, top-right, bottom-right. Concatenate to $4C$, normalize **those $4C$ channels**, and apply a bias-free linear projection to $2C$. This halves each spatial dimension. C1 requires even dimensions; C2 pads odd bottom/right edges first. Table 7's compact listing places the projection and normalization ambiguously; the taught v1 order follows the inspected implementations, not a guessed interpretation of that listing.

For a neighborhood with scalar channels $\begin{bmatrix}a&b\\c&d\end{bmatrix}$, the projection receives $\operatorname{LN}([a,c,b,d])$. A row-major implementation feeding $[a,b,c,d]$ must permute checkpoint projection inputs and normalization parameters consistently. Normalizing after projection is another model. The reduction from $4C$ values to $2C$ is generally non-invertible; later attention cannot recover every discarded detail.

```text
BACKBONE(image):
    I = pad_bottom_right(image, to_multiples_of=p, value=0) if dense else image
    X[r,c] = layer_norm(flatten(I[p*r:p*(r+1),p*c:p*(c+1),:]) @ Wpatch + bpatch)
             for each patch row r and column c  # within-patch order: row, column, channel
    outputs = []
    for stage in ordered_stages:
        for block_index in stage:
            M = configured_window; s = (block_index mod 2)*floor(M/2)  # zero-based
            if fixed_profile and min(grid_shape(X)) <= M: M = min(grid_shape(X)); s = 0
            X = SWIN_BLOCK(X, M, s, strict, block.parameters, training)
        outputs.append(output_layer_norm_for_this_stage(X))
        if another_stage_follows:
            if dense: X = pad_bottom_right(X, to_multiples_of=2, value=0)
            require both grid dimensions even
            for each reduced position r,c:
                a,b = 2*r,2*c
                joined = concat(X[a,b], X[a+1,b], X[a,b+1], X[a+1,b+1])
                next[r,c] = layer_norm(joined, merge_norm) @ merge_weight
            X = next
    return outputs
```

For dense prediction, C2 exports a separately normalized copy of each **pre-merge** stage output; that output normalization does not replace the state carried into the next stage. Initialize new output normalizations to scale one and offset zero. C1 classification only needs the final output normalization. For $224\times224$ Tiny, the last result has 49 tokens of width 768. Reshaping a flattened sequence into the wrong grid can preserve the token count while breaking every downstream spatial correspondence.

### 4.6 Implement the appendix's Swin MLP-Mixer

Retain patching, merging, the two pre-normalized residual branches and the token MLP. Replace the attention branch with a learned **spatial** linear map per head. Reshape a window to $a\times M^2\times d$. For each head $h$ and channel-within-head $c$, use

$$
Y_{h,i,c}=\sum_{j=1}^{M^2}U_{h,i,j}X_{h,j,c}+b_{h,i}.
$$

The spatial matrix is shared across the $d$ channels and all windows of that block. Different heads and blocks have independent matrices. There are no query/key/value projections, attention softmax or relative-bias table in this branch. C1 implements this operation with a grouped pointwise convolution after a reshape; a plain matrix multiplication is sufficient to understand it.

For shifted blocks, normalize the original grid and then pad on the top/left by $M-s$ and bottom/right by $s$, partition into regular windows, apply the spatial matrix, reverse the partition and crop away that padding. This creates the offset grid without wrapping. Zero input slots contribute zero to the matrix product; the output bias is still present. Do not add an attention-style $-100$ mask to a linear mixer. A same-sized cyclic implementation would need to remove each forbidden matrix coefficient and maintain the correct local-slot correspondence; the released padding procedure avoids that separate derivation.

```text
spatial_mlp_branch(X,M,s):                   # divisible stage, one image
    H,W,C = shape(X); U = channel_layer_norm(X)
    pre = M-s if s>0 else 0; post = s if s>0 else 0
    padded = pad(U,top=pre,left=pre,bottom=post,right=post,value=0)
    Y = zeros_like(padded)
    for a,b in window_origins(padded, stride=M):
        x = reshape(padded[a:a+M,b:b+M,:],[M*M,heads,head_width])
        for h,i,c: y[i,h,c] = bias[h,i]+sum_j(matrix[h,i,j]*x[j,h,c])
        Y[a:a+M,b:b+M,:] = reshape(y,[M,M,C])
    X = X + stochastic_depth(Y[pre:pre+H,pre:pre+W,:], training)
    return X + stochastic_depth(token_MLP(channel_layer_norm(X)), training)
```

A shifted left boundary reads zero beyond the first true column. A spatial weight pointing there cannot read the last column. The input padding implements the shift without wrapping. [C1, `SwinMLPBlock.forward`](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/models/swin_mlp.py)

Initialize a fresh spatial matrix with independent uniform values in $[-1/\sqrt{M^2},1/\sqrt{M^2}]$ and zero bias as an explicit tutorial choice; the release leaves its convolutional initializer to the framework default. Reuse the classification objective below. P1's notation D6/D12/D24 refers to channels per spatial-mixing head, not number of layers. Reducing this quantity changes parameter sharing. A change in window size changes both axes of $U$; attention's two-dimensional bias interpolation does not specify a valid spatial-matrix conversion. A fresh mixer is fully defined; exact reuse would require a declared correspondence between input and output slots.

## 5. Initialization, learning and complete cost

### 5.1 Separate published settings from release defaults

P1 Appendix A2.1 specifies ImageNet-1K training for 300 epochs, effective batch 1,024, AdamW peak learning rate $10^{-3}$, weight decay $0.05$, 20 warmup epochs, cosine decay and global gradient-norm clipping at 1. Maximum stochastic-depth probabilities are $0.2$, $0.3$, $0.5$ for Tiny, Small and Base. It uses RandAugment, Mixup, CutMix and random erasing, but no repeated augmentation or exponential moving average. Larger-resolution fine-tuning uses 30 epochs, constant learning rate $10^{-5}$, weight decay $10^{-8}$ and stochastic depth $0.1$. The 22K pretraining regime instead uses 90 epochs, batch 4,096, peak rate $10^{-3}$, weight decay $0.01$, a five-epoch warmup and linear decay. Its subsequent 1K fine-tuning uses 30 epochs, batch 1,024, constant rate $10^{-5}$ and decay $10^{-8}$.

C1's current configuration contains clipping at 5 rather than the manuscript's 1. Its base learning rate $5\times10^{-4}$ is rescaled by effective batch divided by 512, including accumulation, yielding $10^{-3}$ at batch 1,024. Do not rescale an already effective learning rate a second time. Its scheduler has a warmup-prefix option. C2's Tiny segmentation configuration uses stochastic depth $0.3$, whereas P1 Appendix A2.3 says $0.2$. These differences must be selected and recorded, not blended into an alleged exact reproduction.

For a standalone v1 tutorial, initialize linear weights and relative-bias entries with a zero-mean normal of standard deviation $0.02$, truncated to two standard deviations, biases to zero, and layer-normalization scale/offset to one/zero. Initialize the patch projection with independent uniform weights in $[-1/\sqrt{p^2D},1/\sqrt{p^2D}]$ and zero bias. These explicit truncation and patch-bias choices remove dependency-default ambiguity; C1 only explicitly sets its linear and normalization initializers and otherwise delegates its convolution. Record them as tutorial choices. Use a new class head when label identities change even if the number of labels is unchanged.

### 5.2 Define the objective and parameter update

For image $b$, average the final normalized tokens, apply a class affine layer, and obtain logits $z_b$. With $K$ classes and a probability target $y_b$, use

$$
p_{bk}=\operatorname{softmax}(z_b)_k,\qquad
\mathcal L=-\frac1B\sum_{b=1}^{B}\sum_{k=1}^{K}y_{bk}\log p_{bk}.
$$

When label smoothing is used, replace a one-hot vector $e_k$ by $(1-\varepsilon)e_k+\varepsilon/K$. Mixup applies the same sampled convex coefficient to two images and their targets. CutMix copies a rectangular image region and uses its **realized clipped area fraction** for target mixing. Smoothing is applied once. C1 defaults include smoothing $0.1$, Mixup beta-shape $0.8$ and CutMix beta-shape $1.0$; these are recipe choices, not defining properties of Swin. Random crop/flip changes image geometry before patching; random erasing changes pixels without introducing a new class target. A minimal teaching baseline may omit these augmentations but must not be reported as the paper's recipe.

AdamW maintains first and second gradient moments for every trainable parameter. At successful update $t$, update moments with coefficients $\beta_1,\beta_2$, form bias-corrected $\widehat m_t,\widehat v_t$, and apply

$$
\theta_{t+1}=(1-\eta_g(t)\lambda_g)\theta_t-
\eta_g(t)\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon_{\mathrm{opt}}}.
$$

Initialize $m_0=v_0=0$. With $g_t$ the combined, unscaled and clipped gradient, update $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ and $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$ elementwise. Use $\widehat m_t=m_t/(1-\beta_1^t)$ and $\widehat v_t=v_t/(1-\beta_2^t)$, with this moment counter starting at 1 for the first successful update. The schedule's zero-based step index is a separate convention; keep their relationship explicit when saving state.

C1 defaults are $(\beta_1,\beta_2)=(0.9,0.999)$ and $\epsilon_{\mathrm{opt}}=10^{-8}$. Biases, one-dimensional normalization parameters, and relative/absolute position parameters receive no decay in its grouping. Other matrices receive the selected decay. This is decoupled weight decay, not an extra loss term passed through Adam's moments.

```text
TRAIN_UPDATE(microbatches, global_denominator, successful_update_index):
    if global_denominator is zero: reject this update before model forwards
    snapshot any mutable normalization buffers and forward counters
    clear gradients
    for microbatch:
        construct paired images and targets under the chosen augmentation
        compute logits and the SUM of per-image losses
        backpropagate loss_sum / global_denominator
    combine distributed gradients with the declared sum/mean convention
    unscale gradients if loss scaling is used
    if any gradient is nonfinite:
        skip parameter/moment/schedule update; adjust the scaler; clear gradients
        restore the snapshotted normalization buffers and forward counters
    else:
        clip the global gradient norm at the selected threshold
        set each parameter group's rate for this successful update
        update moments and parameters once
        advance the schedule; clear gradients
```

If distributed communication averages gradients over $R$ workers, multiply each local loss sum by $R$ before dividing by the global sample count. If it sums gradients, do not add that factor. Unequal last microbatches need their actual counts; averaging their separate means changes sample weights. Gradients from all windows of one image belong to the same image loss. No window becomes an independent label. For ordinary classification with layer normalization, accumulation can reproduce a larger batch's objective given identical samples and augmentation partners; it need not reproduce random draws, floating-point order or a different Mixup pairing pool. Retain only the current microbatch graph plus accumulated parameter gradients.

Specify a schedule in optimizer updates, not ambiguous batches. One explicit tutorial cosine schedule linearly moves from $\eta_{\mathrm{start}}$ to $\eta_{\mathrm{peak}}$ for $T_w$ successful updates, then uses $\eta_{\min}+\frac12(\eta_{\mathrm{peak}}-\eta_{\min})[1+\cos(\pi(t-T_w)/(T-T_w))]$ until $T$, with $0\le T_w<T$; omit warmup when $T_w=0$. Parameter-group multipliers scale this curve. The paper's epochs determine $T$ only after dataset size, sampling, effective batch and partial-batch treatment are fixed. Changing training length requires choosing a new endpoint; truncating a long schedule is a different experiment. Save weights, moments, update count, scheduler/scaler state, normalization buffers/counters, random-generator state, label map and preprocessing configuration for resumable training.

### 5.3 Count the whole procedure

For $N=HW$ valid stage tokens, an unpadded attention block has projection work approximately $4NC^2$ and attention products $2NM^2C$, versus $2N^2C$ for global attention products. The token MLP adds approximately $2rNC^2$. Use padded token counts for actual packed work. At $56\times56$, $M=7$, each head forms $64\times49^2=153{,}664$ attention entries instead of $3136^2=9{,}834{,}496$. This 64-fold entry reduction is not a 64-fold training speedup.

Add patch projection, merging, normalization, movement between layouts, masking, heads, gradients, optimizer updates and communication. Parameters, their gradients and two Adam moments all occupy storage; mixed precision may add master weights and a scaler. Training also retains or recomputes activations. Recomputing blocks saves activation storage but must reproduce stochastic-depth/dropout draws and adds computation. Attention remains linear in image area only for fixed channel sizes and fixed window size. A larger window, full-image attention appended to HTC++, or a large decoder changes the account.

Validation includes preprocessing, decoding, inverse geometry, metric accumulation and every test view. Segmentation stores class-score maps and overlap counts; global pooling in a decoder can couple distant features even when the backbone is local. The appendix's MLP shift adds padded boundary windows, unlike cyclic attention. Include that padding in its cost. Hyperparameter searches consume complete runs and selection data; operation counts do not establish wall time or deployment savings.

## 6. Connect features to complete predictions

### 6.1 Classification

For the fixed divisible image profile, average all final normalized tokens, apply the class head, softmax if probabilities are needed, and choose the largest score; use the saved class-index map to return a label. Set the model to evaluation mode. Report single-crop top-1 only when that is the evaluation actually used. A variable-size adaptation must choose either pooling over all padded output slots or a documented valid-support average; changing the denominator changes predictions. Prefer processing images separately or in equal-shape batches when padding semantics are uncertain.

### 6.2 Semantic-segmentation data and decoder

Use a per-pixel class map with the image. Apply identical sampled resize, crop, flip and pad geometry to image, label map and validity map. Use smooth image interpolation and nearest-neighbor label interpolation; never blend class identifiers. Pixel normalization and color changes apply only to the image. In ADE20K's released pipeline, original background label zero is ignored and the remaining labels are shifted to contiguous class indices; padding uses ignore label 255. In another dataset, construct the label map from its schema rather than copying that convention. Keep original size, resized size, crop offset, flip and padding metadata.

The inherited Unified Perceptual Parsing Network (UperNet) decoder combines the four normalized stage maps. C2 supplies the following construction; an implementation need not import it to understand the dataflow. Let $F_1,\ldots,F_4$ have channel widths $C_1,\ldots,C_4$. A convolution at stride one computes a learned weighted sum over its spatial neighborhood and channels, with symmetric zero padding for a $3\times3$ kernel. Its usual decoder wrapper applies normalization and a rectified linear unit, $\max(0,x)$.

1. On $F_4$, average-pool to grids of sides 1, 2, 3 and 6. For target bin $i$ in an axis of input size $H$ and target size $k$, use rows from $\lfloor iH/k\rfloor$ through $\lceil(i+1)H/k\rceil-1$; do the same for columns and divide by the number of included positions. Apply a separate $1\times1$ convolution, normalization and activation to each pooled map, producing width 512, then bilinearly resize each to $F_4$'s size.
2. Concatenate those four maps with $F_4$ and apply a $3\times3$ wrapped convolution to width 512. This is the top pyramid map. Project $F_1,F_2,F_3$ separately to width 512 with wrapped $1\times1$ convolutions.
3. From coarse to fine, bilinearly resize each current pyramid map to the **exact** next finer map size and add it. Apply separate wrapped $3\times3$ convolutions to the three finer results. Resize all four results to $F_1$'s size, concatenate and apply another wrapped $3\times3$ convolution to width 512.
4. Apply channel dropout with probability 0.1 during training, then a $1\times1$ affine classifier to produce $K$ pixel logits. Resize logits to the target image grid. An auxiliary head on $F_3$ uses a wrapped $3\times3$ convolution to width 256, dropout and a $1\times1$ class projection. It is trained but unused for final predictions.

C2 uses synchronized batch normalization in these wrappers, unlike the backbone's layer normalization. Define the tutorial contract explicitly: for each channel, gather statistics over all spatial positions and images in the declared worker group, including padded features. Weight workers by their actual participant counts. With total count $n>1$, use $\mu=n^{-1}\sum_i x_i$, $v=n^{-1}\sum_i(x_i-\mu)^2$, and output $\gamma(x_i-\mu)/\sqrt{v+10^{-5}}+\beta$. Differentiate through the group statistics; distributed backward must include the same participants. Initialize learned $\gamma=1$, $\beta=0$, running mean $\overline\mu=0$, running variance $\overline v=1$, and a forward counter at zero. For each ordinary training forward, update the detached buffers:

$$
\overline\mu\leftarrow0.9\overline\mu+0.1\mu,\qquad
\overline v\leftarrow0.9\overline v+0.1\frac{n}{n-1}v.
$$

Increment the counter once. Evaluation uses the saved running statistics with the same epsilon and affine parameters, without updating or synchronizing them. The biased forward variance and unbiased running estimate are explicit choices consistent with the documented batch-normalization convention. These choices do not identify C2's historical dependency version. [Synchronized normalization](https://docs.pytorch.org/docs/2.15/generated/torch.nn.SyncBatchNorm.html), [variance convention](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm2d.html)

The count constraint applies to the one-bin pooling branch too; a single image on one worker gives only one participant there. Reject that training configuration or choose the group-normalized alternative below. Statistics update per microbatch forward, not once per optimizer step. Activation recomputation must reuse forward randomness and suppress a second buffer/counter update. Before forwarding a segmentation update, compute its global valid-label count from targets; reject an all-ignored update before any normalization mutation. For a nonfinite gradient, the tutorial restores every snapshotted running buffer/counter while skipping the optimizer update. This rollback is a declared tutorial policy, not a claim about C2's runner. Other random draws may still advance. Save and restore these buffers with a decoder checkpoint; initialize them for a new decoder and hold them fixed when freezing the entire decoder's behavior. Gradient accumulation cannot recreate statistics from one larger simultaneous batch.

The small-batch alternative uses group normalization. Select the largest channel-count divisor no greater than 32 that leaves at least two channels per group; this is a tutorial starting rule, not an optimum. Within each image and group, compute mean and biased variance over all group channels and spatial positions, then apply the same epsilon and learned per-channel affine formula. Use these input statistics in training and evaluation; there are no running buffers. The two-channel minimum avoids a one-scalar group in the pooled branch. Reinitialize normalization affine parameters and retune after this replacement. [Group-normalization definition](https://docs.pytorch.org/docs/2.15/generated/torch.nn.GroupNorm.html)

The tutorial initializes new decoder convolution weights with an independent zero-mean normal of variance $2/f_{\mathrm{in}}$, zero biases, and normalization scale/offset one/zero; the final class projection uses a zero-mean normal of standard deviation $0.01$. These are declared starting choices for a fresh decoder, not verified historical initialization. Do not use the ImageNet class head as a pixel classifier merely because dimensions happen to match.

### 6.3 Segmentation loss, aggregation and output

Let $V$ be the valid labeled pixels in the complete update. The tutorial objective is

$$
\mathcal L_{\mathrm{seg}}=-\frac{1}{|V|}\sum_{i\in V}\log p_i[y_i]
-\frac{0.4}{|V|}\sum_{i\in V}\log p^{\mathrm{aux}}_i[y_i].
$$

Both heads backpropagate through the shared backbone; the auxiliary path is not detached. Ignore pixels contribute neither numerator nor denominator. Skip an update with no valid pixels. The inspected C2 loss wrapper instead computes unreduced cross entropy with ignored pixels set to zero and then averages the entire tensor unless an averaging factor is supplied. Its effective denominator can include ignored positions. The valid-pixel denominator above is an explicit teaching choice and must be implemented at the loss reducer, not inferred from `ignore_index`. With unequal valid counts, sum numerators and counts across microbatches/workers using Section 5.2's communication convention; do not average per-crop means.

For bilinear resizing, use the same half-pixel convention throughout: an output coordinate $i$ maps to $(i+1/2)H_{\mathrm{in}}/H_{\mathrm{out}}-1/2$, with boundary handling fixed by the chosen interpolation implementation. C2 uses `align_corners=False`. Remove artificial padding before mapping logits to the original image size. For a single whole-image view, resize logits to original coordinates, softmax over classes, undo any flip, and take the class argmax per pixel.

For the tutorial's explicit initial patch padding, upsample decoder logits first to that patch-padded input extent and pad the training target/validity to the same extent with ignored entries. Crop logits back to the unpadded transformed-image size before inverse resampling. Thus a $225\times224$ example is decoded over $228\times224$, cropped to $225\times224$, then mapped to its original coordinates. C2's encoder-decoder resizes to the image tensor supplied to it; reproduce this tutorial geometry by supplying the explicitly pre-padded tensor and retaining the crop metadata. Letting only the backbone pad internally while decoding directly to the unpadded size selects a different boundary-resize convention. Temporary window/merge padding does not enlarge the output image extent.

If inference uses overlapping crops, place each crop's logits in its resized-image coordinates, sum logits and divide by the number of contributing crops at each pixel; assert every output pixel has coverage. Then resize that view's logits to original size and softmax. For several scales/flips, undo their geometry, average the resulting **probability maps**, and finally take argmax. This distinguishes within-view crop-logit averaging from across-view probability averaging in C2. Averaging class identifiers or independently taking crop argmax loses information. No gradients are needed at inference, so sums and count maps can be updated incrementally without retaining all views. Averaging is a declared ensemble rule, not proof that the views are equally calibrated.

P1's segmentation recipe uses AdamW at $6\times10^{-5}$, weight decay $0.01$, batch 16, 160,000 iterations, 1,500 warmup iterations and linear decay. Tiny/Small use 512-pixel crops; the larger models use 640. Multiscale testing uses factors $(0.5,0.75,1,1.25,1.5,1.75)$. C2's base test pipeline has that list commented out and flip disabled: using a multiscale wrapper does not itself enable the reported multiscale evaluation. Choose the intended views explicitly. Compute dataset intersection and union counts per class after inverse geometry, exclude ignored labels, and average class IoUs under a stated absent-class convention; do not average image mIoUs and call it the same metric.

```text
classify(features, target=None):
    o = spatial_mean(features.last_normalized_stage) @ Wcls + bcls
    return softmax(o), first_argmax(o), -sum(target*log_softmax(o)) if target supplied

decode(F1,F2,F3,F4, training):
    wrap(x,k,out) = ReLU(sync_batch_norm(convolution(x,k,out),training))
    pools = [F4]
    for n in [1,2,3,6]:
        P = adaptive_average_pool(F4,n,n)
        pools.append(bilinear(wrap(P,1,512),size=grid(F4)))
    maps[4] = wrap(concat_channels(pools),3,512)
    for i from 3 down to 1:
        maps[i] = wrap(F[i],1,512) + bilinear(maps[i+1],size=grid(F[i]))
    for i in [1,2,3]: maps[i] = wrap(maps[i],3,512)
    x = wrap(concat_channels(bilinear(maps[i],size=grid(F1)) for i in [1,2,3,4]),3,512)
    main = affine1x1(channel_dropout(x,0.1,training),K)
    aux = affine1x1(channel_dropout(wrap(F3,3,256),0.1,training),K) if training else None
    return main,aux                          # distinct parameters at every declared layer

segmentation_update(batch):
    count = allreduce_sum(number_of_valid_target_pixels(batch))
    if count == 0: return skipped before any normalization forward
    numerator = 0
    for aligned microbatch in common shape-bucket order across the normalization group:
        X = stack(all real images in this worker's microbatch)  # equal padded spatial extent
        # Empty workers use zero-row tensors; join the same forward/backward collectives.
        # For every synchronized BN channel sum local n, sum(x), sum((x-global_mean)**2)
        # across actual images/spatial slots (two reductions); require global n>1 before update.
        # All workers skip a globally empty bucket together; never pad with duplicate images.
        if global_sum(batch_size(X))==0: continue
        main,aux = decode(BACKBONE(X),training=true)  # one call for the whole microbatch
        m,a = bilinear(main,patch_padded_size),bilinear(aux,patch_padded_size)
        for real image b and pixel i where valid[b,i]:
            y = label[b,i]
            numerator -= log_softmax(m[b,i])[y] + 0.4*log_softmax(a[b,i])[y]
    use sum of numerator gradients across workers divided by count in the §5 update

segment_original(image):
    for each configured transformed view:
        sums = zero_logits(view_size); coverage = zero_counts(view_size)
        for crop in view:
            main,_ = decode(BACKBONE(crop),training=false)
            logits = bilinear(main,patch_padded_size)[:crop.height,:crop.width]
            sums[crop.box] += logits; coverage[crop.box] += 1
        require all(coverage>0)
        probs[view] = undo_flip(softmax(bilinear(sums/coverage,original_size),axis=classes))
    return first_argmax(mean(probs over views),axis=classes)
```

If two workers have one and zero labeled pixels respectively, only one main and one auxiliary term enter the numerator. Both workers participate in the global count and synchronized forward. Each resize uses the half-pixel convention of §6.3. [C2, `UPerHead`, `FCNHead`, and `EncoderDecoder`](https://github.com/SwinTransformer/Swin-Transformer-Semantic-Segmentation/tree/87e6f90577435c94f3e92c7db1d36edc234d91f6/mmseg/models)

### 6.4 Detection handoff and its boundary

To replace an existing detector's backbone, provide normalized pre-merge maps at input strides $(4,8,16,32)$ and widths $(C,2C,4C,8C)$ in the detector's expected axis order. Update its pyramid input-channel configuration and retain its established feature-level order and coordinate convention. Apply paired image/box/mask geometry; after a crop, clip boxes and remove instances with no remaining valid area. Keep real image sizes separate from batch padding. Initialize new lateral projections and task heads, load only compatible backbone parameters, and train the composite loss through the backbone.

The existing detector must supply its complete task algorithm: for a region-based system, proposal objectness and box regression, proposal selection, aligned region sampling, class/box refinement and instance-mask learning. At inference, it must decode boxes, undo image scale/flip, suppress duplicate detections with the configured class-aware rule, and paste each selected instance mask into that box in original coordinates before thresholding. Its outputs are labeled boxes, scores and optional instance masks, not stage features. Head matching, loss normalization, suppression thresholds and multiscale box merging belong to that detector's contract; this report does not invent them or claim a standalone detector reproduction.

P1's four-framework comparisons use 36 epochs, learning-rate drops at epochs 27 and 33, AdamW $10^{-4}$, weight decay $0.05$, batch 16 and resized short sides between 480 and 800 with long side at most 1,333. HTC++ changes this package and adds global attention. Reusing that system's scores requires its full configuration. Missing detector internals do not block implementing Swin, but they block claiming that a new backbone-only implementation reproduces the headline detection system.

## 7. Modify structure, initialization and training together

The following edits cover the important decisions raised by this method: context geometry, lost spatial detail, interaction depth, channel allocation, mixer replacement and added information routes. Detection-head redesign and arbitrary compression of a trained channel basis are excluded from the claim of exact conversion. Each procedure below is implementable; unknown accuracy is a reason to compare alternatives, not to stop at vague directions.

Before any edit, save a baseline checkpoint and configuration. Record retained, replaced and newly created parameters and buffers. For a new fine-tuning run, start fresh optimizer moments and scheduler/scaler state for all groups; loading weights is not resuming the old optimization trajectory. For an exact resume with unchanged structure, restore all saved state instead. Compare three questions separately: immediate evaluation output after conversion, performance under the old recipe, and performance after a bounded retuning budget. A lower retuned score alone does not prove a particular information bottleneck.

### W. Change window size, shape or shift frequency

Choose a window from the required interaction span in input units: stage $s$ has stride $p2^{s-1}$, so its window covers that stride times the token-window side. For anisotropic data choose separate height and width extents and use their product for the number of slots. Rebuild partitioning, shifts, masks, relative-index buffers and cost estimates. For a rectangular window, replace the relative-bias index multiplier with $2M_w-1$ and table shape with $(2M_h-1)(2M_w-1)\times a$.

With fixed head count, reshape each head's old bias table to its two offset axes and bicubically resize it to the new offset-grid dimensions, preserving the query-minus-key orientation. Select half-pixel coordinates as in Section 6.3, replicated boundary samples, separable cubic interpolation with parameter $a=-0.75$, and no antialiasing for this tutorial. Record the convention when loading weights; other interpolation choices need not give identical initial values. Keep query/key/value and output projections. This is a starting weight transfer, not function preservation: the softmax denominator, key participants and context have changed. If the token window is unchanged but the input resolution grows, no bias-table resize is required; there are more windows, while each window's physical coverage may change.

For fewer shifts, change the block schedule explicitly. Preserve a regular/shifted pair when cross-boundary communication is required; removing every shifted block isolates regions within a stage until merging or a downstream global operation connects them. Diagnose failures on objects crossing old window boundaries and on thin structures, not just overall loss. Recheck activation/gradient scales, attention entropy and padding fraction after a larger window. Begin recovery from the old fine-tuning recipe as a comparator; reduce peak rate or lengthen a short recovery warmup if update-to-weight ratios spike. Also test the changed window with adjusted duration under the same total tuning budget. No monotonic learning-rate rule follows from increasing window size.

### P. Change patch size or delay merging

A larger initial patch discards more spatial sampling before any learned interaction. Define the new patch operator, recompute stage grids and output strides, and update the decoder's resize metadata. If the patch shape changes, freshly initialize that projection using its new input width; retain later matrices only when their channels match. A smaller patch increases the number of tokens, so account for every stage's work and reselect effective batch and schedule updates. The new projection starts randomly while much of the backbone is pretrained: use separate parameter groups, compare equal rates with a smaller retained-backbone rate, and inspect early-layer update ratios rather than prescribing an unsupported multiplier.

To delay a particular merge while keeping the next stage width, replace that merge by a per-token affine projection from $C$ to $2C$, keep the next stage at the finer grid, and update all later strides. Initialize the new projection as $[I,0]$ with zero bias as a transparent starting map. This preserves the first $C$ channels at each token but does **not** reproduce the removed neighborhood mixing, its $4C$ normalization or the full network function. Rebuild masks and output geometry, retain compatible next-stage weights, and fine-tune. Compare small-object/boundary metrics against the old model and against a better decoder at the same memory budget. If decoder-only improvements recover the benefit, retaining a high-resolution backbone may not justify its cost.

### D. Add or remove blocks

For a smaller fresh model, choose complete per-stage depths and rebuild the alternating schedule; do not assume every layer performs the same interaction. For checkpoint pruning, retain an explicitly named ordered subset of blocks, their weights and their original regular/shifted roles; inspect whether each stage still connects across required boundaries. Reassigning roles is a second edit even if weight shapes match. Keep stage widths and merge locations fixed for this first comparison. Preserve old stochastic-depth probabilities for retained blocks when isolating deletion; a later retuned schedule is separate.

For insertion without an immediate deterministic output change, retain all old blocks and insert a same-width pre-normalized block whose attention output projection and second MLP projection, including biases, are zero. Initialize their upstream projections normally and norms to one/zero. Both new branches initially output zero, so the identity path reproduces the old result in evaluation mode. Output projections receive gradients first; their upstream parameters receive zero gradient through those zero projections on the first step, then can learn. Once the new outputs change, preservation no longer holds. In training, shared random-number streams may shift old dropout draws; this is not a promise of an identical stochastic trajectory.

Do not use this proof for a block that replaces a merge, changes widths, removes an old route or introduces normalization on the identity path. Recheck residual-branch norms across depth and the complete drop schedule. For deeper training, select peak rate and warmup from stable updates and inspect saturation or large activation growth; copying the shallow recipe is an experimental arm, not a guarantee. Swin V2 explicitly addresses large-model instability with normalization and attention changes; see Section 9 rather than replacing v1's order casually.

### C. Change channels, heads or the MLP expansion

Changing the number of heads at fixed total width changes which coordinates interact within each dot product and changes $1/\sqrt d$. Rebuild the relative-bias head axis; initialize a new table when there is no justified head correspondence. A reshaped query/key/value matrix alone does not preserve the old attention function. Start a fresh model with all stage widths divisible by their head counts, or treat reuse of unchanged-shape projections as approximate initialization and fine-tune.

For a narrower backbone, choose the new stage widths and matching head counts, reconstruct every projection, merge, normalization, bias table and decoder input adapter, and initialize afresh by Section 5.1. This is a complete construction. Exact compression of an arbitrary trained channel basis is not supplied: layer normalization and attention couple channels, and deleting a slice generally changes them. Keeping only some checkpoint channels is not an exact conversion method.

Changing just the token-MLP hidden width avoids changing residual width. To enlarge it, retain existing columns of $W_1$ and entries of $b_1$, append normally initialized columns and zero biases, retain existing rows of $W_2$, and append zero rows. Keep $b_2$. The added hidden units initially contribute zero, so deterministic output is preserved; their output weights can learn first. To shrink it, select named hidden indices and retain corresponding $W_1$ columns, biases and $W_2$ rows; this is approximate and loses their contribution. Compare fewer hidden units with fewer blocks at matched cost. Watch training loss and update ratios, then tune regularization and duration; do not infer capacity loss solely from a failed unchanged-recipe run.

### R. Replace attention or insert a new route

A fresh attention-to-spatial-MLP replacement uses Section 4.6 and keeps the surrounding stage and objective. Attention weights depend on the current image; a fixed spatial matrix cannot generally copy them for all inputs. Preserve old normalization and residual width, initialize the replacement, reset optimization and compare its own stable training regime as well as the original recipe. Do not interpolate the attention bias table into a spatial mixing matrix.

If the application requires a gradual transition, keep both complete branches and use

$$
X'=X+(1-\alpha)F_{\mathrm{old}}(\operatorname{LN}(X))+\alpha F_{\mathrm{new}}(\operatorname{LN}(X)),\qquad 0\le\alpha\le1.
$$

At $\alpha=0$, the old branch remains intact and the output is preserved in deterministic mode. Train the new branch with nonzero $\alpha$; when it is exactly zero its parameters receive no task gradient. Advance $\alpha$ only under a declared validation criterion and roll back if the transition fails. At intermediate values both branches cost computation; removing the old branch is only valid at $\alpha=1$ and is not guaranteed to preserve the original model. Shared normalization, dropout and downstream paths must remain accounted for. Section 9 gives a simpler additive new-context branch with a zero output projection.

### Training decisions shared by these edits

Prioritize correctness of coordinates, participants, normalization and initialization before searching rates. Then inspect per-group gradient norms and relative update magnitudes, attention concentration and train/validation loss. Nonfinite values or rapid scale growth suggest an unstable update or parameterization; stable high training loss with correct geometry motivates examining capacity, reachable context and optimization duration. These are diagnostic hypotheses, not unique causal signatures.

Choose peak rate, warmup updates, total updates, decay endpoint and old/new parameter-group multipliers together. Keep the original effective batch when possible for a clean comparison; if memory forces accumulation, preserve loss weighting and account for decoder batch statistics. A newly trained head can first be trained with a frozen backbone, followed by joint fine-tuning with newly initialized optimizer state for the unfrozen parameters. Freezing is a possible staged comparison, not a required step. Include wall-time and validation cost in the tuning budget. Do not convert the paper's best settings into rules for every domain.

## 8. Map the method across scenarios

| Scenario | Objects, targets and outputs | What carries over; what must change |
|---|---|---|
| Image classification with limited data | Image patches; one class label; one class probability vector. | Reuse the image checkpoint only with compatible preprocessing and label-independent backbone tensors. New labels require a new head. Stronger augmentation and larger models need task-specific evidence. |
| High-resolution segmentation | Spatial patches; registered pixel labels; original-coordinate class map. | Keep multiscale outputs and paired geometry. Choose crop size from needed context; use the complete loss and inference aggregation in Section 6. Extra tiles change cost and may remove context. |
| Video recognition | Spatiotemporal patches; a clip/video label; one video class distribution. | Extend coordinates and masks to time, choose sampling interval and temporal windows, and distinguish image-weight transfer from learning motion. |
| Anisotropic scientific volumes | Voxels with known physical spacing; aligned voxel or volume labels. | Use physical support to choose axis-specific patches/windows. Do not assume equal voxel counts mean equal distances, or that natural-image channels have scientific semantics. |
| Unordered tabular columns | Features have no guaranteed spatial adjacency. | An arbitrary column order does not provide the locality assumed by windows or merging. This mapping is invalid unless a defensible neighborhood structure is established. |

Video Swin supplies a concrete published transfer: patches span two frames and $4\times4$ pixels; merges reduce only spatial axes. It copies each image patch-projection weight to two temporal slices with half amplitude, and duplicates the spatial bias across temporal offsets. Temporal windows and shifted masks extend the same construction to three axes. Its Kinetics recipe uses 30 epochs, 2.5 warmup epochs, batch 64 and a backbone rate one tenth of the new head's; Table 7 compares that ratio, so it is evidence under that setup rather than a universal multiplier. [Video Swin, Sections 3–4, Table 7](https://arxiv.org/pdf/2106.13230v1)

For an explicit tutorial video variant, flatten temporal, row and column offsets in that order. The relative index is obtained by adding the nonnegative offset in each axis and using row-major strides over the three offset-table dimensions. Carry unrolled coordinates and valid-slot bits through the same three-axis partition/inverse operations. Pool final normalized tokens across time and space, use a new class head, and train clip cross entropy. For full-video inference, use a declared finite list of time intervals and spatial crops, average their softmax class distributions with equal weights and choose the largest score. This explicit probability-average choice is not a claim about an unspecified published “score” implementation.

The half-amplitude patch inflation preserves the patch response for two identical frames when the bias is copied once. It does not preserve output variance for arbitrary independent frames: averaging two independent equal-variance responses halves their variance. Full-model equivalence also requires matching temporal copies, masks, biases, pooling and disabled stochastic operations; it is not promised for real motion. This deduction limits the interpretation of the source's initialization explanation. Train with clip-consistent spatial transforms so artificial crop motion does not become a target cue. A causal forecasting task additionally needs causal masks and input sampling throughout the pipeline; an unchanged bidirectional video encoder would leak future information.

For a **fresh volume variant**, the following construction covers both volume classification and voxel segmentation. It is a proposed adaptation, not a published benchmark recipe or evidence of clinical effectiveness.

1. Represent each sample as a channel-last grid with depth, height and width axes, known voxel spacing, original-grid metadata and either a volume label or a registered voxel-class map. Select axis-specific patch/window extents from the physical support needed by the task. If resampling is needed, declare the target spacing and source-to-target coordinate transform; interpolate intensity channels trilinearly and labels/validity by nearest neighbor. Fit intensity normalization on training data. Apply the same spatial crop/flip to image, voxel labels and validity. Pad normalized intensities with zero on the high side of each axis to patch multiples, ignore padded labels and retain partially real patches.
2. Flatten each patch in depth/row/column/channel order and project to $C_1$, followed by channel layer normalization. Extend the logical-window identifiers, cyclic packing, masks and inverse maps to all three axes. At each stage boundary select an axis-stride tuple $\mathbf d_s=(d_z,d_y,d_x)$ with each entry 1 or 2. For every output location, gather the $m_s=d_zd_yd_x$ neighbors in depth/row/column order, concatenate to $m_sC_s$, normalize those channels and project without bias to $C_{s+1}=2C_s$. Pad odd high edges only on axes with stride 2. Thus a spatial-only merge gathers four neighbors, and a three-axis merge gathers eight. New grid axes are their previous sizes divided by the selected strides and rounded up. Export separately normalized pre-merge maps as in Section 4.5.
3. For volume classification, mark a final token valid if its patch/merge support contains any original voxel, average the final normalized **valid** tokens with equal token weights, and apply a fresh class head. Train the per-volume cross entropy from Section 5.2. This is token-weighted pooling, not equal weighting of all original voxels at partially padded edges. Return the largest class probability; an all-empty volume is rejected before forwarding. A volume label must describe a sampled training crop if crop-level training is used; otherwise train on complete volumes rather than assigning an unsupported crop label.
4. For voxel segmentation, use a simple three-dimensional feature-pyramid decoder. Project each exported map to a chosen common width $F\ge2$ with a $1\times1\times1$ convolution, group normalization defined above and a rectified linear unit. Traverse coarse to fine, trilinearly resize the coarser current map to the finer map's exact shape and add. Apply separate $3\times3\times3$ convolutions with one-voxel padding, group normalization and activation to each result. Resize all four to the finest map, concatenate, apply another wrapped $3\times3\times3$ convolution to width $F$, and a $1\times1\times1$ affine classifier to $K$ classes. Resize logits to the transformed input grid using the half-pixel rule independently on all three axes. Train the main valid-voxel cross entropy in Section 6.3 with no auxiliary term in this selected variant. Accumulate valid counts globally; reject all-ignored updates before forwards.
5. For voxel inference, process the whole transformed volume if it fits. If using overlapping tiles, choose explicit three-axis crop sizes and strides, anchor final tiles at each high edge, and verify complete coverage. Resize each tile's logits first to its patch-padded input-voxel extent, crop to its real input grid, place them at their recorded volume offsets, and average overlapping logits by contribution counts. Use the same padded extent for training logits and ignored target padding as in Section 6.3. Invert flips and resampling by interpolating logits back into the original voxel grid, then softmax and take the class argmax. For multiple complete transformed views, average their original-grid probability maps before argmax. Store per-class score sums and voxel counts incrementally without graphs. Tiling changes context and group-normalization participants, so tiled and whole-volume predictions are different procedures to compare, not an asserted identity.

Initialize fresh patch/merge/attention parameters using their actual input widths and Section 5.1's distributions; initialize this new decoder by Section 6.2 with three-dimensional kernel input counts. Start new optimizer/schedule state. This construction promises architecture reuse, not image-checkpoint function preservation. Compare candidate physical patch/window sizes and selective-axis merge schedules at matched memory and training budgets; prioritize coordinate/label alignment first, then choose peak rate, warmup and duration from stable updates. Larger voxel grids may require smaller crops or accumulation; include all stage, decoder, gradient, optimizer and tiled-inference storage. Do not assume the image learning rate or an isotropic downsampling schedule remains appropriate.

## 9. Specific limits and candidate improvements

**Finite routes and early information loss.** A local block cannot directly compare distant details; repeated shifts and merges widen reach while compressing information. Small objects may vanish before enough context arrives. UperNet already preserves shallow features for a decoder and pools global context at its coarsest level, so merely adding a feature pyramid is not a new solution. PVT provides an existing alternative global route through reduced keys and values. An improvement must explain why those existing routes do not address the target failure.

A concrete proposal is to add a coarse-context branch **before a selected destructive merge**, retaining every old path. Here validity means input support or availability known at inference, not the presence of a training label. Divide that stage grid into $k_h\times k_w$ spatial bins, assigning row $u$ to $\lfloor uk_h/H\rfloor$ and column $v$ to $\lfloor vk_w/W\rfloor$. Compute valid-token sums and counts, select positive-count bins, and only then divide their sums by their counts. Normalize those summaries and each valid query token, project them to keys/values and queries, and compute global query-to-summary attention with a per-row softmax over nonempty bins. Project the resulting context back to stage width and add it to the original stage state before merging. Initialize only this final output projection and bias to zero, leaving upstream projections random and the original path untouched.

```text
ADD_COARSE_CONTEXT(X, valid, bin_geometry):
    sums, counts = sum_and_count_valid_tokens_in_each_bin(X, valid)
    keep = indices_where(counts > 0)
    if keep is empty: return X
    summaries = sums[keep] / counts[keep]
    Q = affine(layer_norm(X[valid]))
    K, V = separate_affines(layer_norm(summaries))
    context = stable_softmax(Q @ transpose(K) / sqrt(head_width)) @ V
    delta = zeros_with_same_shape_as(X)
    delta[valid] = output_affine(concatenate_heads(context))
    return X + delta
```

For counts $(1,0)$, only the first sum is divided; no zero-denominator operation enters the graph. If every count is zero, return the original state without attention or division. Invalid query positions receive zero added context, including after the output bias; they are not passed through the query projection. An all-empty example still cannot supply a supervised update and is rejected by the task-level data rule.

The new normalization acts only inside the branch; all old normalizations and subsequent paths remain unchanged. At conversion the zero output projection makes the addition zero. Its parameters receive gradients first, followed by upstream branch weights; afterward the output is intentionally allowed to change. Summaries remain differentiable: each valid input receives its share of gradients through the bin average. Do not detach or cache summaries across optimizer steps. Reuse geometry indices, not data-dependent values. Complexity adds query projections and approximately $2NKC$ interaction work for $K=k_hk_w$ summaries, with summary/attention activation storage; it is not free global attention.

This proposal resembles reduced-key/value attention and global-context modules; no novelty is claimed. Compare the original backbone, decoder-only global context, a larger local window, and the added branch under matched total training/tuning cost. Reject it if coarse averaging destroys the task's necessary distinctions, if distant relationships still require individual details, or if latency and boundary metrics do not justify it. The branch cannot recover information already lost in the initial patch projection.

**Window transfer and scale stability.** V1's discrete bias table must be resized when its window changes, and pre-normalized residual amplitudes can grow at large scale. Swin V2 addresses these limits with normalization on residual-branch outputs, scaled cosine attention and continuous bias from transformed relative coordinates. Its resolution comparison separates direct transfer from fine-tuning; those outcomes differ substantially. Its large-model training and initialization are a package, not justification for moving v1's norms while retaining every other setting. [Swin V2, Sections 3.2–3.3, Figures 1–3 and Table 1](https://arxiv.org/pdf/2111.09883v2)

If window changes are the only need, begin with modification W and compare fixed-window processing at the new image resolution before adopting another parameterization. If large-model instability is the need, inspect the complete V2 recipe or develop a separately declared branch-scaling experiment with stable initialization. Exact v1-to-v2 function preservation is not claimed. The source already addresses these restrictions; renaming a continuous bias or post-normalized branch is not further innovation.

**Boundary policy and translation sensitivity.** Relative offsets share positional preferences, but patch sampling, fixed windows, merging and image borders still distinguish translations. Strict padding-key masking can remove artificial keys, but changes learned boundary behavior. Implement it by carrying a valid-key bit through packing, intersecting it with the logical-window mask, and zeroing invalid query outputs before inverse packing. Keep partially real edge patches as valid tokens, with a declared input-padding value. An image-mask bit alone does not undo values already mixed by patch projection or merging. Compare predictions for the same object near edges, across window seams and under small translations; also compare crop/overlap inference, which may solve the operational problem at additional inference cost. There is no claim of exact translation equivariance.

## 10. Remaining gaps and source map

The original benchmark runs were not reconstructed or executed. Their full dependency versions, private checkpoint history and exact final evaluator state are not established here. The supplied manuscript's 83.3/83.5 discrepancy remains. Public release defaults disagree with some stated training settings, and a default single-scale segmentation config does not reproduce a multiscale number. The report explicitly selects tutorial behavior where source behavior is ambiguous or framework-dependent. Unknown benefit is kept separate from missing implementation prerequisites.

The current guide can be used to implement the backbone and its taught classification, MLP and segmentation procedures, or the specified adaptations. Exact detector reproduction requires the chosen inherited detector's complete configuration and implementation. Arbitrary narrower-checkpoint function preservation and exact v1-to-v2 conversion are not promised. Those boundaries do not authorize describing untested methods as successful.

| ID | Source and inspected scope |
|---|---|
| P1 | User-supplied [Swin Transformer manuscript](https://arxiv.org/abs/2103.14030v2), Sections 2–4, Figures 1–4, Tables 1–10 and Appendix A1–A3. The local file's identity above is authoritative for page references. |
| C1 | [Official classification repository at `f82860b`](https://github.com/microsoft/Swin-Transformer/tree/f82860bfb5225915aca09c3227159ee9e1df874d): `models/swin_transformer.py`, `models/swin_mlp.py`, `models/swin_transformer_v2.py`, `main.py`, `optimizer.py`, `lr_scheduler.py`, `config.py`, `data/build.py`, `utils.py`, Tiny configuration and README. Core v1 and MLP construction, initialization and training configuration were inspected as text. V2 inspection was limited to the discussed attention and normalization changes. |
| C2 | [Official segmentation repository at `87e6f90`](https://github.com/SwinTransformer/Swin-Transformer-Semantic-Segmentation/tree/87e6f90577435c94f3e92c7db1d36edc234d91f6): backbone, UperNet/pooled/head modules, encoder-decoder inference, loss reducer and Tiny/ADE20K configurations. Inspected padding, output normalization, inherited decoder, loss denominator and inference aggregation. External normalization-library internals were not audited. |
| E1 | [PVT, arXiv revision 2](https://arxiv.org/pdf/2102.12122v2), Section 3, especially Figure 4 and Equations 1–4: reduced-key/value global attention versus local windows. This is the original PVT paper's revision, not the later PVTv2 model. |
| E2 | [LinMapper v2](https://arxiv.org/pdf/2107.02174v2), Section 3, Algorithm 1, Tables 1 and 5–10: macroarchitecture attribution and width/depth confounds. |
| E3 | [Swin V2 v2](https://arxiv.org/pdf/2111.09883v2), Sections 3.1–3.3, Figures 1–3 and Table 1: large-scale stability and window-resolution transfer. |
| E4 | [Video Swin v1](https://arxiv.org/pdf/2106.13230v1), Section 3, Figures 1–3, Section 4.1 and Tables 7–9: spatiotemporal construction, initialization and group learning rates. |

## Review status

Document-level checks, independent acceptance, implementation success and measured performance remain separate evidence layers; a readable derivation does not reproduce a benchmark.
