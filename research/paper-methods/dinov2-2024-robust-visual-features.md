# DINOv2: constructing, training and adapting reusable visual features

## Conclusion and scope

DINOv2 combines curated image retrieval, image-level self-distillation, masked patch prediction, feature spreading and efficient large-model training. Its practical product is a frozen image encoder that returns both image and spatial features. Smaller released encoders are distilled from a large frozen model. The contribution is this coordinated construction; the paper does not introduce every constituent operation. [P1, Sections 3–5](https://arxiv.org/abs/2304.07193v2)

Use it when the target task can benefit from visual representations learned across related images and crops. Frozen features support retrieval directly and classification, segmentation or depth through task-specific heads. Label-free pretraining does not make the latter heads label-free, and these features have no built-in text-to-image alignment. Strong classification performance also does not guarantee faithful spatial correspondence.

The supplied 32-page document is arXiv revision 2, dated 2 February 2024, published in Transactions on Machine Learning Research in January 2024; the original preprint appeared in April 2023. This report separates that paper from a fixed official-code snapshot dated 1 December 2023 and from later register-token evidence. The executable design below is an original, framework-neutral reconstruction, with declared portable choices where the historical run cannot be recovered. No model or paper implementation was executed.

## Method coverage

| Component | Treatment and boundary |
| --- | --- |
| Data selection, deduplication and retrieval | Complete operational construction; existing image encoders are dependencies, not newly trained inside the curation loop. Exact LVD-142M membership is unavailable. |
| Backbone, two projection heads, image and patch targets, KoLeo regularization | Complete shapes, participant sets, normalization, gradients and initialization. The taught objective follows the pinned training implementation. |
| Large-model training, high-resolution phase and smaller-model distillation | Separate state machines and output contracts; phase transitions and changed dimensions are explicit. |
| Packing, efficient stochastic depth, distributed targets and optimizer state | Method-preserving conditions and total costs. Kernel implementation and communication scheduling are outside this report. |
| Frozen classification, retrieval and segmentation | Complete practical output procedures; the simple head recipe is a declared engineering baseline, not a reconstruction of every benchmark configuration. |
| Depth, video, qualitative correspondence, fairness and resource evaluations | Consequential evidence and limits retained. Complete inherited depth decoders, video benchmarks, object-discovery pipelines and fairness classifiers are excluded: these are downstream applications, not additional pretraining innovations. The depth normalization distinction is retained because it changes interpretation. |
| Resolution, reduced batches, crop semantics, prototype count, head separation, model size and registers | Implementable modifications, with weight/state handling, first learning behavior, coupled schedules and rejection comparisons. |

## Construction and development

The retained [DINO study](dino-2021-self-supervised-vision-transformers.md) supplies the predecessor: a student predicts a moving teacher's prototype distribution across views, using class tokens, stopped target gradients and an exponential moving average (EMA) of weights. Its head coordinates are learned comparison coordinates, not labeled object classes. DINOv2 retains this mechanism but uses masked student global views, adds iBOT's same-position patch prediction and changes the target normalization. The earlier report's proposed patch extension is **not** DINOv2: it uses extra unmasked class forwards, a center and a different patch denominator.

iBOT supplies online teacher tokenization and a masked-patch objective coupled to global self-distillation. DINOv2 separates the class and patch heads at its scale, whereas iBOT shared them. Sinkhorn–Knopp assignment balancing comes from the SwAV lineage; LayerScale, stochastic depth, gated feed-forward layers and memory-efficient attention are also inherited tools. This is a recipe and scaling contribution, not evidence that each ingredient has an independent positive effect. [P1, Sections 2, 4–5; I1](https://arxiv.org/abs/2111.07832)

The data pipeline uses two distinct pretrained encoders: a copy-detection encoder for duplicates and a self-supervised Vision Transformer Huge with patch size 16, trained on ImageNet-22k, for semantic retrieval. Thus the statement in Section 2 about using “no pretrained encoders” cannot describe the literal Section 3 pipeline. The defensible distinction is that main pretraining does not consume class labels or captions as targets. Seed datasets, their chosen domains and retrieval features still shape the training distribution. [P1, Sections 2–3; Appendix A]

The register follow-up connects a spatial failure to large-transformer computation: some patch tokens carry unusually large norms and more global than local information. Adding learned nonspatial tokens improves spatial behavior in its studied settings. This changes advice about exporting patch features; it does not explain all DINOv2 gains or prove that all high-norm patches are useless. [R1, Sections 2–3](https://arxiv.org/html/2309.16588v2)

## What the diagrams establish

All ten figures and eighteen tables in the supplied PDF were viewed, alongside the surrounding text. There is no complete student/teacher algorithm diagram in this paper; the training reconstruction requires Section 4, Appendix B and code together.

| Location | Reading and implementation consequence |
| --- | --- |
| Figure 3, p. 4 | Embeddings precede duplicate removal, then curated references retrieve from the remaining pool. The final collection includes selected curated data as well as retrieved images. The picture alone does not distinguish copy and semantic embeddings. |
| Figures 1, 9–10, pp. 2, 18–19 | Principal-component colors and cross-image matches are postprocessing of patch features. They are not training labels, a universal foreground detector or measured correspondence accuracy. |
| Figure 2, p. 3 | Eight task summaries use different metrics; depth has a downward improvement direction. Model compute and evaluation protocols vary, so this is not an isolated loss comparison. |
| Figure 4 and Table 3, p. 9 | Larger data becomes more useful with larger models; KoLeo and masked prediction affect different tasks. Preserve the task-specific decreases as well as increases. |
| Figure 5, p. 10 | Distilled Large beats the scratch Large comparison, sometimes even the giant teacher. The teacher's pretraining cost remains part of constructing the distilled model. |
| Figure 6, p. 10 | A short higher-resolution phase approaches full high-resolution training in a smaller Large/16 ImageNet-1k experiment. This is distinct from the final giant/14 resolution. |
| Figures 7–8, p. 17; Tables 10–11 | Dense predictions use fitted heads. Attractive out-of-domain examples do not establish calibrated depth, segmentation boundaries or arbitrary domain transfer. |
| Tables 1–2, pp. 8–9; Tables 15–18, pp. 30–32 | Sequential recipe changes, dataset composition, schedules and architecture details must be reconciled. Table 17's Base depth disagrees with the released constructor. |
| Tables 12–14, pp. 19–20 | Subgroup gaps and a hypothetical reproduction footprint remain relevant deployment/cost limits. They are not a general fairness certificate or measured whole-project energy. |

## Evidence and possible causes

| Decision | Evidence and limits | Engineering consequence |
| --- | --- | --- |
| Curate instead of taking a random web subset | Table 2 compares 142 million randomly sampled images with LVD-142M using the same giant model and update count, without the final high-resolution phase. ImageNet rises from 83.3 to 85.8, ImageNet-A from 59.4 to 73.9, and Oxford-Medium from 54.3 to 64.6. ADE20k instead falls from 48.5 to 47.7. | Curation is supported for several transfer tasks, not universally. The comparison does not separately identify deduplication, seed choice, retrieval or balancing. Test target-domain coverage and rare cases. |
| Retain both objectives | Table 3's masked-prediction ablation changes ADE20k from 44.2 to 47.1, while Oxford-Medium changes from 64.3 to 63.9. KoLeo changes Oxford-Medium from 55.6 to 63.9, while ADE20k changes from 47.2 to 47.1. | These are percentage-point changes in different metrics. Removing the patch objective saves head work but may damage dense features; removing KoLeo may damage retrieval geometry. |
| Adopt the recipe additions | Table 1 is a sequential Large-model ImageNet-22k path, optimized for nearest-neighbor evaluation. LayerScale plus stochastic depth improves that metric but reduces linear accuracy; untying heads changes 81.7/84.7 to 82.0/84.5. Sinkhorn gives unchanged rounded scores at that step. | Later gains depend on the accumulated recipe. Stability, capacity, regularization and tuning are competing contributors. Do not claim every step improves every metric or that head separation is always required. |
| Distill a smaller model | Figure 5 shows Large distillation outperforming its scratch counterpart across the twelve plotted benchmarks. | Supports this trained teacher/student construction. It is not a comparison at equal total acquisition cost, and copied teacher weights are not the method for mismatched widths. |
| Prefer frozen features | Table 4 gives giant ImageNet linear accuracy 86.5; Table 5 fine-tuning raises 86.5 to 88.5 at resolution 224. Table 6 has gains on ImageNet-A but weaker R/Sketch scores than OpenCLIP. | Freezing is useful, not universally optimal. Preserve the head, resolution, training labels and validation selection when comparing. There is no text zero-shot classifier here. |
| Transfer to video or dense tasks | Eight-frame pooling/concatenation supports Table 7, where iBOT still exceeds DINOv2-giant on Something-Something v2, 38.7 versus 38.3. Depth Table 11 reports trained linear-bin or DPT heads; the best segmentation adapter result is 60.2 versus the cited 62.9 reference. | Frame averaging can lose temporal order. The strongest dense results are not outputs of the bare encoder or of the simple head below. |

Figure 6 uses Large/16 on ImageNet-1k: training at 224 then adding 10,000 updates at 416 is close to full 416 training, which costs approximately three times as much in that experiment. The final recipe instead uses a phase at 518. Its precise reduced phase learning rate is not supplied in Appendix B.2. Select it; do not invent a historical value.

The most useful discriminating comparisons hold the data manifest, backbone, update budget and evaluation selection fixed, then separately change data selection, patch loss, KoLeo or head sharing. Also compare under equal wall-clock and equal tuning budgets. A failed run after retuning does not by itself identify lost capacity: target semantics, numerical instability and optimization can still confound the result.

## Implement the method

### 1. Construct an auditable image manifest

Inputs are an allowed uncurated pool, curated reference sets with declared splits, a copy encoder, a semantic retrieval encoder and a protected evaluation manifest. Keep immutable image identifiers, source and split provenance, duplicate-component IDs, retrieval seeds and sampling decisions. Reject invalid or zero-norm embeddings before cosine search. Freeze both curation encoders throughout this stage.

The paper first applies source filtering, approximate hash deduplication, unsuitable-image filtering and face blurring. Exact filter models and thresholds are not supplied. Treat the provided eligible pool as an explicit dependency; reproducing those filters or LVD membership is outside the recoverable historical specification. The following procedure starts after those eligibility decisions.

~~~~text
Embed eligible pool images with the frozen copy encoder; normalize each vector.
For each image, retrieve up to 64 nonself nearest neighbors.
Join image IDs when cosine similarity exceeds 0.6; take connected components.
Keep one representative per component, preserving the complete member list.
Compare components with protected reference images using the stricter 0.45 threshold.
Remove every pool component connected to a protected image, not just one match.
Embed survivors and curated retrieval seeds with the frozen semantic encoder.
For large seed datasets, retrieve neighbors for every seed:
    four for ImageNet-22k and Google Landmarks v2; 32 for ImageNet-1k train.
For smaller seed datasets:
    fit 100,000 clusters on the survivor embeddings;
    assign seed images to these clusters;
    select clusters with more than three seeds from that dataset;
    sample up to 10,000 pool images per qualifying cluster;
    cap the resulting contribution at one million images per seed dataset.
Combine the retained curated-as-is sets and retrieved contributions.
Write the final sampling manifest and provenance; train without their labels.
~~~~

Appendix A removes near duplicates of evaluation **train and test** images from the uncurated pool; Section 3 emphasizes validation/test. Curated train sets subsequently included as-is are a separate authorized source, not an exception allowing held-out examples. For a portable construction, protect all named evaluation splits in the pool stage and also prevent held-out components from entering through the curated merge. Use stable lowest-ID representatives, seeded without-replacement sampling and a unique-ID union with no quota refill after collisions; these final tie/merge rules are declared choices because the paper does not specify them. Log actual contributions rather than asserting they sum to the published count.

The main text starts from 1.2 billion images, while Appendix A gives 1.3 billion before self-deduplication, 1.1 billion after it and 744 million after relative deduplication. Table 15 totals 142,109,386 selected entries. These are reported stage counts, not a fully reconciled inventory. Table 18 marks CIFAR retrieval although Table 15 does not list its contribution. Do not reverse-engineer exact membership from these totals. A small pool also cannot sustain the historical cluster count: reduce it only as a separately tuned curation variant, with cluster occupancy and task coverage checks.

For an implementable clustering reference, use the following **declared spherical k-means variant**; P1 specifies distributed k-means without enough settings to identify this exact variant. Check each semantic vector and its norm before dividing; reject nonfinite or zero vectors, then L2-normalize. Initialize the requested number of unit centers from a seeded permutation of distinct embedding vectors; fail if too few exist. Assign every pool vector to the center with greatest cosine similarity, breaking ties by center index. For each cluster, first count its members across all partitions. Mark an empty cluster for replacement without dividing. Otherwise sum its vectors in float64, divide by that cluster's global member count, check the mean and its norm for finiteness, and only normalize if the norm is at least $10^{-8}$. A smaller norm also requires replacement; a nonfinite sum/mean aborts the candidate iteration.

Process replacement centers in index order. Eligible candidates are distinct pool vectors not identical to any valid updated center or a replacement already selected in this iteration; do not exclude vectors merely because they were used in past iterations. Choose the eligible vector with lowest similarity to its closest valid/currently replaced center, breaking ties by image ID. If there is no valid center yet, use the lowest-ID eligible vector. If no candidate exists, abort and return no completed clustering/manifest. Commit the full finite center set together. Stop when assignments are unchanged and no replacement occurred, or after 50 iterations; then recompute final assignments from the final centers. Assign retrieval seeds by the identical cosine rule. Record iterations, occupancy and centers. This defines the sampling algorithm without guaranteeing optimal clusters or historical membership.

Use cosine ranking and stable image-ID ties for sample retrieval as well. Relative protection compares reference embeddings against original component members, not only a potentially dissimilar representative; any discovered match removes the component's representative. A full comparison is a slow reference, while an approximate index needs recorded search settings and can miss matches. Neither the original 64-neighbor graph nor a finite search establishes complete semantic duplicate removal. Before training, shuffle the unique-ID manifest with a saved random generator, take full global batches without replacement within a pass, discard a short tail and reshuffle for the next pass. Require at least one full batch and save the permutation/cursor; repeated passes do not create new independent images.

### 2. Build views, tokens and the two heads

The concrete large-model reference uses a Vision Transformer giant with patch size 14: hidden width $D=1536$, 40 blocks and 24 attention heads, so each head has width 64. The default tutorial uses no register tokens. For a crop of height $H$ and width $W$, require both divisible by $p=14$ and use $N=(H/p)(W/p)$ patch tokens. The supplied Table 17 lists 18 Base blocks; the pinned constructor uses 12. A released Base checkpoint requires its 12-block constructor, not the table's 18-block entry. [C1, model and configuration files](https://github.com/facebookresearch/dinov2/tree/2302b6bf46953431b969155307b9bed152754069)

For each input image, create two global crops of $224\times224$ and eight local crops of $98\times98$. Preserve image order separately for every crop slot. Sample crop areas in $[0.32,1]$ for globals and $[0.05,0.32]$ for locals, with log-uniform aspect ratio in $[3/4,4/3]$. Sample a fitting rectangle and uniformly chosen origin; after ten failed attempts use a centered rectangle clipped to the aspect interval. Resize bicubically and flip horizontally with probability 0.5. Apply color jitter with probability 0.8, with brightness/contrast ranges $[0.6,1.4]$, saturation $[0.8,1.2]$, hue shift $[-0.1,0.1]$ in random order; grayscale probability is 0.2. The second global also solarizes 8-bit channel values at least 128 with probability 0.2.

**Blur version distinction:** the pinned helper passes the complement of its named probability to `RandomApply`. Under that API's apply-probability semantics, its effective blur probabilities are 0, 0.9 and 0.5 for first global, second global and locals. Use those effective probabilities for this code-oriented reconstruction; the familiar DINO recipe's 1, 0.1 and 0.5 is a different choice. Blur uses a nine-pixel kernel and uniformly sampled standard deviation in $[0.1,2]$. Record the chosen convention explicitly. Convert to floating red-green-blue (RGB) channels in $[0,1]$, then normalize by means $(0.485,0.456,0.406)$ and standard deviations $(0.229,0.224,0.225)$. The teacher receives exactly the same two augmented global images as the student, before student masking. [C1, data/augmentations.py and data/transforms.py; A1](https://docs.pytorch.org/vision/main/generated/torchvision.transforms.RandomApply.html)

Select half of the $2b$ global crops on each worker for masking, where $b$ is its image batch. Stratify the requested fractions across $[0.1,0.5]$, draw uniformly within each stratum, take the floor of fraction times patch count and randomly permute masks across crop slots. Construct rectangle masks by drawing area uniformly from four patches to the remaining budget and aspect ratio log-uniformly in $[0.3,1/0.3]$. Round the resulting height/width and reject shapes that do not fit the grid. Then sample a fitting origin, count newly covered cells and accept only if that count is positive and no greater than the remaining budget. Try ten proposals for each added rectangle; stop if none fits. As an explicit portable boundary rule, stop when fewer than four cells remain in the requested budget. Record actual coverage, which can undershoot the request; the pin can attempt smaller remainders. Unselected crops have empty masks. Keep at least one visible patch. No local crops are masked.

~~~~text
Project each nonoverlapping RGB patch to width D with a biased linear map.
Replace selected student-global patch embeddings with one shared learned mask token.
Prepend the learned class token.
Keep the class position unchanged.
Interpolate spatial positions bicubically to the actual crop grid.
Concatenate class and resized spatial positions; add them to the matching token sequence.
For each block:
    apply layer normalization, full per-image self-attention and output projection;
    scale the attention residual channelwise by learned LayerScale, then add it;
    normalize again, apply the gated feed-forward map, scale its residual, add it.
Apply the final layer normalization to every token.
Return the class feature and the ordered patch feature grid separately.
~~~~

Attention uses $\operatorname{softmax}(QK^\top/\sqrt{d_h})V$ within each head and crop, where $d_h$ is the head width; concatenate head outputs before the biased output projection. The feed-forward map is $W_3[\operatorname{SiLU}(W_1x+b_1)\odot(W_2x+b_2)]+b_3$, with inner width $8\lceil\lfloor 8D/3\rfloor/8\rceil$ in the pin's rounding convention. This approximates the parameter count of the ordinary width-$4D$ perceptron; it is not a width-$4D$ gated map. The ordinary distilled-student map is $W_2\operatorname{GELU}(W_1x+b_1)+b_2$ with inner width $4D$. Layer normalization uses denominator constant $10^{-6}$. For spatial interpolation, retain the class position unchanged and reshape the patch positions into their original square grid. The pin uses an interpolation offset of 0.1 and no antialiasing; record this when loading its checkpoints. An explicit-size interpolation is a portable alternative, not bit-equivalent historical preprocessing.

Initialize ordinary linear weights with truncated normal standard deviation 0.02 and zero biases; positions likewise use standard deviation 0.02, class tokens normal standard deviation $10^{-6}$, mask token zero, LayerScale $10^{-5}$, and normalization scale/bias one/zero. For the patch map, a portable explicit choice is fan-in uniform weights and biases on $[-1/\sqrt{3p^2},1/\sqrt{3p^2}]$; the pin delegates this convolution initialization to its library. These choices make nonzero paths available without asserting that every gradient is initially nonzero.

Use **separate** class and patch heads. Each has three linear perceptron layers with two GELU activations, hidden width 2048, an L2-normalized bottleneck, then a weight-normalized prototype projection with $K=131{,}072$ outputs. The giant configuration's class bottleneck is 384; its patch bottleneck inherits 256. Initialize perceptron weights as above, prototype directions as independent nonzero random vectors normalized rowwise, and prototype magnitudes to one. Magnitudes are trainable after the initial prototype-layer freeze; do not import DINO's fixed-magnitude choice silently. Copy the entire initialized student, including both heads, into the teacher; disable teacher gradients and stochastic depth.

For explicit numerical conventions, draw prototype directions from an independent normal distribution of standard deviation 0.02, redraw a zero row, and evaluate normalization in float32 with a norm floor of $10^{-12}$. Evaluate student log probabilities directly by stable log-softmax rather than taking the logarithm of a rounded softmax. Check input pixels, target logits, normalized features and target distributions for finiteness before their dependent calculations. KoLeo uses float32 features with $\epsilon=10^{-8}$. These numerical conventions are tutorial choices where they differ from the pin's precision-dependent head normalization.

### 3. Define participants and targets before reducing losses

Let $B$ be the global number of distinct images in an update, $L=8$ the local-crop count, $g\in\{0,1\}$ a global slot and $v\in\{0,\ldots,L+1\}$ a student slot. A class head returns logits in $\mathbb{R}^{K}$; the patch head returns one such vector per selected patch. A distribution coordinate is a prototype, not a semantic label. Student probabilities use temperature $\tau_s=0.1$.

Teacher targets use three Sinkhorn–Knopp iterations, separately for class logits and masked patch logits. The class population is all $2B$ global views. The patch population is **only the actual selected patches across workers**. There is no EMA center in this branch. For $M$ participating vectors, initialize log assignments $R_{kj}=z_{jk}/\tau_t$ and subtract the log of the global sum of their exponentials. Then repeat three times:

$$
R_{kj}\leftarrow R_{kj}-\operatorname{LSE}_{j,\mathrm{global}}R_{kj}-\log K,
\qquad
R_{kj}\leftarrow R_{kj}-\operatorname{LSE}_{k}R_{kj}-\log M.
$$

Here $\operatorname{LSE}$ is log-sum-exp, computed stably using a maximum and shifted exponentials. The first reduction includes all workers; the second is local to each vector. Return $q_{jk}=M\exp R_{kj}$, detached. Columns sum to one after the final normalization; prototype masses are only approximately balanced after three iterations. A worker with no selected patches still participates with zero count and empty contributions. If the global patch count is zero, skip the patch target/loss on every worker. This log-domain construction preserves the intended iterations without the pin's direct-exponential overflow risk.

With cross-entropy $\operatorname{CE}(q,p)=-\sum_k q_k\log p_k$, the class loss is

$$
\mathcal L_{\mathrm{image}}=
\frac{1}{2B(L+1)}\sum_{i=1}^{B}\sum_{g=0}^{1}
\sum_{v\ne g}\operatorname{CE}(q^c_{ig},p^c_{iv}).
$$

The teacher global predicts the **other** student global plus every student local; it never predicts its matching global class token. Both student globals remain masked for this class path. The patch loss instead pairs the same crop and patch index:

$$
\mathcal L_{\mathrm{patch}}=
\frac{1}{2B}\sum_{i=1}^{B}\sum_{g=0}^{1}
\frac{\sum_{j\in\mathcal M_{ig}}\operatorname{CE}(q^p_{igj},p^p_{igj})}
{\max(1,|\mathcal M_{ig}|)}.
$$

An empty mask contributes zero but its crop remains in the denominator. This weights crops equally, not all selected patches equally. For example, masks with 10 and 100 selected patches each receive one crop's weight; concatenating their losses and taking one token mean would change the objective. Teacher class-slot reversal in the code must **not** be applied to the teacher patch grid.

The Kozachenko–Leonenko (KoLeo) regularizer spreads normalized class features. On each worker and separately for each global crop, normalize student features $u_i=h_i/\max(\|h_i\|_2,\epsilon)$, select $n(i)=\arg\min_{j\ne i}\|u_i-u_j\|_2$, and compute

$$
\mathcal K_g=-\frac{1}{b}\sum_{i=1}^{b}
\log\bigl(\|u_i-u_{n(i)}\|_2+\epsilon\bigr).
$$

Exclude self explicitly, resolve exact ties by image ID and require $b\ge2$. The chosen neighbor index is discrete, but gradients flow through both selected feature vectors. A positive numerical floor avoids a logarithm of zero; it does not repair coincident-feature collapse.

The distance stabilization is a declared portable variant: take the norm of the actual difference, add $\epsilon$ outside it and use the zero subgradient when that difference is exactly zero. The pin's `PairwiseDistance` also adds an epsilon vector *inside* the norm before the final scalar epsilon. Thus these formulas need not agree near coincident features; the portable convention supplies no repulsive gradient at exact coincidence. Monitor collapse rather than treating either epsilon placement as a cure. [C1, koleo_loss.py; A2](https://docs.pytorch.org/docs/2.15/generated/torch.nn.PairwiseDistance.html)

The total uses the pin's loss coefficients and participant sets:

$$
\mathcal L=\mathcal L_{\mathrm{image}}+\mathcal L_{\mathrm{patch}}
+0.1\,\operatorname{mean}_{\mathrm{workers}}(\mathcal K_0+\mathcal K_1).
$$

Appendix B.1 instead specifies only the first global crop. Keep these variants separate. The pin logs half the accumulated KoLeo and patch terms, so plotting its log values is not a reliable way to infer backward coefficients. Use equal worker image batches for the formula above; with unequal batches, explicitly choose an image-weighted objective and scale local sums by global counts rather than averaging worker means. [C1, ssl_meta_arch.py, collate.py and loss files]

Balanced prototype marginals are partly imposed by Sinkhorn, so their apparent diversity is not evidence of useful image dependence. On a fixed held-out image/view set, inspect conditional target entropy, entropy of the average target, their difference, feature variance and the covariance spectrum. Uniform constant outputs can have high entropy but no image information. Compare these diagnostics only with the same head size, target temperature and population, alongside the actual downstream metric.

### 4. Update the complete state once

The paper's scratch Large/giant recipe uses AdamW, 625,000 updates, global batch 3072, peak learning rate about $3.5\times10^{-4}$, 100,000 warm-up updates, cosine weight decay from 0.04 to 0.2 and teacher retention from 0.994 toward one. In the giant config, the peak is $0.0002\sqrt{B/1024}$, or about $0.0003464$ for that batch. Treat this scaling as a recipe, not a law of batch transfer. The code's “epoch” is a fixed 1250 updates, not a pass through LVD-142M.

Choose schedule arrays before training. A portable endpoint convention for $T$ committed updates uses $a=t/(T-1)$, $t=0,\ldots,T-1$, cosine interpolation for weight decay and teacher retention, linear learning-rate warm-up from zero to the peak over $T_w=100{,}000$ entries, then cosine decay to $10^{-6}$. The pin warms teacher temperature from 0.04 to 0.07 over 37,500 entries, then holds it; use the same declared endpoints. Freeze both prototype projection layers for the first 1250 updates by setting their learning rates to zero. Other head/backbone paths can receive gradients during this freeze. At the first zero-learning-rate update, parameters do not move although Adam moments can accumulate.

Use Adam coefficients $(0.9,0.999)$ and denominator constant $10^{-8}$ as explicit tutorial choices. For gradient $d_t$, first/second moments $m_t=\beta_1m_{t-1}+(1-\beta_1)d_t$ and $v_t=\beta_2v_{t-1}+(1-\beta_2)d_t^2$ start at zero, with bias correction by the update count. Apply decoupled weight decay to the current parameter and subtract the bias-corrected Adam update. Biases, normalization parameters and LayerScale have zero decay in the pin; patch-embedding learning rate is multiplied by 0.2, while giant's layerwise decay factor is one. Preserve actual parameter-group membership in the checkpoint.

~~~~text
Initialize student, matching teacher, optimizer moments/counts and schedule index.
Save the manifest, sampler cursor, random generators and chosen recipe.
For each planned update:
    sample image IDs; construct all views, masks and crop/patch alignment metadata;
    under stopped gradients, run the unmasked teacher in evaluation mode;
    targets(local_logits):                        # empty local columns still take part
        M=allreduce_sum(number_of_rows(local_logits)); if M==0: return EMPTY
        R=transpose(local_logits)/teacher_temperature; R-=global_logsumexp(all entries of R)
        repeat 3 times:
            R -= global_logsumexp(R,axis=examples,keepdims=true) + log(num_prototypes)
            R -= logsumexp(R,axis=prototypes,keepdims=true) + log(M)
        return stop_gradient(M*exp(transpose(R)))
    keys=[(i,g,j) for each local source i, global slot g, and selected patch j in saved raster order]
    row_of={key:row for row,key in enumerate(keys)}
    J=targets([teacher_patch_logits[key] for key in keys])  # retains local packed order
    T=reshape_local_classes(targets(flatten_image_slot(teacher_global_class_logits)))
    student_class,student_patch=student(masked_globals,unmasked_locals)
    CE_logits(logits,target)=-dot(target,logsoftmax(logits,axis=prototype))
    image=sum_(i,g,v!=g) CE_logits(student_class[i,v]/student_temp,T[i,g])/(2*B*(locals+1))
    patch=0
    for source image i and global slot g:
        ids=mask_positions[i,g]
        for j in ids: patch+=CE_logits(student_patch[i,g,j]/student_temp,J[row_of[i,g,j]])/(2*B*len(ids))
    for worker r and global slot g separately:
        u=unit_with_floor(student_global_class_features[r,g]); require len(u)>=2
        for i in local images:
            j=first_argmin_(j!=i; tie by image ID)(squared_norm(u[i]-u[j]))
            terms[i]=-log(norm(u[i]-u[stop_gradient(j)])+epsilon) # both feature endpoints attached
        K[r,g]=mean(terms)
    loss=image+patch+.1*mean_r(K[r,0]+K[r,1])     # image and patch sums over all ranks
    backpropagate only through the student and both of its heads;
    aggregate gradients consistently across workers, without another batch division;
    unscale mixed-precision gradients before clipping;
    clip each student submodel's total gradient norm to 3, as in the pin;
    form candidate AdamW parameters and moments;
    form candidate teacher weights: retention * old teacher
                                   + (1 - retention) * updated student;
    check loss, gradients, candidate parameters, moments and teacher for finiteness;
    commit all states together, then advance schedules and the successful-step count.
Export the final teacher backbone, with normalization and positional parameters.
Discard projection heads for feature inference; never return their prototype logits
    as annotated class predictions.
~~~~

Keep float32 master parameters, moments and target balancing; use lower precision for supported forward operations and preserve the pin's float32 student-head gradient reductions. Store any dynamic loss-scaler state. For a nonfinite update, do not commit the student, teacher, moments or schedule; retain the last valid checkpoint and stop with an explicit failure. A deliberate retry restores the same data/random state first. This transactional policy is a portable safeguard: the pinned loop can update the teacher even after a scaler skips the student step. Exact resumption also needs the sampler and random state; loading only the pin's iteration number does not recreate its data stream.

The core output is the final valid teacher at the planned termination. There is no automatic selection by low self-supervised loss. If a project uses a validation task to select checkpoints, declare that task and select the highest validation score, keeping the earlier checkpoint on ties; save its exact backbone and head. On failure before any validated checkpoint, return no trained model, not the random initialization as a successful result.

### 5. Preserve the method while saving computation

Pack variable-size crop sequences only with a block-diagonal attention mask, one block per crop, then unpack into the original image/crop ordering. Reset each crop's spatial positions before packing. A concatenation without this mask leaks other images into the representation. Efficient exact attention changes memory traffic; it does not remove the quadratic number of within-crop attention interactions.

For stochastic depth, the pin's two input groups on each worker are the combined $2b$ global crops and the combined $Lb$ local crops, not a separate batch per crop slot. Independently select a uniform subset of $s=\max(1,\lfloor(1-d)b_c\rfloor)$ examples from each such group of size $b_c$ for each residual branch. Compute that branch only for selected examples, multiply its output by $b_c/s$, then scatter-add; others retain their incoming value. The scratch drop rate is 0.4. Attention and feed-forward branches receive separate selections. Without the multiplier the expected residual shrinks; masking after computing all branches saves no branch work. Disable these selections in teacher and feature inference.

For $P$ parameters, float32 student weights, teacher weights and two Adam moments already require $16P$ bytes before gradients, activations, heads, communication buffers and temporary states. Fully sharded training divides parameter/optimizer storage but incurs communication. With $n$ tokens, backbone attention work per layer includes $O(n^2D)$ and projections/feed-forward work $O(nD^2)$; prototype projection costs scale with $K$ times the number of class and selected patch features. Teacher computation, two heads, Sinkhorn reductions, mask generation, curation embeddings/search and downstream evaluation are additional costs. The paper's approximate twofold speed/threefold memory improvements are relative to its compared setup, not a universal hardware guarantee.

### 6. Distill and export a smaller encoder

For distillation, a pretrained giant teacher, including its compatible class and patch projection heads, is an input dependency. A public backbone-only checkpoint is insufficient to recreate its exact prototype targets. Recover the teacher heads from a full checkpoint or explicitly choose a different feature-regression method; randomly attaching heads is not the published distillation. This dependency does not block using released small backbones.

~~~~text
Load the full giant teacher; freeze all parameters and keep evaluation mode.
Construct the smaller student and its own width-compatible class/patch heads.
Keep each prototype output dimension and coordinate order identical to the teacher.
Initialize student parameters as above; initialize a separate averaged-student copy.
For each update, use the same global/local views but no masking or stochastic depth.
Compute teacher class distributions and patch distributions on ALL global patches.
Use cross-view class prediction; pair student and teacher patches at identical indices.
Average patch cross-entropies over each crop, then over all global crops.
Train student with image, patch and KoLeo objectives, using the declared coefficients.
After a valid optimizer step, update only the separate averaged-student copy.
Never average the giant teacher toward the smaller student.
At termination export the averaged STUDENT backbone; discard both student's heads.
~~~~

Student width/depth need not equal the teacher's because the heads map into the same prototype coordinates. The smaller student's head outputs cannot be arbitrarily permuted relative to teacher targets. Copying a teacher tensor merely because its shape happens to match does not establish a compatible parameter conversion.

Table 16 gives distilled Small/Base/Large batch 2048, peak rate $10^{-3}$, zero drop, 625,000 updates and the same 100,000-update warm-up. Table 17 uses ordinary feed-forward perceptrons for these students, not giant's gated map. Use the same optimizer, temperature and phase conventions above as a declared completion of the paper's distillation description; a complete released distillation script was not found in the inspected training path. Gradients initially reach the student's random head and backbone through matching prototype outputs, even though its initial features need not resemble the teacher. The separate student average starts as an exact student copy and changes only after committed steps.

### 7. Turn features into final outputs

For deterministic feature extraction, disable all training stochasticity and masks. For an image classification baseline, resize the short side to 256, center-crop to 224 and apply the recorded RGB normalization. Return the final normalized class token, and optionally normalized intermediate-layer class tokens and the ordered final patch grid. The backbone's layer normalization is distinct from L2-normalizing a retrieval vector.

**Retrieval:** L2-normalize nonzero class vectors for query and gallery, rank by their dot products, exclude the query itself when it is in the gallery and break ties by stable gallery ID. Return ranked IDs and cosine scores; these are similarities, not calibrated probabilities. Changing normalization, crops or backbone requires re-embedding the gallery. For nearest-neighbor classification, labels and a specified voting rule are additional inputs; do not call retrieval rankings class predictions.

**Classification:** freeze the backbone and fit a biased linear class head on the final class feature, or a declared concatenation of the last four class features and optional mean final patch feature. Initialize weights with normal standard deviation 0.01 and biases zero. A complete practical baseline uses supervised mean cross-entropy, stochastic gradient descent with momentum 0.9, zero initial velocity, no decay and 12,500 updates. For update $t$ out of $T$, use $\eta_t=\eta_{\mathrm{peak}}[1+\cos(\pi t/(T-1))]/2$, velocity $v'=0.9v+\nabla\mathcal L$ and parameters $\theta'=\theta-\eta_t v'$. Choose a fixed full-batch size that fits memory before comparing candidates; rates below refer to that actual batch and are not silently rescaled. Select a peak from the paper's grid $\{0.0001,0.0002,0.0005,0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.3,0.5\}$ on validation, with the feature combination fixed or included in the recorded search. Train with random resized 224 crops using area $[0.08,1]$, the earlier aspect/rectangle sampler and flips of probability 0.5, without the pretraining color/blur transforms; evaluate deterministically. The paper reports the best validation combination, not an untouched test-set selection. Return the selected head and backbone, softmax probabilities and argmax class; lowest class index resolves ties. Evaluate at the declared checkpoints, including the final one; save the earliest head on equal validation accuracy. Reject a nonfinite candidate update and return the last valid selected checkpoint, or no trained head if none exists. This stated optimizer schedule is an engineering completion, not a claim that every benchmark used it.

**Segmentation:** a concrete baseline preserves native image height/width and pads only the right and bottom to multiples of 14, with zero in the normalized RGB space. Reject images exceeding a declared resource limit instead of silently resizing them. The added tokens participate in attention, so this boundary convention can affect edge features. Obtain the patch grid, apply a learned biased per-patch linear class map, bilinearly resize logits to the padded pixel grid with pixel-center coordinates and `align_corners=False`, remove padding, then take argmax, resolving ties by lowest class index. Train only the head using cross-entropy summed over all valid, nonignored original pixels and divided by their total count across the batch; padding never receives a target. Skip an all-ignored batch without advancing optimizer or schedules, and impose a finite attempted-batch cap so an empty-supervision stream terminates. Use the classification head initialization and SGD rule. Before the search, record finite candidate sets for peak, update count and batch size allowed by the budget, and use the corresponding cosine schedule for each candidate. Select on validation mean intersection-over-union: accumulate one confusion matrix over every valid validation pixel, compute each class's intersection divided by union, exclude classes with zero union, then average the remaining ratios. A zero-valid-pixel validation set yields no selection. Keep the earlier head on score ties; on nonfinite updates use the same failure policy as classification. Return selected backbone/head and the original-size class map. A new class set needs a new output map. This explicit output construction does not reproduce multiscale or adapter benchmark numbers.

The paper's depth bin head is also more specific than a generic softmax classifier: the pin uses $a_k=\max(z_k,0)+0.1$, $p_k=a_k/\sum_j a_j$ and $\widehat d=\sum_k p_k d_k$ over 256 equally spaced depth values between task-specific endpoints. Its base implementation computes regression loss on that expected depth; do not infer a bin cross-entropy implementation from the paper's wording alone. A full depth task additionally needs depth units, valid-pixel masks, range, augmentation geometry and selected loss/configuration, which are outside the taught downstream baseline. [C1, depth decode_head.py; P1, Section 7.4]

### 8. Trace a boundary that exposes wrong implementations

Take one worker with two images and two global plus eight local crops. There are four teacher class vectors and twenty student class vectors. The class objective contains 36 image-level cross-entropies: two images, two teacher views and nine eligible student views. A global crop has $16\times16=256$ patches; a local has $7\times7=49$. If two global masks select 25 and 100 patches, the patch Sinkhorn population has 125 vectors, but its loss denominator remains four crops; the two nonempty masks first average their own 25 and 100 losses. The unmasked crops contribute zero. A zero-mask worker still joins distributed patch balancing if other workers have masks.

Class matching swaps global view identity, while patch matching preserves it. Neither operation changes image identity. KoLeo selects the other image within each global slot, never the other crop of the same image. Only after the student update does the EMA teacher change. This trace simultaneously catches view-order errors, the wrong patch denominator, self-neighbors, missing distributed participation and premature teacher updates. It is an analytical trace, not executed validation.

## Use and adapt the method

### Reuse across tasks and domains

For natural-image classification or retrieval with few labels, start with a frozen released encoder and the relevant output procedure above. Keep class labels out of any claimed label-free adaptation stage. Check validation on the actual acquisition conditions, including rare categories and image quality; ImageNet rank does not select the best retrieval model automatically.

For industrial monochrome inspection, a concrete weight-reuse route accepts calibrated grayscale values, maps them by a fixed training-derived range to $[0,1]$, replicates the channel three times and retains the recorded RGB normalization as a declared start. Split by object and acquisition session before curation. Disable color jitter, solarization and flips that erase meaningful intensity or orientation; require both global/local views to retain the fault-bearing region, or remove the local views and recompute the image-loss denominator. First compare frozen features with a labeled head. If adaptation is needed, load compatible student weights, copy them to a new EMA teacher and reset optimizer/schedule state; retain compatible heads only if available, otherwise initialize both matching head pairs afresh. Warm the new heads at a selected lower backbone rate, then compare full adaptation under equal budgets. Changed crops alter the invariance being learned, not just augmentation strength.

An invalid transfer treats arbitrary regions of a microscopy image as equivalent when one contains a rare lesion and another only healthy tissue. The global/local loss can train away exactly the distinction required at deployment. Likewise, adding independent geometric augmentation to the teacher and student patch views breaks their correspondence even when tensor shapes match. A longer schedule cannot repair the wrong target identity.

### Couple each important modification to its learning behavior

For phase restarts below, save a new variant manifest, reset Adam moments/counts and warm-up/temperature/retention clocks for the phase unless an explicit continuation is specified. Preserve a same-shaped teacher's existing lag when continuing a full training state; if only a backbone is available, construct a new matching student/teacher pair and label that as a restart. Initial function preservation, performance under an unchanged recipe and performance after bounded retuning are three distinct comparisons.

| Modification | Weight, state and initial behavior | Coupled training and diagnostic comparison |
| --- | --- | --- |
| Higher spatial resolution, same patch size | Keep patch projection, blocks, heads and class position. Interpolate the spatial position grid; keep the mask grid aligned. Features generally change immediately because attention sees more tokens. | Recompute token counts, crop sizes divisible by 14, mask counts and memory. The paper adds 10,000 updates at 518 and compresses schedules; choose the reduced peak on validation, record optimizer restart/continuation and compare with inference-only interpolation and equal-cost lower resolution. |
| Smaller physical worker batch | Keep weights, but KoLeo neighbor sets shrink and Sinkhorn sees a different population unless explicitly enlarged. Gradient accumulation alone does not recover these nonlinear batch objectives. | Accumulate gradients only after defining targets/neighbors over the intended population, or declare the smaller-population variant. Tune rate, warm-up, loss strength and teacher retention jointly; report images per update and images per teacher timescale. Check feature diversity and retrieval/dense scores, not only loss. |
| Remove patch prediction | Remove patch head/loss; decide separately whether global student masking remains. With masking retained, the class task still changes features relative to unmasked DINO. | No patch-head optimizer state should remain. Retain the image objective and teacher update. Compare masked versus unmasked globals separately at fixed updates and matched compute; inspect dense-task degradation. |
| Untie a shared class/patch head | Clone the old student head into two student heads and the old teacher head into two teacher heads, preserving their respective states. At conversion both branches compute the old functions. | The first gradients differ because tokens and losses differ, so cloned weights can diverge. Initialize independent optimizer entries or explicitly clone them; reset is the tutorial choice. Tune relative loss strength and temperatures only after checking correct denominators. Memory/head compute grow. |
| Change prototype count or bottleneck | A resized head has different coordinates and cannot preserve old distributions. Reinitialize changed student head, copy it into its matching teacher and discard incompatible moments; unchanged backbone remains reusable. | Restart teacher-temperature warm-up and projection freeze. Larger prototype count raises logit memory and changes entropy range $\log K$. Compare downstream task scores and normalized entropy; do not compare raw cross-entropies across counts. A frozen distillation teacher also needs a compatible target map, so arbitrary resizing is invalid. |
| Reduce depth/width or change gated blocks | Treat this as a new student architecture and use the frozen-teacher distillation path when its full heads are available. Cropping weight tensors is not a guaranteed function-preserving conversion. | Reinitialize new dimensions and optimizer state, use zero stochastic depth for the distillation recipe, select student peak/warm-up under a fixed budget and export its own average. Compare immediate outputs, unchanged-recipe performance and retuned performance separately. |

For a concrete high-resolution continuation, copy the accepted student and teacher state, retain their lag, reset Adam moments and construct new 10,000-entry schedules. An explicit proposed search compares peaks at 0.1 and 0.3 times the old peak with equal budgets, 1600 warm-up entries, a 20-step prototype freeze, cosine decay to the smaller of $10^{-6}$ and one percent of the candidate peak, and cosine teacher retention from 0.994 to one. Restart the weight-decay schedule from 0.04 to 0.2. Keep target temperature at the accepted final value rather than assuming a historical ramp. This is a proposed phase variant; Appendix B instead says to compress all schedules, which would also compress teacher-temperature warm-up to 600 entries. Compare both phase policies if the choice matters. The first nonzero update changes reused weights through the new token grid; no new head is necessary. Select with a declared validation metric, keeping the earlier checkpoint on ties. Reject a change that exceeds memory/latency limits or degrades the actual task. Other 10,000-step adaptation proposals below can use these declared schedules as a starting comparison; a fresh head additionally restarts its target-temperature warm-up. These are conditional starts, not demonstrated optimal settings.

For reduced physical batches, preserve **virtual worker partitions** from the reference objective. Each virtual worker keeps its original $b$ image IDs and separate KoLeo candidate sets for its two global slots. Sinkhorn still spans all virtual workers. Draw stochastic-depth subsets once for each original combined $2b$ global and $Lb$ local group at every block/branch; save actual selections and the original group-size scaling. Repeating a seed separately in each microbatch does not reproduce those subsets.

~~~~text
Hold student/teacher weights fixed for the entire intended update.
Generate and save every view, mask, virtual-worker/slot ID and residual selection.
Cache teacher logits and construct targets over the original full populations.
Cache student class/selected-patch features using the saved residual selections.
Treat these cached features as differentiable leaves; run the student heads once.
Form the globally normalized image/patch losses and each virtual-worker KoLeo loss.
Backpropagate into heads and into ALL cached features, including neighbor endpoints.
Recompute the backbone in physical microbatches with identical saved choices/scales.
Backpropagate the inner product of each recomputed feature and its saved gradient.
Sum head/backbone contributions once; compensate any automatic worker averaging.
Only after all contributions, clip, update AdamW, update the teacher and advance clocks.
~~~~

This preserves the mathematical objective and gradients up to numerical evaluation order, provided recomputation reproduces the original features. It is not a bitwise claim. A neighbor feature is never a detached target in the feature-gradient stage. Storing the full graphs is a simpler alternative; recomputation trades storage for extra forwards. If instead the effective population really changes, a starting timescale conversion $m_{\mathrm{new}}=m_{\mathrm{old}}^{B_{\mathrm{new}}/B_{\mathrm{old}}}$ preserves exponential forgetting per image for constant retention; it does not preserve coupled teacher dynamics or establish an optimal schedule.

Clear all accumulated parameter gradients once before the feature/head stage, not before each replay. If the nearest feature to image A belongs to another virtual worker, it remains ineligible for A's KoLeo term even when both are processed on one physical device. Conversely, moving A's original same-worker neighbor onto another physical device must not remove that neighbor or its gradient. This counterexample distinguishes physical placement from the objective's participant sets.

## Specific limits and candidate improvements

**Spatial tokens can serve global computation.** The register study supports adding extra learned tokens, with four used in its experiments, then discarding their outputs. Its DINOv2 Large/ImageNet-22k comparison improves ADE20k from 46.6 to 47.9; this is not evidence for arbitrary checkpoint surgery. [R1, Sections 2.2–3.2](https://arxiv.org/html/2309.16588v2)

~~~~text
Create R nonspatial tokens with independent small nonzero normal initial values.
Insert them after the class token and after adding positions to real image patches.
Copy the same new tokens into the matching EMA teacher; initialize fresh optimizer entries.
Allow them to participate in every attention block, with no direct prediction loss.
Keep mask indices in image-patch coordinates, excluding class/register tokens.
Keep class and patch head inputs unchanged; discard register outputs at export.
Restart a declared adaptation phase, then evaluate the selected backbone and task head.
~~~~

The official pin initializes register values with standard deviation $10^{-6}$. Even zero-valued registers alter attention normalization, so insertion is not function preserving. Their gradients arrive indirectly through attention to class/patch losses; independent initialization avoids forcing identical token roles. Existing weights remain loadable with an explicit new-token exception, but the old output is not guaranteed. Initially use the same backbone/head learning-rate ratios and a reduced phase peak selected on validation; inspect first updates, token norms and spatial-task behavior before increasing it. Added attention work changes from $n^2$ to $(n+R)^2$. Compare unchanged encoder, extra training without registers and extra training with registers at comparable budget. Reject the modification if spatial quality or deployment cost worsens; a prettier map alone is insufficient. This is a concrete adaptation proposal, not a claim that fine-tuning reproduces the follow-up's retraining results.

**Retrieval-based curation inherits seed blind spots.** Nearest-neighbor expansion can repeatedly retrieve common appearances and omit rare but useful acquisition conditions. A concrete extension reserves a declared fraction of the manifest for a seeded uniform sample of eligible deduplicated images, with the remaining fraction selected by the paper's retrieval scheme. Merge unique IDs without refill, preserve source weights in the sampler, and train otherwise matched models. Sweep the fraction under a fixed curation/training budget; select against rare-condition and common-condition validation together. This is not a newly claimed data-selection method. Reject it when added diversity instead increases irrelevant-image exposure or harms the actual task. A better loss cannot restore images the selection stage excluded.

**Patch resolution and invariance can erase needed detail.** Changing the task head cannot recover a small defect removed by crop sampling or the patch projection. First change crop coverage or image resolution with the coupled procedure above. A concrete more invasive proposal changes patch size from 14 to 7, keeping both 224 and 98 crop dimensions divisible by the new size. Let $A_{ocuv}$ be an old patch kernel for output channel $o$, input channel $c$ and spatial coordinates $u,v$. Bicubically resize each such two-dimensional slice to obtain $R_{ocuv}$ on the new $p'\times p'$ grid, with $p'=7$, pixel-center coordinates and no antialiasing. Define

$$
S_{oc}=\sum_{u,v}A_{ocuv},\qquad
A'_{ocuv}=R_{ocuv}+\frac{S_{oc}-\sum_{a,b}R_{ocab}}{(p')^2}.
$$

This additive correction avoids division by a near-zero kernel sum. It preserves each input channel's constant-field response, keeping the old bias, but not nonconstant patches or the full encoder function. Compute the conversion in float64, cast to the intended master precision, and check all candidates for finiteness and per-slice sum agreement within $10^{-5}\max(1,\sum_{u,v}|A_{ocuv}|)$ after casting. On failure retain the old model and reject this conversion; do not commit a partial backbone.

Resize the spatial position grid from $16\times16$ to $32\times32$ for the 224 reference crop, keep class position, blocks, mask token and heads, and rebuild every mask/grid index. Copy the fully converted student into a new matching EMA teacher and reset all optimizer/count/schedule state; this deliberately resets the old teacher lag. Both branches now use patch size 7, so their patch targets align exactly without an unspecified cross-grid mapping. Use the proposed adaptation schedule above, retain the compatible heads and their prototype coordinates, and start with the existing patch-map rate multiplier 0.2. Compare that multiplier with one at the same phase peak/budget if patch-map updates are too small. Gradients reach the converted patch map through both losses at the first positive-rate step. Select rate, mask fraction and duration against a dense-task validation metric, comparing with unchanged-patch higher-resolution inference and equal-cost extra training. Four times as many patch tokens increases attention interactions roughly sixteenfold before class-token effects; the resource tradeoff can defeat the detail gain. Export the accepted new teacher with its patch-size metadata and rebuild downstream heads/galleries. This is an untrained conversion proposal, not a paper result or guaranteed improvement.

The nearest published alternative is **FlexiViT**, already cited by P1. It trains across sampled patch sizes and proposes pseudoinverse resizing: if $B$ is the linear image-patch resize map and $w$ a flattened kernel, use $w'=(B^\top)^+w$. Its exact inner-product argument for enlargement assumes the corresponding resized input and suitable rank; shrinking has an information-loss/distribution condition. That is stronger than preserving constant fields, but it does not guarantee the same full-encoder function after changing tokenization at fixed image resolution. Use its resize as a comparison candidate before adopting the simpler proposal here. The official project also warns that repeated resizing loses information; keep original weights for every candidate conversion. This report does not reconstruct FlexiViT's full training method. [F1, Sections 3.3–3.5](https://arxiv.org/html/2212.08013v2), [official project](https://github.com/google-research/big_vision/blob/main/big_vision/configs/proj/flexivit/README.md)

**Prototype and batch operations remain costly.** Large prototype logits and neighbor comparisons can dominate when attention has already been optimized. Chunking the prototype projection and log-sum-exp is valid only if normalization still spans every prototype and Sinkhorn row reductions still span every participating vector. Similarly, blockwise nearest-neighbor search must search all eligible candidates before selecting a neighbor; keeping only within-block neighbors changes KoLeo. These exact transformations save temporary storage but add passes and do not remove the underlying arithmetic.

## Remaining gaps and sources

The report reconstructs the mechanism, not the unavailable LVD-142M inventory, exact original filtering models or full historical training environment. Exact small-model distillation requires the teacher projection heads; exact high-resolution reproduction lacks its reduced peak rate and fully resolved restart policy. Those dependencies do not prevent using released encoders or implementing the explicit variants above. No proposed modification has measured benefit in this work.

The resource estimate in Table 14 is conditional on specified power and carbon assumptions; the table names A100-40GB while the prose names A100-80GB. Treat its 22,016 GPU-hours as the stated reproduction scenario, not a resource promise for another system. Table 12 also retains large subgroup gaps: Europe 89.7 versus Africa 74.0 is 15.7 percentage points, and high versus low income is 90.5 versus 67.4. These table values should not be replaced by the inconsistent percentage differences in the prose. Table 13's particular label-association test is narrower than a general fairness assessment.

- **P1:** supplied [DINOv2 revision 2](https://arxiv.org/abs/2304.07193v2), Sections 2–9 and Appendices A–C. All substantive text, figures and tables inspected; bibliographic lists used only as source pointers.
- **C1:** [official code at commit 2302b6bf](https://github.com/facebookresearch/dinov2/tree/2302b6bf46953431b969155307b9bed152754069). Retained files and exact hashes are in the source manifest. The inspected training entry implements moving-teacher pretraining, not a verified complete fixed-teacher distillation workflow.
- **I1:** [iBOT](https://arxiv.org/abs/2111.07832), identity/abstract checked online; detailed predecessor comparison reuses the maintained DINO study and P1's explicit comparison.
- **R1:** [Vision Transformers Need Registers, revision 2](https://arxiv.org/html/2309.16588v2), Sections 2–3. The first preprint followed DINOv2's initial release; this April 2024 revision follows the supplied DINOv2 revision. Register support in C1 is therefore an optional addition, not evidence that original DINOv2 used registers.
- **A1:** [RandomApply 0.15 API documentation](https://docs.pytorch.org/vision/0.15/generated/torchvision.transforms.RandomApply.html), checked alongside current documentation to resolve the pinned blur helper's apply/keep distinction. No dependency upgrade is implied.
- **A2:** [PairwiseDistance API documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.PairwiseDistance.html), checked against the retained loss code to identify its internal epsilon placement. No bitwise historical-environment claim follows.
- **F1:** [FlexiViT revision 2](https://arxiv.org/html/2212.08013v2), Sections 3.1–3.5, read to compare patch resizing and its preservation conditions. The official project README was also inspected; weights and implementation were not run.

## Review status

Documentation review does not establish implementation success, reproduced scores or benefit from the proposed modifications.
