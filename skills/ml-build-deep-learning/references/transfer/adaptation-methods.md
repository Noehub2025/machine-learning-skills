# Configure an adaptation mechanism

**Contents**

[6. Configure standard low-rank adaptation](#6-configure-standard-low-rank-adaptation) · [7. Configure QLoRA quantization, preparation order, and trainable parameters](#7-configure-qlora-quantization-preparation-order-and-trainable-parameters) · [8. Configure other adaptation mechanisms](#8-configure-other-adaptation-mechanisms)

## Starting point

Locate the weight, activation or prompt being adapted. Set the trainable parameters and their initialization, verify that gradients reach them, and specify whether the adapter stays separate or is merged at prediction. Quantized low-rank adaptation also depends on the preparation order, compute type and available kernels. Check the delivered model against the trained form.

## 6. Configure standard low-rank adaptation

### 6.1 Choose which matrices to adapt before tuning rank

Low-rank adaptation (LoRA) adds a low-rank change to an existing matrix. [Hu et al., 2022][hu-et-al-2022]

$$
W_{\mathrm{adapted}}=W_0+sBA.
$$

- $W_0$ is the frozen original matrix.
- $A\in\mathbb R^{r\times d_{\mathrm{in}}}$ is the low-rank down-projection.
- $B\in\mathbb R^{d_{\mathrm{out}}\times r}$ is the up-projection.
- $r$ is the rank and $s$ the scale.
- $d_{\mathrm{in}}$ and $d_{\mathrm{out}}$ are the original transformation's input and output dimensions.

#### Choose the backbone matrices that receive LoRA

| Condition | Starting coverage | Basis for adjustment |
| --- | --- | --- |
| A reliable recipe exists for the same model and a similar task. | Reuse its backbone target matrices. | Adjust for specific capability gaps, resource limits, or behavior changes. |
| The adaptation parameter budget is tight. | Start with suitable attention projections. The query and value projections (`q/v`) are a narrow candidate. | Determine whether these sites cover the required change before repeatedly increasing rank at the same sites. |
| Budget permits and broad adaptation is desired. | Consider relevant linear transformations in attention and in the feed-forward network (FFN). | Account for target sites, rank per site, and total update size together. |

In the reported Quantized LoRA (QLoRA) experiments, targeting all linear layers enabled the method to approach full fine-tuning performance. Parameter-efficient fine-tuning (PEFT) provides `target_modules="all-linear"` for broad coverage. For Transformers pretrained models this selection excludes the output layer. [Dettmers et al., 2023][dettmers-et-al-2023] · [PEFT LoRA developer guide][peft-lora-developer-guide]

#### Check the scope of a fused projection

Match each intended projection to the model's stored weights. Separate query, key and value matrices can be selected individually. For a fused matrix, trace the split and reshape operations to locate the outputs for each head. The total widths can differ when several query heads share a key head. Each query and key used in a dot product must still have the same width. [Ainslie et al., 2023][gqa]

If only query and value should change, restrict the update to their actual slices or split the matrix and remap the checkpoint. The LoRA authors' implementation supports selecting equal-sized blocks. Check the block sizes and order before using that option. [LoRA authors' example][lora-fused] · [MergedLinear implementation][lora-blocks]

Verify that a split preserves the initial outputs. Then inspect the effective weight change after a nonzero update. The selected slices must be able to change and protected slices must stay fixed. At a fixed input, also check the protected projection's output if a bias or another trainable path can change it. [An initially zero update](#64-interpret-first-step-gradients-in-light-of-initialization) alone cannot establish selective adaptation.

#### Identify new modules that need direct training

| Change | Usual starting point | Relationship to backbone LoRA |
| --- | --- | --- |
| A task head is new or has been rebuilt for different output meanings. | Train the entire task head. | It learns alongside the adaptation parameters. |
| The model adds an input projection or cross-modal connector. | Train the new module directly. | This establishes the connection to the existing backbone. |
| The vocabulary has new tokens. | Train the corresponding embeddings and account for outputs and tied weights. | The added entries need learning signals beyond backbone LoRA. |

#### A common configuration

Use LoRA on selected matrices in the existing backbone and train the new task head and connectors directly. The Hugging Face PEFT image-classification tutorial targets backbone `query` and `value` projections and places `classifier` in `modules_to_save` so the full classifier trains and is saved with the adapter. [PEFT image classification tutorial][peft-image-classification-tutorial]

- `target_modules` selects the modules to receive LoRA. If a module contains several projections, [check which ones can change](#check-the-scope-of-a-fused-projection).
- `modules_to_save` selects additional modules to train and save in full. **A task head listed here remains a directly trained head.**

A very large pretrained output projection whose meaning still applies may itself be a reasonable low-rank target. Make that decision separately from the treatment of a newly initialized task head.

### 6.2 Set a trial configuration when no reliable recipe applies

These are **engineering trial settings for ordinary Transformer adaptation**. Prefer an established recipe when its conditions fit.

| Setting | Starting value or choice | Purpose |
| --- | --- | --- |
| Target modules | Use both tables in [Section 6.1](#61-choose-which-matrices-to-adapt-before-tuning-rank). | Cover the necessary computation first. |
| Rank | 8 or 16 | Begin with modest, affordable capacity. |
| Standard LoRA scale | Set $\alpha=r$, giving $s=\alpha/r=1$. | Start with a straightforward scale. |
| Initialization | Use a standard zero initial update. | Preserve the initial computation. |
| LoRA dropout | Start at 0 without evidence of overfitting. Try 0.05 if there is such evidence. | Control added perturbation. |
| Bias | Initially leave original biases frozen. | Limit the trainable set explicitly. |
| Additional modules | Include new heads, connectors, and tokens as the task requires. | Complete the trainable path. |

The LoRA parameter count for one matrix is

$$
r(d_{\mathrm{in}}+d_{\mathrm{out}}).
$$

For a $4096\times4096$ matrix, $r=8$ adds 65,536 parameters and $r=16$ adds 131,072. Broadening coverage and increasing rank at one site therefore change total capacity and training state in different ways.

### 6.3 Adjust to the observed problem

| Observation | Investigate first | Possible response |
| --- | --- | --- |
| Training fit and task performance are both inadequate, although parameters update. | Do adaptations cover the essential computation? | Change target locations first, then decide whether to increase rank. |
| Coverage fits the task but low-rank capacity is limiting. | How much capacity is needed? | Compare nearby settings, such as 8 to 16 or 16 to 32. |
| Training fit is adequate but performance on the intended task deteriorates. | Is adaptation too strong, or does supervision lack coverage? | Use more conservative updates, suitable dropout, narrower coverage, or a revised learning requirement. |
| The new head behaves abnormally while backbone adapters learn. | Does the head actually train, and are its targets valid? | Correct the full trainable set. |
| More rank does not have the expected effect. | Did the scale or coverage change as well? | Interpret capacity, scale, and locations together ([Section 6.5](#65-adjust-rank-and-scaling-together)). |
| The loss fails to decrease or parameters do not move. | Check implementation, targets, gradients, and optimizer membership. | Use learning diagnostics before attributing the problem to rank. |

### 6.4 Interpret first-step gradients in light of initialization

A common initialization draws $A$ randomly and sets $B=0$, so initially $BA=0$. This is the default for standard linear LoRA layers in PEFT. [PEFT LoRA reference][peft-lora-reference]

For input $x$ and output loss gradient $\delta$,

$$
\frac{\partial L}{\partial B}=s\,\delta\,(Ax)^{\top},\qquad
\frac{\partial L}{\partial A}=s\,B^{\top}\delta\,x^{\top}.
$$

If both factors enter the loss only through their product, initializing both to zero gives zero initial gradients for both. With the usual initialization, $A$ has zero gradient at the first step because $B=0$. The gradient for $B$ can already be nonzero, allowing the branch to start learning. Check that the intended branch can learn and interpret initially stationary parameters using the initialization rule.

### 6.5 Adjust rank and scaling together

Two common scaling conventions are

$$
s_{\mathrm{LoRA}}=\frac{\alpha}{r}, \qquad s_{\mathrm{rsLoRA}}=\frac{\alpha}{\sqrt r}.
$$

For $r=16$ and $\alpha=16$, the scales are 1 and 4, respectively. Switching to rank-stabilized LoRA (rsLoRA) changes the actual scale even when rank and alpha stay fixed. [Kalajdzievski, 2023][kalajdzievski-2023]

In standard LoRA, holding $\alpha=16$ and raising $r$ from 16 to 32 lowers the scale from 1 to 0.5. This comparison increases capacity and halves scaling at the same time. Record the actual convention. A rank change can affect both parameter count and optimization.

### 6.6 Choose a variant to address a specific problem

| Method | Reason to consider it | Change to standard LoRA |
| --- | --- | --- |
| **Weight-Decomposed Low-Rank Adaptation (DoRA)** | Compare separate magnitude and direction updates within a limited parameter budget when extra computation is affordable. | Add magnitude parameters and use a low-rank directional update. [Liu et al., 2024a][liu-et-al-2024a] |
| **AdaLoRA** | Total capacity is limited and ranks are hard to allocate by hand. | Estimate importance and redistribute a budget during training. [Zhang et al., 2023b][zhang-et-al-2023b] |
| **Principal Singular Values and Singular Vectors Adaptation (PiSSA)** | Initialize from a low-rank component of the original weights when decomposition and changed delivery requirements are acceptable. | Repartition the frozen and trainable components. [Meng et al., 2024][meng-et-al-2024] |
| **LoRA-Fine-Tuning-Aware Quantization (LoftQ)** | Reduce initial approximation error when a quantized base is needed. | Choose quantized weights and low-rank initialization jointly. [Li et al., 2024][li-et-al-2024] |
| **rsLoRA** | Use a different rank-dependent scaling convention. | Rescale the low-rank update. [Kalajdzievski, 2023][kalajdzievski-2023] |
| **LoRA+** | Improve the interaction of the two factors during optimization. | Use different learning rates, with the higher rate on $B$. [Hayou et al., 2024][hayou-et-al-2024] |
| **LoRA with Frozen A (LoRA-FA)** | Storing certain activations is costly during adaptation. | Freeze the down-projection $A$, train only $B$ in the branch, and use the method's optimization procedure. [Zhang et al., 2023a][zhang-et-al-2023a] |

#### Schedule the AdaLoRA stages

Specify an initial learning phase at the initial capacity, a budget adjustment phase, and a final phase with the budget fixed. With the corresponding PEFT implementation, align the phases with parameter update steps and call `update_and_allocate()` after each optimizer update, while the required gradients are still available. Restore progress and associated state when resuming training. [PEFT AdaLoRA][peft-adalora]

#### Account for the changed base model in PiSSA

Write the decomposition and final weight as

$$
W_0=W_{\mathrm{res}}+B_0A_0,\qquad W_{\mathrm{final}}=W_{\mathrm{res}}+BA.
$$

$B_0A_0$ is the initial low-rank component of the original weight, $W_{\mathrm{res}}$ the frozen residual, and $A,B$ the trained factors. The change relative to the **original** model is

$$
\Delta W=BA-B_0A_0=\begin{bmatrix}B & -B_0\end{bmatrix}\begin{bmatrix}A\\ A_0\end{bmatrix}.
$$

Adding the final $BA$ directly to untouched $W_0$ would count the initial low-rank component twice. Either save the matching residual base or retain the initial information needed to convert the result to ordinary LoRA for $W_0$. The factorization shows that the converted adapter has rank at most $2r$, with correspondingly higher factor storage in this representation. [Meng et al., 2024][meng-et-al-2024]

## 7. Configure QLoRA quantization, preparation order, and trainable parameters

### 7.1 Check that weight quantization addresses the bottleneck

Adapting a quantized base is useful when base weight storage is the main limit. If long-sequence activations dominate, the model may still exceed memory. Consider activation recomputation, smaller microbatches, or a different adaptation structure. In QLoRA, low bit width primarily describes base weight storage. Specify compute precision and the precision of trainable modules separately. [Dettmers et al., 2023][dettmers-et-al-2023]

### 7.2 Prepare the model in an order that preserves trainable components

For Hugging Face PEFT and a quantization backend that supports the required operations:

1. Choose the tokenizer, task head, and new tokens. Append the tokens to the tokenizer.
2. Load the quantized base model. Specify quantization type, base weight storage, and compute precision.
3. Make model-side size and interface changes such as resizing embeddings and replacing the head. These modules are often outside the quantized set and can then be changed after loading.
4. Prepare the low-bit model for training with `prepare_model_for_kbit_training` on this implementation path.
5. Inject LoRA or the selected adaptation parameters.
6. Include any heads, connectors, or added embeddings that must train directly, for example through `modules_to_save` or specified token rows.
7. Create the optimizer after establishing this configuration.
8. Check the actual trainable set and one update against the plan.

Preparation freezes existing parameters. Running it on the whole model again after adapter injection can therefore freeze the new parameters too. For supported backends it also promotes eligible nonquantized 16-bit floating-point (FP16) and bfloat16 (BF16) parameters to 32-bit floating point (FP32), increasing their storage. By default it enables activation checkpointing (recomputation) for supported quantized models. On the reentrant checkpointing path, embedding outputs must participate in gradient tracking so backward computation can proceed. The source version and checkpointing mode determine how this is enabled. Check whether [Section 7.1](#71-check-that-weight-quantization-addresses-the-bottleneck)'s recomputation is already active, and disable it explicitly if unnecessary. [PEFT preparation implementation][peft-preparation-implementation]

### 7.3 Keep a source configuration together

An example in the official PEFT quantization guide uses the following combination. [PEFT quantization guide][peft-quantization-guide]

- Mistral-7B.
- Four-bit NormalFloat (NF4) weights.
- Double quantization.
- BF16 computation where supported.
- `r=16`.
- `lora_alpha=8`.
- Query, key, value, and output projections (`q/k/v/o`).
- `lora_dropout=0.05`.
- Frozen original biases.

The scale here is $s=8/16=0.5$, compared with $s=1$ in the engineering starting point in [Section 6.2](#62-set-a-trial-configuration-when-no-reliable-recipe-applies). The guide's values illustrate a complete configuration for a particular model. When combining quantization with PiSSA, DoRA, or LoftQ, follow a procedure supported by the implementation, including any reference weights, quantization of residuals, and final save format.

## 8. Configure other adaptation mechanisms

### 8.1 Add task-specific nonlinear computation with a bottleneck adapter

Consider an adapter when existing features are useful, head-only training is insufficient, several stages need to change, and deployment can keep extra modules. A concrete bottleneck is

$$
d\rightarrow b\rightarrow d,
$$

where $d$ is the original feature width and $b$ the bottleneck width. Put a nonlinearity between the projections and add the result through a residual or parallel connection. The original adapter design inserts adapters in series after sublayers. [Houlsby et al., 2019][houlsby-et-al-2019]

The official AdaptFormer image implementation uses:

- A branch in parallel with the FFN.
- Bottleneck width 64.
- Branch scale 0.1.
- A randomly initialized down-projection.
- A zero-initialized up-projection.

This combination provides a reuse candidate for a similar vision Transformer. [Chen et al., 2022][chen-et-al-2022] · [AdaptFormer image implementation][adaptformer-image-implementation]

| Observation | Adjustment |
| --- | --- |
| The branch misses stages that need to change. | Change insertion sites or covered layers first. |
| Placement is suitable but capacity is insufficient. | Adjust bottleneck width. For example, compare 32 and 128 around 64 as engineering trials. |
| Early behavior departs sharply from the source model. | Check the branch's initial contribution and for accidental backbone updates. |
| Training fit is strong but generalization deteriorates. | Remove unnecessary capacity or coverage and adjust training. |
| Extra inference computation exceeds limits. | Consider a suitable adaptation that can merge into the original weights. |

Train the adapter, task head, and explicitly added modules. Frozen layers after an internal adapter must still propagate gradients back to it.

### 8.2 Adapt features with scale and shift or IA³

Consider restricted modulation when source features are already useful, modest scale or offset changes may suffice, and final compute cost matters. Fixed task-specific modulation can take the form

$$
y=\gamma\odot h+\beta,
$$

where $h$ is the original feature, $\gamma,\beta$ are task-specific parameters, and $\odot$ denotes elementwise multiplication. To preserve the initial function exactly, start from $\gamma=1,\beta=0$. The original Scaling and Shifting Features (SSF) recipe uses a random initialization close to identity. [Lian et al., 2022][lian-et-al-2022]

To determine whether modulation can merge into a layer, inspect its position. If it acts on the **output** of a linear transformation

$$
h=Wx+b,
$$

the merged weight and bias are

$$
W'=\operatorname{diag}(\gamma)W,\qquad b'=\gamma\odot b+\beta.
$$

If scaling acts on its **input**, so $y=W(\gamma\odot h)+b$, scale the columns of the weight matrix,

$$
W'=W\operatorname{diag}(\gamma).
$$

These formulas require adjacency without an intervening operation and a deployment implementation that can express the resulting bias. Input-dependent modulation or an intervening nonlinearity prevents this direct folding.

Infused Adapter by Inhibiting and Amplifying Inner Activations (IA³) scales attention keys and values and the intermediate FFN activations. The first two act on projection outputs. The last acts on the input of the second FFN linear transformation. These positions permit the corresponding folds above. [Liu et al., 2022][liu-et-al-2022] · [PEFT IA³ reference][peft-ia3-reference]

If restricted modulation still cannot express the required computation after effective training, consider a more expressive adapter, a low-rank update, or updating the original parameters.

### 8.3 Choose where learned prompts enter, how long they persist, and what they cost

Visual Prompt Tuning (VPT) illustrates two choices for a vision Transformer. [Jia et al., 2022][jia-et-al-2022]

- **Shallow.** Add prompts only at the first layer's input. Their states pass through the remaining layers.
- **Deep.** Each layer has separate prompt parameters. Discard the preceding layer's prompt-position outputs and replace them with the next layer's prompts. The prompt count therefore does not accumulate across layers.

The paper studies prompt count, initialization, and dropout. To narrow a first search, start with shallow prompts for a simple connection and few parameters. Consider deep prompts when several stages need direct influence. For a suitable ViT, 10 prompts provide one trial. Compare 50 if the smaller configuration lacks capacity and the budget permits. These are exploration settings for applicable conditions.

For an original sequence of $N$ units and $p$ prompts, the number of dense attention score entries rises from $N^2$ to $(N+p)^2$. Few learned parameters can still add appreciable inference compute.

Decide which layers receive prompts, how original positions and special tokens are treated, whether prompts and task head train together, whether prompts must always remain at inference, and where gradients must flow. For prefix-tuning, follow the specific model's attention prefix mechanism. Prefixes are added to keys and values at each layer and have a different lifetime from VPT tokens. [Li and Liang, 2021][li-and-liang-2021] · [PEFT prefix-tuning reference][peft-prefix-tuning-reference]

### 8.4 Design an independent side network

Consider this arrangement when backpropagation through a large backbone is the main burden, its features are useful, and the deployment can use a side network for adaptation and prediction. Specify:

1. Side network depth and width.
2. Which backbone layers supply features.
3. How those features are projected and fused.
4. How the output connects to the task head.

Ladder Side-Tuning (LST) uses a narrower side network with cross-layer connections and an initialization derived from source weights. Different experiments use different width reductions. Structure and initialization are both part of this method. [Sung et al., 2022][sung-et-al-2022]

| Problem | First change to consider |
| --- | --- |
| The side network lacks local or early features. | Add suitable feature connections. |
| It receives enough information but has insufficient processing capacity. | Increase side network capacity. |
| Backbone forward passes and intermediate features remain too expensive. | Use fewer connections or a more suitable source model. |
| Deployment cannot include the side network. | Choose a mergeable adaptation or transfer the ability to the deployment model. |

When backbone features serve as fixed inputs, gradients primarily pass through the side network and its connections. Recheck the gradient path if a front end before the backbone must train or if the side path feeds back into backbone computations. Among the Res-Tuning arrangements, the memory-efficient Res-Tuning-Bypass variant specifically provides the independent backward path described here. [Jiang et al., 2023][jiang-et-al-2023]

### 8.5 Use butterfly orthogonal fine-tuning when its constraints fit

Butterfly orthogonal fine-tuning (BOFT) restricts weight changes using multiplicative orthogonal transformations with a butterfly factorization. First establish why this change is appropriate. Then decide:

- Which matrices participate.
- Which dimensions can interact through the block structure and butterfly stages.
- Whether capacity and computation fit the task.
- Whether the deployment implementation can merge the update.

When the task clearly needs changes outside the constraint, increasing structural complexity may have little value. Reconsider low-rank updates, adapters, or original-parameter updates. Choose a block size in the context of the actual matrices and task. [Liu et al., 2024b][liu-et-al-2024b] · [PEFT orthogonal fine-tuning guide][peft-orthogonal-fine-tuning-guide]

[hu-et-al-2022]: https://arxiv.org/abs/2106.09685
[gqa]: https://arxiv.org/abs/2305.13245
[lora-fused]: https://github.com/microsoft/LoRA#additional-notes
[lora-blocks]: https://github.com/microsoft/LoRA/blob/main/loralib/layers.py#L155-L198
[dettmers-et-al-2023]: https://arxiv.org/abs/2305.14314
[peft-lora-developer-guide]: https://huggingface.co/docs/peft/main/developer_guides/lora
[peft-image-classification-tutorial]: https://huggingface.co/docs/peft/main/task_guides/image_classification_lora
[peft-lora-reference]: https://huggingface.co/docs/peft/en/package_reference/lora
[kalajdzievski-2023]: https://arxiv.org/abs/2312.03732
[liu-et-al-2024a]: https://arxiv.org/abs/2402.09353
[zhang-et-al-2023b]: https://arxiv.org/abs/2303.10512
[meng-et-al-2024]: https://arxiv.org/abs/2404.02948
[li-et-al-2024]: https://arxiv.org/abs/2310.08659
[hayou-et-al-2024]: https://arxiv.org/abs/2402.12354
[zhang-et-al-2023a]: https://arxiv.org/abs/2308.03303
[peft-adalora]: https://huggingface.co/docs/peft/package_reference/adalora
[peft-preparation-implementation]: https://github.com/huggingface/peft/blob/main/src/peft/utils/other.py
[peft-quantization-guide]: https://huggingface.co/docs/peft/main/developer_guides/quantization
[houlsby-et-al-2019]: https://arxiv.org/abs/1902.00751
[chen-et-al-2022]: https://arxiv.org/abs/2205.13535
[adaptformer-image-implementation]: https://github.com/ShoufaChen/AdaptFormer/blob/main/main_image.py
[lian-et-al-2022]: https://arxiv.org/abs/2210.08823
[liu-et-al-2022]: https://arxiv.org/abs/2205.05638
[peft-ia3-reference]: https://huggingface.co/docs/peft/package_reference/ia3
[jia-et-al-2022]: https://arxiv.org/abs/2203.12119
[li-and-liang-2021]: https://arxiv.org/abs/2101.00190
[peft-prefix-tuning-reference]: https://huggingface.co/docs/peft/package_reference/prefix_tuning
[sung-et-al-2022]: https://arxiv.org/abs/2206.06522
[jiang-et-al-2023]: https://arxiv.org/abs/2310.19859
[liu-et-al-2024b]: https://arxiv.org/abs/2311.06243
[peft-orthogonal-fine-tuning-guide]: https://huggingface.co/docs/peft/main/conceptual_guides/oft
