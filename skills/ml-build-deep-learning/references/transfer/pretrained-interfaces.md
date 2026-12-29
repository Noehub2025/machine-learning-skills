# Reuse a pretrained interface

**Contents**

[1. Choose an initial adaptation plan](#1-choose-an-initial-adaptation-plan) · [2. Identify the parameters and interfaces to inherit](#2-identify-the-parameters-and-interfaces-to-inherit) · [3. Adapt the input while preserving useful computations](#3-adapt-the-input-while-preserving-useful-computations) · [4. Connect the feature readout and output head](#4-connect-the-feature-readout-and-output-head)

## Starting point

For new labels, identify which representation is reusable, how inputs must be encoded and which output or readout must change. Check channel or token meanings as well as shape. For representation extraction alone, keep the encoder fixed, including its inference-time statistics, and select the feature level and pooling that preserve the required output granularity. For new labels, fit a task readout with fresh optimizer and schedule state. Start with the supplied preprocessing and weights when compatible. Use representative inputs to check the proposed boundary before attributing a change in quality to fine-tuning.

## Scope and notation

An adaptation plan specifies which weights to start with, which learned abilities to retain, how to connect the current inputs and outputs, which parameters and state will change, and how to restore and run the final predictor. The weights can come from general pretraining, a related task, or an earlier training stage in the same project.

When borrowing only an architecture and initializing all parameters randomly, use the main architecture and model-sizing guidance. When some parameters are inherited and others are new, use this chapter to decide what to transfer and adapt. Design new components in their respective architecture chapters.

Choose the scope and mechanism of updates and the training requirements here. [Chapter 7](../training/training-configuration.md#starting-point), on training configuration, sets the optimizer, absolute learning rates, batch size, schedule, and budget. The learning procedure chapter designs training tasks and losses. [Chapter 8](../diagnosis/diagnose-updates.md#starting-point), on diagnosing learning, investigates failures whose causes are unclear.

## 1. Choose an initial adaptation plan

### 1.1 Start with the differences between the source model and the task

Establish three facts:

1. Which ability does the task need from the source model?
2. Which inputs, outputs, or intermediate computations must change?
3. What changes do training and deployment allow?

Use these facts to propose a first implementation.

| Condition | Initial plan | Reason | When to change it |
| --- | --- | --- | --- |
| Inputs are similar, learned features are relevant, and the output meaning is the main change. | Keep the source feature readout and train a new task head. | Learn a task mapping on established representations. | If sound training still reveals a readout or representation limit, change the head or allow the relevant computations to learn. |
| The task adds input channels, a modality, or a connection, and later source computations remain valuable. | Train the new front end, connector, and task head. Adapt receiving layers if needed. | Feed new observations into the existing computation. | Broaden updates if the front end supplies suitable inputs but later layers still require task-specific changes. |
| The task needs substantial changes to representations or relationships at several stages. | Fine-tune jointly from the start or give adaptation parameters broad coverage of those stages. | Let the necessary computations adapt together. | Adjust coverage and update strength if existing abilities degrade, overfitting emerges, or resource use exceeds the limit. |
| Many task versions must share base weights. | Keep a shared backbone and train task-specific components. | Control storage and switching costs. | Add capacity or train more parameters when task-specific changes are insufficient. |
| Base weight storage is the main limit. | Consider adaptation on a quantized base model. | Reduce storage for base weights. | If activations still dominate, revisit execution or architecture. |
| The model can already perform the task from instructions, demonstrations, or label descriptions. | Construct the input or readout with weights fixed. | Use existing conditioning ability directly. | Consider parameter adaptation if the result falls short. |
| The source ability is useful, but model size, architecture, or inputs are unsuitable for deployment. | Use the source model as a teacher. | Transfer the ability to a model that meets deployment requirements. | Continue with student architecture and learning procedure design. |

Freezing the backbone is a natural start when features transfer well and the task mainly needs a new output mapping. When several computations must change together, start directly with joint fine-tuning.

### 1.2 Name the computation to inherit

Be specific enough to choose an interface. For example:

- Use the source encoder's global representation to train a new classification or regression head.
- Read spatial features before pooling to train local predictions.
- Match two modalities through representations the source model already aligned.
- Use conditional generation and adapt responses for a particular task.
- Connect several pretrained components into a complete predictor.

Specify the layer, the pooling and normalization steps, the treatment of special tokens, and the granularity of the returned features.

### 1.3 Specify the predictor even when no gradients are needed

| Method | What to specify |
| --- | --- |
| Task instructions and in-context examples | Input template, example organization, output format, and interpretation. |
| Class text as a readout | Class descriptions, text representations, matching score, and mapping to classes. |
| Direct use of existing task outputs | Source processor, output interpretation, and any required format conversion. |

In-context learning illustrates the first option. A zero-shot readout using Contrastive Language–Image Pretraining (CLIP) illustrates the second. Both use existing weights without training a soft prompt or a task head. Choose these options when the source already has the required ability. [Brown et al., 2020][brown-et-al-2020] · [Radford et al., 2021][radford-et-al-2021]

## 2. Identify the parameters and interfaces to inherit

Treat the checkpoint as part of a larger specification. Identify:

- The precise checkpoint and version.
- The architecture configuration.
- The image processor, tokenizer, or other input processing.
- The class order, target transformations, and interpretation of outputs.
- The feature interface to read.

Models with the same architecture name can have different training histories and preprocessing. Torchvision specifies preprocessing by model family, variant, and weight version. [Torchvision models and pretrained weights][torchvision-models-and-pretrained-weights]

A practical loading sequence is:

1. Construct the model from its source configuration.
2. Load the source weights.
3. Identify the parts to replace or transform.
4. Initialize only new or explicitly reset parts.
5. Record the parameters actually inherited, transformed, newly created, and left unloaded.

Skipping an obsolete task head may be intentional. A large unexplained set of missing backbone parameters calls for a correction to the architecture or loading procedure. PyTorch's `load_state_dict(..., strict=False)` reports missing and unexpected keys in `missing_keys` and `unexpected_keys`. Check each discrepancy. Initializing the whole model after loading would overwrite the transferred weights.

| Level of compatibility | Question |
| --- | --- |
| Parameter compatibility | Do the names, shapes, and structures correspond? |
| Meaning of parameters | Do channels, fields, tokens, classes, and units still correspond? |
| Usefulness of the inherited computation | Does it retain the required information, relationships, and readout granularity? |

## 3. Adapt the input while preserving useful computations

### 3.1 Use a deterministic conversion for changes of format or units

If only the channel order, units, or format differs, convert the input to the source convention. For example, reorder known channels or convert known physical units at the input. Preserve absolute quantities and changes that matter for the task. Matching means and variances can remove useful signals. If the transformed data still come from a different measurement process, treat that difference as a new interface that may require learning.

### 3.2 Distinguish grayscale input, extra channels, and new modalities

#### Case A. Feed grayscale images to a red–green–blue model

A direct starting point is to copy the grayscale image into three channels, apply the preprocessing specified for the selected weights, and keep the original first layer.

To replace the first layer with a single-channel convolution, derive the kernel from the values the old layer actually receives. If all three input channels are numerically equal to $g$, then

$$
W_1*g+W_2*g+W_3*g = (W_1+W_2+W_3)*g.
$$

Here $W_1,W_2,W_3$ are the original channel kernels and $*$ denotes convolution. Use their **sum**. The relevant single-channel conversion in the PyTorch Image Models library (timm) uses this operation. [timm input convolution conversion][timm-input-convolution-conversion]

If the three copies are subsequently normalized with different channel means $\mu_c$ and standard deviations $\sigma_c$, the first layer receives different values. In terms of raw grayscale $g$,

$$
\sum_{c}W_c*\frac{g-\mu_c}{\sigma_c}
=\Big(\sum_{c}\frac{W_c}{\sigma_c}\Big)*g-\sum_{c}\frac{\mu_c}{\sigma_c}\,W_c*\mathbf 1 .
$$

The single-channel kernel becomes $\sum_c W_c/\sigma_c$. The second term supplies a bias correction. With zero padding, this correction can vary at the image boundary, so folding it into a single bias is exact only in the interior.

#### Case B. Keep original channels and add observations

Keep source weights on the original channels, initialize new-channel weights to zero, and allow the new weights to learn. Decide separately whether to update the original front end.

Initially the network computes the original input path. A zero-valued weight on a new channel can receive a nonzero gradient from that channel's input and the downstream signal. If old channels must stay strictly fixed, one implementation uses separate parameter branches for old and new channels and adds their outputs.

#### Case C. New channels have no clear semantic counterpart

Copying old kernels does not establish a correspondence for a new modality or physical measurement. Decide what the front end should do:

- Transform values and local patterns.
- Select and compress information.
- Establish correspondence with existing representations.
- Supply conditions the downstream model can use.

If the changes are substantial, also consider updating the early layers that receive the new front end's outputs.

### 3.3 Keep the pretrained sampling scheme when first changing resolution

If finer image detail is needed, one starting point is to retain the pretrained patch size and increase the input resolution. For $16\times16$ patches:

| Input resolution | Image tokens |
| --- | ---: |
| $224\times224$ | 196 |
| $384\times384$ | 576 |

The image token count grows by about 2.94 times. Ignoring extra tokens, the number of pairwise interactions in global attention grows by about 8.64 times.

For learned two-dimensional absolute position embeddings, reshape spatial positions to their original grid, interpolate to the new grid, and restore the sequence layout. Preserve nonspatial prefixes such as a class token separately. Torchvision's Vision Transformer (ViT) explicitly separates the class token from the positions being interpolated. [Dosovitskiy et al., 2021][dosovitskiy-et-al-2021] · [Torchvision Vision Transformer implementation][torchvision-vision-transformer-implementation]

- If the higher resolution supplies necessary detail at excessive cost, revisit input organization, including task-appropriate cropping, tiling, or other resolution choices.
- When changing patch size, handle the input projection, sampling, and positions together. FlexiViT gives a specific way to resize the patch projection weights. [Beyer et al., 2023][beyer-et-al-2023]
- For relative or rotary position embeddings (RoPE), use an extension supported by the specific model. Position Interpolation and YaRN are examples developed for rotary embeddings. [Chen et al., 2023][chen-et-al-2023] · [Peng et al., 2024][peng-et-al-2024]

For longer sequences as well, establish both that the model accepts the longer input and that it can use the added range effectively.

### 3.4 Handle new tokens in both the input and output interfaces

First decide why to expand the vocabulary. The existing tokenizer may already express a word adequately in several pieces. Possible reasons to add a token include a stable control symbol, a marker that needs an independent representation, or a frequent domain unit that substantially increases sequence length.

Once the addition is justified:

1. Append entries to the tokenizer, preserve old token identifiers, and save the tokenizer with the model.
2. Resize the model's embedding table.
3. Preserve old rows and initialize the new ones.
4. Provide enough training examples and updates for the new rows.
5. Decide whether the model must generate the new tokens.
6. Handle any weight sharing between input and output.

In Hugging Face Transformers, `resize_token_embeddings` defaults to `mean_resizing=True`. It initializes rows near the existing embedding mean to limit changes in next-token probabilities after vocabulary expansion. The documented distribution uses the old mean and covariance. The implementation scales the empirical covariance by a small factor and falls back to the mean if it cannot sample from that covariance. With that option off, the documented initialization is zero-mean normal with standard deviation `initializer_range`. The function reties shared output embeddings where the model supports weight tying. Resizing alone does not teach a token's meaning. [Transformers model reference][transformers-model-reference] · [Transformers implementation][transformers-implementation]

| Requirement | Parameters that need attention |
| --- | --- |
| Only recognize the new tokens. | Train their new input rows. |
| Also generate the tokens. | Train the corresponding output parameters too. |
| Input and output share a matrix. | Apply updates according to the actual shared parameter. |
| Add only a few entries. | Train specified token rows to avoid updating the whole table unnecessarily. |
| The backbone uses low-rank adaptation (LoRA). | Explicitly include new rows and heads among the parameters to train and save. |

Hugging Face's Parameter-Efficient Fine-Tuning (PEFT) library supports training specified token rows. If the new token is rare in training, a higher learning rate cannot supply missing supervision. Reconsider example construction or keep the original tokenization. [PEFT Trainable Tokens][peft-trainable-tokens]

### 3.5 Define what connects pretrained components

| Difference between components | Connector's task | Starting point |
| --- | --- | --- |
| Feature dimensions differ, but the relationship is direct. | Project the representation. | Start with a simple trainable mapping. |
| Unit counts or granularity differ. | Select, pool, or compress. | Specify positions and information to retain. |
| Cross-modal correspondence is unknown. | Learn the correspondence. | Supply a suitable training objective and jointly adapt one side if necessary. |
| The downstream model expects a particular condition. | Produce a usable conditioning representation. | Preserve gradients from the downstream model to the connector. |

BLIP-2 trains a connector between frozen image and language models. Its design treats the interface, information selection, and learning stages as one problem. [Li et al., 2023][li-et-al-2023]

## 4. Connect the feature readout and output head

### 4.1 Start with a minimal readout at the task's granularity

#### Whole-sample classification or numerical prediction

Use appropriate source pooling and normalization, read features before the old classifier, and add the new task mapping. For features shaped `[B, D]` and $K$ required outputs, `Linear(D, K)` is a simple starting point. Here $B$ is the batch size and $D$ is the feature dimension.

Check which operations the chosen readout retains. Implementations place pooling, normalization, and classification in different locations. A ViT might read the class token or average the image tokens, with different normalization for the two choices.

#### Local or dense prediction

Read features before pooling or from suitable intermediate stages. Specify spatial dimensions and output stride, the mapping from tokens to original positions, the treatment of class and other prefix tokens, and whether the new head needs one scale or several. The timm interfaces distinguish pooled representations, unpooled features, and intermediate feature maps. [timm feature extraction][timm-feature-extraction]

- If a simple head fits poorly, check training first, then compare a more capable readout with allowing the relevant features to adapt.
- For missing local detail, first inspect input resolution and the layer being read.
- If old logits or predicted classes discard necessary distinctions, read more suitable features.

### 4.2 Preserve, transform, or replace a head according to output meaning

| Change | Starting point |
| --- | --- |
| Output meaning, order, and interpretation agree exactly. | Keep the old head. |
| Class count stays the same but class identities change. | Rebuild the head. |
| The new classes are a subset or permutation of the originals. | Retain or reorder rows under an explicit mapping. Account for the new probability interpretation. |
| Target units or standardization change. | Derive the deterministic output conversion or rebuild the relevant mapping. |
| A task is added or output granularity changes. | Add a new head and specify which features it reads. |
| Hierarchy or label relationships change. | Design for the new meanings. Equal output counts alone cannot justify row reuse. |

Recomputing softmax over a class subset changes its normalization set. Keeping the corresponding parameters can therefore change the meaning of the returned probabilities.

[Chapter 1](../model-design/output-readout-and-head.md#starting-point) covers detailed task-head architecture. This chapter determines the readout location, which weights to inherit, and what will train.

[brown-et-al-2020]: https://arxiv.org/abs/2005.14165
[radford-et-al-2021]: https://arxiv.org/abs/2103.00020
[torchvision-models-and-pretrained-weights]: https://docs.pytorch.org/vision/stable/models.html
[timm-input-convolution-conversion]: https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/_manipulate.py
[dosovitskiy-et-al-2021]: https://arxiv.org/abs/2010.11929
[torchvision-vision-transformer-implementation]: https://docs.pytorch.org/vision/main/_modules/torchvision/models/vision_transformer.html
[beyer-et-al-2023]: https://arxiv.org/abs/2212.08013
[chen-et-al-2023]: https://arxiv.org/abs/2306.15595
[peng-et-al-2024]: https://arxiv.org/abs/2309.00071
[transformers-model-reference]: https://huggingface.co/docs/transformers/main_classes/model
[transformers-implementation]: https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_utils.py
[peft-trainable-tokens]: https://huggingface.co/docs/peft/package_reference/trainable_tokens
[li-et-al-2023]: https://proceedings.mlr.press/v202/li23q.html
[timm-feature-extraction]: https://huggingface.co/docs/timm/feature_extraction
