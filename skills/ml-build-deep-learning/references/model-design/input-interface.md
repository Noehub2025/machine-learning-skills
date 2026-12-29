# Connect the input to the network

**Contents**

[6. Connect the encoding to its receiver](#6-connect-the-encoding-to-its-receiver) · [7. Identify who chooses the encoding width](#7-identify-who-chooses-the-encoding-width) · [8. Record the input specification](#8-record-the-input-specification)

## Starting point

Match the receiving module’s axes, width and value meanings. If it expects 384 features per unit, the projection must deliver 384 with the semantics the module was trained to use. For a locally adjustable hidden width, compare widths on the same observations. When the projection sets the width of several adjustable layers, use [the shared-width guidance](../backbone/network-size.md#42-adjust-a-shared-input-width-across-the-network). Check the actual tensor, masks and interpretation on one supported input.

## 6. Connect the encoding to its receiver

### 6.1 Distinguish input organization from computations between units

| Input | What input design can specify | What later design must decide |
| --- | --- | --- |
| Several values at one position | Concatenate along the feature axis and project if necessary | How to compute interactions across fields. |
| Several objects of the same kind | Preserve the object axis and use a shared or independent local encoder | How objects interact. |
| Different modalities | Encode separately and retain separate interfaces, or meet a unified protocol | Where and how to fuse modalities. |
| Global condition | Encode a global condition vector | How it affects primary features or output. |
| Condition at each position | Preserve alignment with positions in the primary input | How to condition computation locally or across positions. |
| Existing unified sequence interface | Follow its unit, type, position, and boundary conventions | Use prescribed relationship computations or specify additions. |

Name the axis of concatenation. Joining features gives a different input from appending objects or tokens. Addition also needs a representation convention. Compatible shapes permit the operation, but the meanings of heterogeneous inputs determine whether the sum is appropriate.

For a front end with a convolutional encoder, learned compressor, or cross-modal interaction module, specify its input and output interfaces, coverage, and retained units here. Later chapters handle interactions, depth, width, and internal blocks.

### 6.2 Match shape and meaning at a pretrained interface

| Receiving interface | What to match | Implementation question |
| --- | --- | --- |
| Text token IDs | Tokenizer, vocabulary, special tokens, and templates | Do the IDs retain pretrained token meanings? Arbitrary category IDs cannot substitute for them. |
| Image pixels | Channels, range, resizing, cropping, and normalization | Does the model already encode patches internally? |
| Audio input | Waveform or feature type, actual sample rate, and window convention | Does the declared sample rate match the data? |
| Multimodal input | Media positions, counts, order, and additional structure | Do text markers correspond to the supplied media tensors? |
| Existing features | Feature axis, width, scale, and meaning | Are features supplied at the intended layer? |
| Direct embeddings | Interface support, positions, and special units | Is the input encoded twice, or is a required input missing? |
| Length and position | Supported lengths, padding, truncation, and position handling | Does the receiver actually support the proposed extension? |

The matching tokenizer preserves the token-to-ID mapping used in pretraining. A multimodal processor can supply text, image tensors, and grid information together. [Hugging Face Transformers, preprocessing][hugging-face-transformers-preprocessing] · [Multimodal processor outputs][multimodal-processor-outputs]

Distinguish these changes.

- **Change image resolution at fixed patch size.** This changes the unit count and position grid. Learned absolute position embeddings often require interpolation, and the model may need fine-tuning.
- **Change patch size or channel count.** This changes the shape and meaning of local input.

Check support against the interface of the particular model.

## 7. Identify who chooses the encoding width

Use the following dimensions.

- $q$ is the number of raw values in one input unit.
- $e$ is a local encoding width that can be varied independently.
- $d$ is the width expected by the next module.

There are three cases.

### 7.1 The receiver fixes the width

| Situation | Input design decision |
| --- | --- |
| Existing module requires width $d$ | Make the input encoder produce that width. |
| Pretrained model defines its internal encoding width | Follow its input protocol and internal width convention. |
| Raw values need adaptation to a fixed interface | Define a mapping from $q$ or $e$ to $d$. |

Here $d$ is an interface constraint. A narrower internal encoding can project back to $d$. Verify the expected feature meanings and scale on representative inputs. If both maps are linear, their combined rank is limited by the internal width. If the external interface receives pixels or token IDs, the receiving model may already contain the encoder that produces width $d$.

### 7.2 The local encoding width can vary independently

For example,

$$
\text{category ID}\longrightarrow\text{embedding of width }e
\longrightarrow\text{receiver input of width }d.
$$

If changing $e$ leaves the backbone width independent, choose $e$ locally.

| Factor | Relevance to local width |
| --- | --- |
| Distinctions the field must express | Which task-relevant properties and changes need to survive? |
| Effective supervision and category frequency | Rare categories offer limited support for complex dedicated representations. |
| Category count | Directly affects embedding table size. |
| Subsequent projection | The local width can create a bottleneck. |
| Combination of fields | Individual widths determine the total input width. |
| Engineering budget | Limits table parameters, local activations, and adaptation cost. |

For $K$ categories and embedding width $e$, the table contains $Ke$ parameters. Practical starting points include the following.

- For low-cardinality fields, begin with one-hot encoding or a compact embedding.
- For a learned local embedding, list a few increasing widths and narrow them using the field's meaning and the parameter budget.
- Choose local widths for individual fields and calculate their concatenated width.
- Treat formulas such as the square root or logarithm of category count as heuristics.

If both maps in $q\rightarrow e\rightarrow d$ are linear, their composition has rank at most $e$. Increasing $d$ cannot recover directions already eliminated by the first map. This makes the local bottleneck width consequential.

### 7.3 The input encoder and later layers share an adjustable width

Use [shared-width design](../backbone/network-size.md#42-adjust-a-shared-input-width-across-the-network) to choose this width with the connected blocks. If their family is settled and no closer baseline exists, use its **Starting dimensions** section to choose a concrete trial.

Examples include the following.

- The patch encoder produces width $d$ and the subsequent Transformer blocks use $d$.
- Each field has width $d$ and the subsequent field-interaction layers use the same width.
- The initial layers' output channel count changes together with the configuration of later stages.

Record the shared dimension as $d$. Choose its starting value and adjustments with the affected backbone configuration.

## 8. Record the input specification

| Item | What to record |
| --- | --- |
| Input composition | Observations and conditions in one sample. |
| Availability at inference | Whether each input is available at prediction and whether its arrival time matches training. |
| Target and context | Output coverage and supporting context supplied together. |
| Input units | Fields, tokens, patches, objects, variables, or nodes. |
| Tensor axes | What each axis means and which dimensions can vary. |
| Sampling | Retained observations, intervals, caps, and boundary handling. |
| Feature resolution | Unit coverage, stride, local grouping, or grid dimensions. |
| Value encoding | Units, transformations, category dictionaries, data types, and local maps. |
| Validity | Missing values, unknown categories, padding, and optional inputs. |
| Training coverage | How unknown categories, missing values, and entirely missing groups appear in training. |
| Time, position, and identity | Encoding or structure that carries each. |
| Known relationships | Representations of edges, hierarchy, pairing, and geometry. |
| Receiving interface | Module that receives each representation and any adaptation required. |
| Encoding width | Fixed, independently adjustable, or shared with the backbone. |
| Original positions | Mapping back to image positions, text spans, original members, or physical locations. |
| Preprocessing artifacts | Source of fitted statistics (training data only), category dictionaries, tokenizer version, and image processing implementation version. |
| Size | Typical and maximum unit counts and main encoding parameter counts. |

[hugging-face-transformers-preprocessing]: https://huggingface.co/docs/transformers/main/preprocessing
[multimodal-processor-outputs]: https://huggingface.co/docs/transformers/main/chat_templating_multimodal
