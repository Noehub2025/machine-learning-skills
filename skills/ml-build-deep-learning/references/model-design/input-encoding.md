# Encode values and relationships

**Contents**

[4.1 Choose an encoding for the receiving module](#41-choose-an-encoding-for-the-receiving-module) · [4.2 Choose units, transformations, and scales for numeric fields](#42-choose-units-transformations-and-scales-for-numeric-fields) · [4.3 Encode the observed category and preserve its meaning](#43-encode-the-observed-category-and-preserve-its-meaning) · [4.4 Choose a numeric mapping and an identity mechanism for field tokens](#44-choose-a-numeric-mapping-and-an-identity-mechanism-for-field-tokens) · [4.5 Distinguish missing observations from observed values](#45-distinguish-missing-observations-from-observed-values) · [5.1 Time and space](#51-time-and-space) · [5.2 Identities and roles](#52-identities-and-roles) · [5.3 Known relationships](#53-known-relationships)

## Starting point

Start from the meaning of each field and the interface that will use it. Preserve observed zeros, missing values and padding separately when the distinction affects use. Give positions, times or identifiers a separate encoding only where the layout and known schedule leave a needed relationship implicit. Preserve endpoints or membership when different assignments change the answer.

## 4. Encode numbers, categories, and missing observations

A fixed-field vector usually needs no separate field-identity embedding. Numeric values can remain scalars. Encode categories with one-hot vectors or table lookups, then combine features at fixed positions. When each field forms its own token, specify how a number becomes a vector and how the receiver knows which field it represents.

### 4.1 Choose an encoding for the receiving module

| Receiving interface | Numeric fields | Categorical fields | How fields remain distinct |
| --- | --- | --- | --- |
| A fixed feature vector, for example for a multilayer perceptron (MLP) | Keep scalars after any necessary transformation and scaling | One-hot encode, or look up vectors and concatenate them | Fixed column positions and their corresponding weights. |
| A fixed attribute vector per object or node | Process fixed fields within each object | Encode and place each value in its attribute position | Correspondence between the attribute axis and local encoding parameters. |
| One token per field | Map the value to the vector the receiver expects | Look up a vector and match its width if necessary | Field-specific mappings or another field-identity mechanism. |
| Pretrained model or fixed interface | Follow its numeric processing and representation conventions | Use its vocabulary, indices, and encoding | Use the mechanism the interface specifies. |

| Concept | What it encodes | Purpose |
| --- | --- | --- |
| **Numeric vectorization** | The current value, for example a length of `10.5` | Map a scalar to the vector the receiving module requires. |
| **Category-value embedding** | The observed category, for example “steel” for material | Represent the value the field takes. |
| **Field identity** | The field itself, for example “length” or “weight” | Identify which field the value belongs to. |

An MLP can use a category embedding for material and use fixed positions to distinguish length, weight, and material. A separate field-identity vector would usually be redundant.

### 4.2 Choose units, transformations, and scales for numeric fields

A numeric field in a fixed vector can go straight into the model as a scalar after preprocessing. A richer vector encoding can also help in some tasks, as [Section 4.4](#44-choose-a-numeric-mapping-and-an-identity-mechanism-for-field-tokens) describes.

| Numeric property | Possible treatment | What to specify or check |
| --- | --- | --- |
| Units and range already fit the task | Keep the original value or use simple fixed scaling | Does the receiving module specify an input range? |
| Fields differ substantially in magnitude | Standardize by field or use another suitable scale | Which statistics apply to each field? |
| Nonnegative values span orders of magnitude | Compare a suitable monotone transformation such as `log1p` | Does it accept the values, and how does it change distinctions that matter? |
| Many extreme values | Robust scaling or clipping with a stated basis | Are extremes valid signals or anomalies? Which differences does clipping remove? |
| Binary indicator | Usually keep `0/1` | Does missingness need its own representation? |
| Periodic quantity, such as an angle | Use a periodic representation such as sine and cosine | Specify the period and any nonperiodic information to retain. |

1. **Unify units first.** A field should not mix meters with centimeters or seconds with milliseconds across samples.
2. **Define scaling per field.** Different kinds of measurements need separate consideration even when stored in one vector.
3. **Estimate transformation parameters on training data only.** Exclude validation and test data from fitted statistics. In cross-validation, fit separately within the training portion of each fold. Standardization can itself be sensitive to outliers.
4. **Version preprocessing with the model.** Save fitted statistics, category dictionaries, tokenizer version, and image processing implementation. Reuse them as fitted at inference.
5. **Specify boundary cases.** Cover constant fields, zero scale, out-of-range observations, and values outside a transformation's domain.

After preprocessing, follow the receiving interface.

- A fixed-vector interface can usually receive the scalar in its column.
- For an interface that needs a vector per field, choose an encoding in [Section 4.4](#44-choose-a-numeric-mapping-and-an-identity-mechanism-for-field-tokens).

### 4.3 Encode the observed category and preserve its meaning

A category ID usually serves only as an index.

| Category property | Possible encoding | What to specify or check |
| --- | --- | --- |
| Few unordered categories | One-hot vector or compact embedding | Encoding size and whether the dictionary is fixed. |
| Many unordered categories | Integer ID that indexes an embedding table | Table size and handling of rare or unknown categories. |
| Ordered levels | Numeric rank, ordinal representation, or embedding | Is only the order known, or do distances between levels have meaning? |
| Several categories in one field | Multi-hot vector or set of category IDs | Do counts, duplicates, or weights matter? |
| A previously unseen category can occur at prediction | Reserve an unknown category or define a way to extend the dictionary | Can the actual interface accept the new category? |
| The category can be missing | Reserve a missing category or another explicit representation | Must absence be distinguishable from observing a new category? |

A lookup returns the vector for the given category ID. It is equivalent to multiplying a one-hot vector by the embedding matrix without constructing the full one-hot vector. Category count and vector width are separate parameters.

A dedicated unknown or missing embedding needs training examples that use it to learn from that condition. If training never selects the unknown row, it receives no direct signal from an unknown observation. Common options include the following.

- Map categories below a frequency threshold to the unknown category.
- During training, replace a small random fraction of known categories with the unknown or missing category.

| Situation | Can fields share a category table? |
| --- | --- |
| IDs in two fields happen to be `1, 2, 3` | Matching numbers alone establish no shared meaning. |
| Fields use different category systems | Use separate namespaces or separate parameters. |
| Fields genuinely refer to the same category system | Consider sharing category representations while retaining field roles. |

For example, city of birth and city of work can share city embeddings. The network still needs to know which role a city has. Fixed vector positions, field-specific mappings, or explicit field identity can supply it.

### 4.4 Choose a numeric mapping and an identity mechanism for field tokens

When each field is a separate unit and the receiver needs a $d$-dimensional vector per field, a numeric field can use

$$
z_j=\widetilde{x}_j w_j+b_j.
$$

- $\widetilde{x}_j$ is the processed scalar for field $j$.
- $w_j,b_j$ are learned $d$-dimensional parameters specific to the field.
- $z_j$ is the $d$-dimensional field representation the receiver uses.

This mapping serves two purposes.

1. It maps the scalar to a vector of the required width.
2. It gives each field its own mapping. The field-specific $b_j$ also conveys field identity.

The Feature Tokenizer + Transformer (FT-Transformer) encodes numeric fields this way. [Gorishniy et al., *Revisiting Deep Learning Models for Tabular Data*][gorishniy-et-al-revisiting-deep-learning-models-for-tabular-data]

Within a field, the representation changes linearly along a single direction $w_j$. If the value and target have a distinctly nonlinear relationship, compare richer numeric embeddings, such as piecewise linear encoding or periodic embeddings. In the authors' experiments, these improved on conventional components such as a linear layer in several settings. Simple MLP-like models with suitable embeddings could also match attention-based models in their comparisons. [Gorishniy et al., *On Embeddings for Numerical Features in Tabular Deep Learning*][gorishniy-et-al-on-embeddings-for-numerical-features-in-tabular-deep-learning]

| Current design | Existing way to distinguish fields | Starting decision |
| --- | --- | --- |
| Fixed vector of columns enters an MLP | Columns have distinct weights | Usually omit extra field-identity embeddings. |
| Each field has its own encoder parameters | Field-specific mappings | Start with the existing mechanism. |
| Shared encoder, receiver uses field positions or types | Position or type information | Check that it preserves required distinctions. |
| Shared encoder, receiver has no way to distinguish fields | Field identity is missing | Supply identity or change the encoder or receiver. |

### 4.5 Distinguish missing observations from observed values

A missing-value convention must answer two questions.

- Which computable value will ordinary network operations receive?
- How will the network know whether it came from an observation?

| Case | Meaning | Possible representation |
| --- | --- | --- |
| Observed numeric zero | An observation was made and its value was zero | Value `0` with a valid observation flag. |
| Missing numeric field | The field exists but has no supplied value | Finite fill value and observation flag, or a dedicated missing representation. |
| Missing categorical field | The category was unobserved | Explicit missing category. |
| Category absent from the dictionary | An observation belongs to a new category | Unknown-category encoding. |
| Padding | The position only fills space and represents no member | Padding flag, length, or valid-position information. |
| Missing optional input group | A modality or group was absent | Group validity and a convention for its missing input. |

Zero filling alone usually conflates these cases. A fill value makes computation possible. An observation flag preserves its meaning.

#### 4.5.1 Fixed feature vectors

One direct procedure for a missing number is as follows.

1. Apply the selected transformation to observed values.
2. Fill missing positions with a finite value, such as `0` on the transformed scale.
3. Append an observation flag for each affected field. Use `1` for observed and `0` for missing.

This distinguishes an observed zero from a filled zero. Preprocessing interfaces can configure imputation and missing indicators separately. [scikit-learn, SimpleImputer][scikit-learn-simpleimputer]

Fill missing values before an ordinary linear layer, attention operation, or similar computation receives them. Multiplying a not-a-number value (`NaN`) by zero still yields `NaN`.

#### 4.5.2 One token per field

Two choices are available.

- Encode the filled value and its observation flag together.
- Substitute a field-specific representation when that field is missing.

One form of the second choice is

$$
z_j=m_j\,(\widetilde{x}_j w_j+b_j)+(1-m_j)u_j,
$$

where $m_j$ marks an observation and $u_j$ is a learned missing vector for the field. Use a finite $\widetilde{x}_j$ in this expression. Sending a filled zero directly into the map in [Section 4.4](#44-choose-a-numeric-mapping-and-an-identity-mechanism-for-field-tokens) would give $b_j$, the same representation as a genuine observation equal to the fill value, such as a standardized value at the mean.

A missing field can still be a meaningful position. “Weight unmeasured” differs from both “weight zero” and padding added to align shapes. Likewise, assigning a `PAD` category ID and telling later modules which positions are valid are separate interface decisions.

#### 4.5.3 Missing input groups and training coverage

Check which keys each required query can read after combining padding, group and visibility masks. A group with one member still has a source if the query can read itself. If no key remains, preserve the access restrictions and define what the receiver should do.

For an optional group, a validity flag can let the receiver skip its contribution. If the receiver needs a representation of absence, it can read a learned placeholder. Test the empty case on the execution path in use. Ordinary softmax over all negative-infinity logits can produce a nonfinite result, while some attention implementations return zeros. Check the resulting contribution after projection, including any bias. [PyTorch, fully masked rows in attention][pytorch-fully-masked-rows-in-attention]

As with an unknown category, a dedicated missing representation needs training examples that exercise it. If a modality is always present in training but can be absent in deployment, randomly drop it for a fraction of training examples (modality dropout) so that training covers the missing-input convention.

## 5. Supply time, position, identity, and known relationships

Values alone may leave the receiver unable to identify an observation, locate it, or match it to another observation. Determine which information matters and how it enters the interface.

### 5.1 Time and space

| Information | When it matters | Possible representation |
| --- | --- | --- |
| Order | Text, steps, frames, or observations with a meaningful order | Position indices, order encoding, or the receiver's position mechanism. |
| Actual time | Sampling is irregular or absolute time matters | Timestamp, relative time, calendar features, or periodic features. |
| Elapsed time | The interval changes the meaning of an observation | Time between observations, since a reference, or since the last observation. |
| Spatial position | Images, point clouds, regions, or object layouts | Grid or continuous coordinates, or region extent. |
| Physical scale | Pixel spacing or measured distance matters | Actual spacing, scale factor, or physical coordinates. |
| View and registration | Multiple views or sensors | View identity, camera parameters, or known coordinate transforms. |

With regular sampling, indices can map to physical positions at fixed intervals. With irregular sampling, an ordinal index alone generally loses elapsed time. The gated recurrent unit with decay (GRU-D), for example, uses observation masks and elapsed time alongside values. Its choice of inputs can be used independently of its recurrence. [Che et al., *Recurrent Neural Networks for Multivariate Time Series with Missing Values*][che-et-al-recurrent-neural-networks-for-multivariate-time-series-with-missing-values]

If storage order has no task meaning, as in a set, point cloud, or candidate group, omit encodings of arbitrary order. They can break the permutation symmetry that later computation relies on.

Timestamp precision also matters. A 32-bit floating-point number (`float32`) has 24 significant binary digits. At contemporary Unix timestamps, adjacent representable values are about 128 seconds apart for timestamps in seconds and roughly two minutes apart for timestamps in milliseconds. Subtract a reference time before casting, or calculate the offset in 64-bit precision (`float64`) and pass the smaller result to the network.

### 5.2 Identities and roles

| What must be distinguished? | What can identify it? | Problem to avoid |
| --- | --- | --- |
| Field or variable | Field-specific parameters, field ID, or an axis position the network actually uses | Equal values from different fields become indistinguishable. |
| Modality or input-source type | Separate encoders, type encoding, or interface groups | The receiver treats distinct modalities as identical units. |
| Object or sensor | Stable identity, type, attributes, or membership index | The receiver confuses object identity with arbitrary storage position. |
| Input role | Markers for primary observation, given condition, or support sample | Inputs in the same format serve different purposes that the receiver cannot distinguish. |
| Request or set membership | Batch axis, member-to-sample map, or segment indices | Concatenating independent inputs erases their boundaries. |

Identify the mechanism the receiver uses. Some interfaces already convey identity without an added embedding. Later computation may require a set-level output to stay unchanged under permutation or member-level outputs to permute with their members. At the input, avoid arbitrary order information as described in [Section 5.1](#51-time-and-space).

### 5.3 Known relationships

| Relationship | Possible input | What to specify |
| --- | --- | --- |
| Graph connectivity | Edge indices or adjacency structure | Direction, endpoint correspondence, and relationship type. |
| Edge attributes | Features per edge | Weight, distance, type, and units. |
| Hierarchy | Parent node, level ID, or group structure | Which levels and memberships are given? |
| Cross-modal pairing | Pairing indices or region correspondence | One-to-one, one-to-many, or unaligned cases. |
| Relative geometry | Relative coordinates, distances, angles, or transforms | Reference frame and scale. |
| Composition | Member-to-object, page-to-document, or segment-to-source mapping | Where local units belong and what they cover. |

Known relations need not be expanded into a dense matrix of pairs. A sparse edge list can represent graph connections. Coordinates and necessary transforms can preserve geometric information.

[gorishniy-et-al-revisiting-deep-learning-models-for-tabular-data]: https://arxiv.org/abs/2106.11959
[gorishniy-et-al-on-embeddings-for-numerical-features-in-tabular-deep-learning]: https://arxiv.org/abs/2203.05556
[scikit-learn-simpleimputer]: https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html
[pytorch-fully-masked-rows-in-attention]: https://docs.pytorch.org/tutorials/intermediate/transformer_building_blocks.html
[che-et-al-recurrent-neural-networks-for-multivariate-time-series-with-missing-values]: https://arxiv.org/abs/1606.01865
