# Organize observations and choose context

**Contents**

[1. Decide which observations form one input](#1-decide-which-observations-form-one-input) · [2. Define the input units and tensor axes](#2-define-the-input-units-and-tensor-axes) · [3. Choose context, sampling, and feature resolution](#3-choose-context-sampling-and-feature-resolution)

## Starting point

Identify the observations available for one prediction and the source range it needs. Establish which axes have the same meaning across samples. Keep measured values, identities and alignment where they matter. Group along an axis when its slices can be jointly encoded in a consistent way or a smaller number of units makes the needed context affordable. Check boundary coverage, output alignment and the smallest distinction the encoding must retain. When the needed observations are present, [trace whether they reach the output](information-and-relationships.md#41-trace-backward-from-the-readout).

## Scope and notation

Decide which observations the network receives together, how to organize them into tensors, what each position represents, and how to supply values, time, identities, and known relationships.

An **input unit** is one object the network receives, such as a field, subword, patch, time position, variable, object, or node. A **unit of measurement** is a physical or measurement unit such as a meter, second, or pixel.

## 1. Decide which observations form one input

### 1.1 Identify the constraints on input design

Start with three results from task analysis and output-head design.

| Given | What do you need to know? | How does it affect the input? |
| --- | --- | --- |
| Output meaning and coverage | Does the prediction concern a whole image, a region, each member, a specified field, or another entity? | Determines the granularity and position correspondence to preserve. |
| Available observations and conditions | Which fields, modalities, views, or conditions occur together? Which can be missing? | Determines input groups, required and optional inputs, and how to represent absence. |
| Existing interface | Will you use a fixed pretrained model, an existing module, or a specified input protocol? | Constrains tokenization, sampling, channels, shapes, position representations, and feature width. |

Check a fixed interface early. Its requirements may determine which units and processing steps you can use.

### 1.2 Define what one sample contains

The observations may be parts of the same object or several objects that jointly define the prediction.

| Relationship between observations | Possible organization | What to specify |
| --- | --- | --- |
| Several fields describe one object | A feature vector, field sequence, or groups of fields | Field identity, units of measurement, and missing values. |
| Several parts belong to one object | Pages, regions, segments, or component objects provide context together | Ownership, order, and extent of the parts. |
| Several modalities or views describe one object | Separate inputs, or inputs organized by known correspondences | Modality, view, pairing, and optional inputs. |
| A group of objects defines the problem | Set, candidate group, point set, or graph | Member boundaries, identities, counts, and known relationships. |
| A primary observation and a given condition define the problem | Keep a condition vector, sequence, or field alongside the primary input | Whether the condition applies globally or to one object or position. |
| The target needs surrounding information | Supply the target region and its context together | The region where predictions are required and the region that supports them. |
| Requests are independent | Define each sample separately, then batch them | The distinction between the batch axis and an object axis within a sample. |

One sample can contain several tensors, for example an image, object attributes, a text condition, and known pairing indices. They can remain separate.

Distinguish two extents.

- **Output coverage** specifies the positions or objects that need a result.
- **Input context** specifies the supporting information supplied for those results.

For example, predict the center of an image using a larger region, extract fields from one page using adjacent pages, or predict a specified node using a surrounding subgraph.

### 1.3 Check that each input is available at prediction time

For every observation, check that its definition, arrival time, and processing match the conditions at prediction. Ask the following questions.

- Is a field filled in or corrected after the outcome occurs?
- Does a time window or aggregate include data after the prediction time?
- Do training values include backfilling, cleaning, or manual corrections unavailable at inference?
- Given acquisition latency, will the input arrive in time for the prediction?

Such inputs can perform well in offline evaluation and then be missing or unusable in deployment. Exclude them when defining the sample.

## 2. Define the input units and tensor axes

### 2.1 Define the unit before writing the shape

A unit can be a field, subword, image patch, time position, variable, object, or node. The choice determines what the next module receives as one object.

Let $B$ denote batch size and $d$ the width of an encoded representation. [Section 7](input-interface.md#7-identify-who-chooses-the-encoding-width) determines who chooses $d$.

| Data | Common raw organization | Possible encoded organization | Axes and correspondence |
| --- | --- | --- | --- |
| Record with fixed fields | `[B, F]` | One vector or `[B, F, d]` | $F$ counts fields. The field axis and representation width have distinct meanings. |
| Text or code | Token identifiers (IDs) in `[B, L]` | `[B, L, d]` | $L$ counts tokens. Retain the mapping to spans of source text. |
| Image | `[B, C, H, W]` | Feature grid or `[B, N, d]` | $C$ counts channels, $H,W$ give the spatial dimensions, and $N$ can count patches. |
| Video | For example, `[B, T, C, H, W]` | Within-frame units, space-time units, or separate feature streams | $T$ counts frames. Retain frame positions and actual sampling intervals. |
| Audio | Waveform `[B, C, L]` or time-frequency representation | Waveform segments, spectral frames, or time-frequency patches | Frequency, time, and audio channels have distinct meanings. |
| Multivariate sequence | `[B, T, V]` | Time positions, variables, or segments of each variable | $T$ counts positions and $V$ counts variables. These axes serve different purposes. |
| Set or point cloud | For example, `[B, N, F]` | Members or local groups | $N$ counts members. Storage order may have no meaning for the task. |
| Graph | Node features, edge indices, and edge attributes | Node representations plus relationship structure | Preserve nodes, edges, and the graph each belongs to. |
| Multiple modalities | Several tensors with their own axes | Separate representations or the unified sequence required by an interface | Modalities can use different units and resolutions. |

Regular grids, sparse representations, separate tensors, and graphs are all valid alternatives to `[B, N, d]`.

### 2.2 The same raw shape can support different units

Consider a multivariate sequence of shape `[B, T, V]`.

| Input unit | Contents of one unit | Typical encoded shape |
| --- | --- | --- |
| One time position | Values of several variables at that position | `[B, T, d]` |
| One variable | Observations of that variable over the selected interval | `[B, V, d]` |
| One local segment of one variable | A segment from a particular variable | `[B, V, N_patch, d]` |

Each choice needs a corresponding encoding. A transpose alone cannot change what each unit represents. For example, a linear map that encodes $T$ observations of one variable as a $d$-dimensional vector fixes its input length at $T$. To support variable observation lengths, encode by segment or use an encoder whose parameters allow variable input length.

### 2.3 Specify the interface for variable lengths

| What varies? | Possible representation | What to retain |
| --- | --- | --- |
| Text or sequence length | Padding, grouping by length, or a variable-length representation | Actual length, valid positions, and truncation rule. |
| Object or member count | Padding with validity flags, or concatenated members with sample indices | Sample membership and valid member counts. |
| Nodes and edges per graph | Concatenate nodes and edges from multiple graphs | Graph membership, node-index offsets, and edge correspondence. |
| Number or length of packed segments | Concatenate content and retain segment information | Sample boundaries, segment boundaries, and original positions. |

For example, graph batching can concatenate node features and store each graph as a disconnected component. This avoids padding every graph to the same size. Retain each node's graph membership.

## 3. Choose context, sampling, and feature resolution

First choose the extent of the context. Then decide which observations to retain within it and how much of the original input each encoded unit covers.

### 3.1 Distinguish four scales

| Scale | Question | Examples |
| --- | --- | --- |
| Original observation scale | In what units and at what density was the data measured? | Image pixel dimensions, audio sample rate, sensor units. |
| Input context | How much is supplied together? | Whole image or crop, page count, sequence window, set of nodes. |
| Input sampling density | Which observations within that extent are retained? | Frame interval, point or member count, resized image dimensions. |
| Encoded feature resolution | How much original data does one unit cover? | Patch size and stride, local feature grid, audio frame hop. |

Increasing context at a fixed unit count often requires sparser sampling or greater compression. Increasing resolution at a fixed context usually increases the unit count or the amount of raw data in each unit.

Feature resolution determines each unit's coverage. Representation width $d$ determines how many dimensions describe it. Choose coverage here and resolve width in [Section 7](input-interface.md#7-identify-who-chooses-the-encoding-width).

### 3.2 Choose scales for the data at hand

| Data | Context | Sampling or selection within it | Feature resolution |
| --- | --- | --- | --- |
| Image | Whole image, target surroundings, or regions at multiple scales | Resizing, cropping, region selection | Pixel grid, patch size, feature stride. |
| Text or document | Whole text, paragraph, page, or text near a target | Truncation, structural chunks, overlapping windows | Character, subword, segment, or chunk. |
| Audio | Whole recording, fixed segment, or consecutive chunks | Resampling or cropping | Waveform window, spectral window, and frame hop. |
| Video | One frame, consecutive clip, or views of a clip | Frame sampling, spatial cropping, frame limit | Within-frame patch or space-time block. |
| Multivariate sequence | Variables and observation interval | Regular or irregular observations, denser nearby and sparser farther away | Time position, variable, or local segment. |
| Tabular or sparse record | Fields or entries that go together | Field selection, sparse-entry retention, and count limits | Full vector, field, field group, or ID–value pair. |
| Set or point cloud | Full set or local region | Uniform, spatially stratified, or another explicit sampling scheme | Member, point, or local group. |
| Graph | Whole graph, subgraph, or known neighborhood of a target | Node, edge, or neighborhood sampling | Node, edge, or local subgraph. |

Sampling here selects observations **within one sample**. Sampling training examples into minibatches belongs to training configuration. For a graph, choose the subgraph, nodes, and edges here. Later chapters determine which computations to perform on them.

When downsampling a signal or image that can contain frequencies above the new sampling limit, use a resampler with an antialiasing filter. Simply retaining every few points can introduce aliasing. Image libraries can implement resizing and antialiasing differently. Use the same implementation in training and inference.

### 3.3 Record window size, stride, and boundary handling

For a one-dimensional input of length $L$, a window of length $P$, a positive stride $S$, no padding, and $L\geq P$, the number of full windows is

$$
N=\left\lfloor\frac{L-P}{S}\right\rfloor+1.
$$

This applies to sequence patches, audio frames, and sliding text chunks. Original positions can denote time steps, waveform samples, or tokens, respectively. Record the following.

- How many original positions a window covers.
- How many original positions the window advances.
- Whether windows overlap.
- Whether to drop, pad, or retain a short final window.
- How to map encoded positions back to the original positions.

Increasing window size need not reduce the unit count in proportion. With nearly the same stride, each window mainly gains coverage.

### 3.4 Use patches to control how many units interact

When the next module uses dense global attention, the number of input units $N$ determines how many pairs can interact. For an image of height $H$ and width $W$, consider nonoverlapping square patches of side $P$. If $P$ divides both dimensions and there are no extra tokens,

$$
N=\frac{HW}{P^2}.
$$

For width $d$, a standard Transformer has both of the following costs.

- Pairwise attention includes an $O(N^2d)$ term.
- Projections and feedforward layers also include $O(Nd^2)$ terms.

When there are many original positions, giving every position a vector of the same width still leaves many interactions. A local patch encoder maps several positions to one representation. Fewer units then enter global attention, which can make its cost manageable.

| Decision | What changes? |
| --- | --- |
| Group several pixels into one patch | The patch becomes the unit of interaction in attention. |
| Map the patch values to a $d$-dimensional representation | The mapping determines how each unit represents its contents and whether it compresses them. |

If the local projection has the same input and output dimension, the dimensions alone do not require compression. Attention now acts on patches, however. It no longer computes a separate set of cross-position attention weights for each pixel inside a patch.

When choosing patch size, check the following.

- Is the number of interacting units affordable?
- Does this granularity suit the task?
- Can the local encoding retain the details the output needs?

| Design condition | Input decision to consider | What to check |
| --- | --- | --- |
| Too many raw units for affordable global interaction | Group nearby positions into patches or other local units | Calculate the unit counts and cost changes for the candidates. |
| The output depends mainly on global properties | Compare coarser units | Are the distinctions that separate classes or attributes still available? |
| The output needs small objects, boundaries, or precise locations | Retain finer units or high-resolution local input | Can the detail enter later representations? |
| A pretrained model has been selected | Start with its patch size and preprocessing conventions | Would another patch size require adaptation? |
| Required detail and the global interaction budget conflict | Ask the backbone design to change the interaction or divide it into stages | Record the conflict before increasing patch size again. |

### 3.5 Choose an adjustment that addresses the requirement

| Requirement or problem | Input adjustment to try first | Cost to record |
| --- | --- | --- |
| Small objects, narrow boundaries, or short events matter | Increase sampling density or feature resolution in the relevant region | More units or more raw data per unit. |
| Distant context matters | Expand coverage, or sample densely nearby and sparsely farther away | Distant detail and location precision may decrease. |
| Input is expensive and the target depends mainly on global properties | Compare coarser units, fewer members, or moderate downsampling | Which observations are removed or merged? |
| Local and global scales both matter | Use several scales or retain high-resolution local content | Overlapping coverage and correspondence between scales. |
| The pretrained interface is fixed | Follow its sampling, tokenization, and image processing conventions first | Would changes require adaptation? |
| Length or member count varies widely | Specify a cap, truncation, variable-length representation, or grouping by length | When does the input discard content? |
