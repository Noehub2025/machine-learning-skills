# Representations for specific inputs and outputs

Chapter VIII · [§§1–5](families.md) · §§6–11 · [§§12–16](selection.md)

## 6. Choose among established fields, frozen features, and joint representation learning

**Can the task be solved by changing the readout, or does the encoder need to preserve different information?**

### 6.1 Choose what to train from available capabilities, target data, and resources

Establish the encoder source, pretraining task and domain, input processing, and features it can export. When a suitable encoder exists but target labels or adaptation resources are limited, prioritize frozen features and a small task model. DeCAF demonstrated transfer using features from a pretrained deep network ([Donahue et al., 2014](https://proceedings.mlr.press/v32/donahue14.html)). The source, feature granularity, comparable-task results, and stability of the interface establish feasibility. Target comparisons establish which features and readouts suffice.

| Established condition | Initial scope of learning | Benefit | What to assess |
|---|---|---|---|
| Deployment supplies agreed tabular fields. | Fit a gradient-boosted decision tree (GBDT), random forest (RF), or regularized linear model to those fields. | Reuse the feature and serving pipeline. | Achievable quality and value of additional information |
| An encoder supplies appropriately detailed features and adaptation resources or target labels are limited. | Freeze the encoder and fit a conventional predictor. | Reuse prior learning, reduce new degrees of freedom, enable caching. | Information retained, readout quality, encoding and storage |
| Results or interfaces reveal a specific representation gap and suitable adaptation data exist. | Adapt the relevant representation or a limited set of modules. | Concentrate learning on an identifiable gap. | Target improvement relative to training and versioning cost |
| Content encoding and prediction must change together, with adequate supervision, pretraining, and resources. | Train the necessary encoder components and the task model jointly. | Organize features and interactions for the target. | Additional degrees of freedom and dependencies during training and updates |

A frozen deep encoder can handle the raw modality while a conventional supervised predictor learns from its outputs. Specify the family, which parameters are updated, and which features can be precomputed. Compare readouts on the same frozen features here. If the practical choice is whether to change the encoder as well, use [Chapter IX, §5.3](reuse.md#53-compare-fixed-features-with-joint-adaptation) to compare freezing and adaptation under the available supervision and budget.

### 6.2 Choose features at the granularity required by the result

An overall vector can represent global meaning or attributes. Token, region, time-step, or node features can preserve local distinctions. Multiscale and hierarchical features allow decisions at several ranges. For location, boundaries, entity relationships, and fine-grained conditions, check which information remains accessible before readout.

Start with whole-item features for a whole-item target where appropriate. Local outputs require corresponding features and supervision. A decision about multiple objects still requires their relationships and any joint inference structure. Pooling, truncation, quantization, sampling, and independent encoding change the information interface. Specify extraction layer, positions, and object organization. If conversion merges task-relevant alternatives, a larger readout will be limited by that loss. Compare finer features, a different aggregation, or upstream adaptation.

### 6.3 Connect fixed deep features to a conventional predictor

**Fix the conditions that reproduce the features.** Specify the encoder version, preprocessing, extraction layer, retained positions, and aggregation. Include source-specific text truncation, image resolution, or audio segmentation. Freezing the encoder makes feature extraction reusable independently of readout training.

**Align feature records with predictions and labels.** Match whole-item features to whole-item supervision. Preserve position or object correspondence for local supervision. Batch and store existing content. Budget encoding time for new inputs that first appear with a request. Include available numerical, categorical, or historical fields when they supply information outside the encoder.

**Prepare features for the readout.** Precomputation moves work in time. Standardization changes feature scale. Regularized linear models are sensitive to scale. Trees can often consume numerical features directly. Fit any scaling, imputation, or dimensionality reduction on training data and apply the same transformation at prediction.

**Compare readouts for a reason.** A regularized linear model tests how readily the information can be extracted. Boosted trees test whether more complex combinations help and can incorporate structured fields. Include an RF if the comparison justifies the budget. Dense latent coordinates may differ from named fields in dimension, scale, and correlation. Compare quality and full cost on the intended feature interface.

**Deliver a consistent path from raw input to prediction.** Version the encoder, preprocessing, feature definition, fitted transformation, and predictor together. A cache hit saves encoding. New content needs a new vector. Changing the encoder or extraction may invalidate stored features and the task model.

The approach concentrates limited supervision on a smaller learning problem and permits readout updates independent of the encoder. Count both storage and encoding costs, and consider which useful distinctions a fixed representation may omit.

### 6.4 Locate the part of the representation that needs to adapt

Consider adaptation when fixed features compress task-relevant differences, the target domain relies on cues absent from pretraining, or the output requires finer correspondence. Reuse earlier findings on supervision, unlabeled material, and auxiliary objectives.

Comparing readouts on identical features tests whether changing the readout merits investment. Comparing layers and retaining local features probes the information interface. Comparing encoder sources and limited adaptation probes domain or task mismatch. Adopt fixed features when they already suffice. With little target supervision, limit the scope to learn. When evidence supports adaptation, try the relevant component, parameter-efficient adaptation, or a smaller encoder. Choose the scope using label count and coverage, pretraining quality, resources, and measured benefit.

Joint learning lets the task reshape what is retained and how features interact. It adds training state, gradient paths, compute, and version dependencies. Start with the component implicated by the gap and use [Chapter IX, §12.1](adapt.md#121-match-the-scope-of-adaptation-to-the-change-required) to set the degree of adaptation. For related tasks, establish which shared regularities are useful and which distinctions must remain task-specific before selecting a sharing structure ([§12](selection.md#12-assign-tasks-to-a-single-model-a-shared-model-or-separate-models)).

### 6.5 Combine raw modalities with structured fields at the required level

Separate encoders can supply fixed features that a GBDT, regularized linear model, or RF combines with structured fields. This permits independent encoding and caching. Check by comparison whether the combination adds value.

If a field determines how a local part of the content should be interpreted, compare interaction in the encoder or fusion stage. Concatenated global vectors cannot recover local correspondence already removed. Identify which inputs always arrive together, which are richer during training, and which can be missing or late. [Chapter VII](../data/pretext.md) covers transferring what an additional modality teaches. Test deployment fusion with the information that will actually arrive.

### 6.6 Include maintenance of frozen representations

Frozen features can be precomputed, reused across tasks, and paired with different readouts. Bind each cached value to object content, encoder version, preprocessing, and extraction point. An encoder update can require refreshing vectors, retrieval indexes, predictors, or thresholds.

Account separately for encoding, storage, retrieval or reading, prediction, and refresh. Serving only a small readout, re-encoding every request, and recomputing only changed content are different proposals. Specify which work can precede a request, which work depends on it, and what each upstream update invalidates. Runtime design schedules the resulting computation.

## 7. Choose text interfaces for understanding, matching, and generation

**Does the text task require an encoder, a matching model, or a generator? What interaction, input length, and output format must it support?**

### 7.1 Start with the granularity of the output

| Required output | Interface to examine first | Selection criteria |
|---|---|---|
| Whole-item class, attribute, probability, or score | Text encoder and readout, or an existing language model with a suitable scoring interface | Retention of decisive content, score semantics, and cost |
| Token, span, or position | Encoder retaining local features, with a tagging, span, or structured output head | Token-to-text correspondence, boundaries, and overall consistency |
| Match between objects or between request and candidate | Independent encoding, late interaction, or joint encoding | Candidate count, granularity of interaction, and precomputation |
| Text, program, or sequence whose content or length must be constructed | Autoregressive decoder or encoder–decoder | How the input conditions generation, output length, format, and execution interface |
| Language response across varied instructions | Suitable instruction-following model and task interface | Coverage of instructions and domain, reusable knowledge, response consistency, and cost |

Attention provides one mechanism for relating sequence positions. A specific Transformer must still implement the required encoding, conditional interaction, or sequential output ([Vaswani et al., 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)). For understanding and scoring with fixed outputs, keep a dedicated modern encoder among the primary candidates. ModernBERT illustrates an encoder designed for long text and contemporary hardware. Choose the source for the actual language, domain, length, and readout ([Warner et al., 2025](https://aclanthology.org/2025.acl-long.127/)).

### 7.2 Establish which encodings can be reused across candidates

Record the count and length of candidates per request, when their content becomes available, how often each is reused, and the time available for pairwise scoring. These conditions determine where interaction is affordable.

| Method | When and how to use it | Benefit | Tradeoff to check |
|---|---|---|---|
| Independent encoders, often called a bi-encoder | Encode requests and candidates separately when many known candidates receive repeated queries. Compare their vectors. | Precompute candidate vectors for indexing and reuse. | Test single-vector matching and whether the two sides need different encoders or input formats. |
| Multivector late interaction | Retain several local vectors on each side when token or passage correspondence matters and candidate encodings should remain reusable. | Preserves finer matches without re-encoding the candidate. | Index size, compression, reads, and interaction cost increase. Check the task benefit. |
| Joint encoding, often called a cross-encoder | Encode each request–candidate pair when size and length permit or a preceding stage narrows the set. | Both sides can interact before readout, exposing details specific to the pair. | Each pair incurs computation. Compare the quality gain with the complete serving cost. |

Sentence-BERT and ColBERTv2 illustrate reusable sentence vectors and multivector late interaction, respectively. Sentence-BERT reported roughly 65 hours for pairwise BERT encoding to find the most similar pair among 10,000 sentences, versus about five seconds using independently encoded sentence vectors in that experiment ([Reimers and Gurevych, 2019](https://aclanthology.org/D19-1410/); [Santhanam et al., 2022](https://aclanthology.org/2022.naacl-main.272/)). Measure quality and speed with the chosen checkpoints, hardware, and candidate population.

Screen for feasibility first. A single vector may suffice. Persistent local errors favor testing finer interaction. High-quality but expensive joint encoding favors reusable encodings or joint scoring on a smaller set. [Chapter II](../formulation/candidates.md) establishes where candidates come from. This section selects the scorer for the agreed matching task.

### 7.3 Compare generative capabilities with the requirements of fixed outputs

Consider generation for new sequences, varied instructions, or a task an available language model already performs well. Check language coverage, input and output interfaces, comparable-task results, and operational conditions. For a decoder-only or encoder–decoder design, specify how the input conditions each output, required generation length, and available checkpoint.

A generator can also classify, extract, or score. Compare its existing capability with the cost of sequential decoding, parsing, and deploying a larger artifact. A direct task head or transfer to a specialist model may give a better complete solution. For a fixed class, probability, or number, identify whether the value comes from a head, a score for a specified candidate, or a parsed generated field. A verbal expression of confidence needs a separate justification before use as a probability ([§11](#11-choose-outputs-for-scores-probabilities-distributions-and-structures)). If the existing task model meets the requirements, proceed to implementation and validation. Add alternatives for a concrete gap in output, data use, or cost.

### 7.4 Check text length, tokenization, and domain coverage on actual requests

Inspect language, terminology, symbols, mixed formats, and length distribution. Tokenization changes sequence length and access to fine detail. Truncation determines which evidence enters. Chunking and hierarchical encoding change the relationships that cross passage boundaries. Retain correspondence between model positions and source text where exact strings, positions, or boundaries matter.

A nominal context limit establishes capacity. The model must also use evidence reliably at that length on the intended hardware. For cross-passage decisions, compare long context, hierarchical encoding, or selective interactions between chunks. Shorter reusable features may suffice for local evidence. Compare general, domain-specific, and larger language models using their coverage, available supervision, and operational cost. [Chapters VII](../data/pretext.md) and [IX](reuse.md) cover transfer and adaptation.

### 7.5 Use the pattern of text errors to choose a revision

Similar global meanings but persistent mistakes on local qualifications warrant checking feature granularity and interaction. Evidence consistently lost to truncation warrants changing input length or organization. A generator spending much of its runtime producing a fixed format warrants a direct readout comparison. Domain-specific cues present in the input but poorly represented warrant a different source or targeted adaptation. Support the diagnosis with input inspection and credible comparisons. Where only training or output implementation remains, move to specialist modeling.

## 8. Choose representations and outputs for vision, audio, video, and multimodal inputs

**What spatial, temporal, or cross-modal evidence must survive encoding, and what component will produce the required output?**

### 8.1 Choose the visual encoder by spatial scale and information flow

Determine whether predictions are global or local, how large the annotated objects and regions are, how resolution and aspect ratio vary, and which global, local, or multiscale features a checkpoint supplies. For precise locations, check the spatial detail retained after resizing, downsampling, and patching.

Modern convolutions share computation across local neighborhoods. Hierarchies expose information at several scales. Patch attention offers other combinations of local and global access. ConvNeXt, the Vision Transformer (ViT), and Swin illustrate these choices ([Liu et al., 2022](https://arxiv.org/abs/2201.03545); [Dosovitskiy et al., 2021](https://arxiv.org/abs/2010.11929); [Liu et al., 2021](https://arxiv.org/abs/2103.14030)). Choose a feasible pretrained encoder that serves the output and relationship requirements. Use task evidence to hypothesize the required reach, then check it with feature diagnostics and model comparisons. Stacked convolutions can cover large regions and attention can be restricted to local windows.

Even within a family, checkpoints, training coverage, resolution, and implementation affect results. Compare the detail gained at higher resolution with the cost of tokens, feature maps, and downstream computation.

### 8.2 Specify the visual backbone and the complete output interface

| Need | Candidate interface | Benefit | Conditions and costs |
|---|---|---|---|
| Whole-image attribute or general local features | Visual encoder with global, local, or multiscale readout | Reusable across tasks | Readout, required detail, input domain, and encoding cost |
| Locations and classes of multiple objects | Complete detector, or backbone and detection head | Object-level outputs match the prediction unit. | Object count and scale, matching and class supervision, postprocessing or set output |
| Pixels, regions, keypoints, or a continuous field | Spatial encoder and dense output structure | Position correspondence and local relationships | Decoder resolution, boundaries, small objects, and spatial consistency |
| Shared image–language semantics | Aligned image and text encoders | Match or connect descriptions across modalities. | Language coverage, semantic granularity, and sufficient local detail |
| Segmentation of a prompted object | Promptable segmentation model | Converts point, box, or mask prompts into object masks. | Source of prompts, object discovery, class assignment, and state costs for video |
| Instruction-based multimodal understanding and responses | Multimodal encoder with language generation | One interface supports varied instructions and responses. | Visual compression, accuracy, format, and end-to-end cost |

DETR uses object queries and a set-valued output for detection. The full detector localizes, classifies, and organizes object predictions, while its visual backbone supplies features ([Carion et al., 2020](https://arxiv.org/abs/2005.12872)). Check whether a complete pretrained task model natively emits the required result. When using a general encoder, include the task head and the supervision needed to train it.

### 8.3 Choose pretrained visual capabilities by their actual interfaces

DINOv3 supplies global and dense visual features, SigLIP 2 supplies aligned image and text features, and SAM 2 supplies promptable image and video segmentation ([Siméoni et al., 2025](https://arxiv.org/abs/2508.10104); [Tschannen et al., 2025](https://arxiv.org/abs/2502.14786); [Ravi et al., 2025](https://arxiv.org/abs/2408.00714)). These capabilities can serve different components in one solution.

For DINO-style features, specify the extraction granularity and readout. For image–text alignment, establish whether descriptions express the required distinctions. For segmentation, identify the person, rule, or model that supplies the prompt. Automatic discovery and classification require explicit components if the segmenter provides neither. Compare pretraining benefits with domain mismatch, downstream interfaces, computation, and maintenance on the intended inputs.

### 8.4 Choose an audio model for the acoustic evidence that must survive

If only linguistic content matters, consider a suitable speech transcription or translation model. If prosody, speaker identity, background sounds, event intervals, or timing matters, keep corresponding acoustic features, possibly alongside text.

Whisper provides speech-to-text capabilities. Wav2vec 2.0 learns speech features for downstream supervised tasks ([Radford et al., 2023](https://proceedings.mlr.press/v202/radford23a.html); [Baevski et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/92d1e1eb1cd6f9fba3227870bb6d7f07-Abstract.html)). Match the source and readout to linguistic, speaker, or event information. General sound events, music, and other sources need coverage in their own input domain. Check sample rate, channels, frequency band, shortest event, noise, and language. Transcripts, frame labels, event boundaries, and speaker representations require different output granularity.

A real-time model must support permitted lookahead, chunk size, persistent state, and incremental output. A recurrent neural network transducer supports variable-length input and output without a prescribed alignment ([Graves, 2012](https://arxiv.org/abs/1211.3711)). A streaming instance additionally requires an encoder with suitable visibility and an acceptable measured output delay. Compare streaming checkpoints or bounded lookahead when offline quality does not translate into viable serving. Retain an audio branch if transcription discards decisive acoustic evidence.

### 8.5 Choose a video model by temporal evidence and output responsibility

Determine whether the result describes a frame, clip, interval, or object across frames, and whether order, boundaries, or identity continuity matter. Match labels and observation granularity to that responsibility. Record visible duration, frame spacing, shortest relevant event, update frequency, and allowed delay.

For a clip-level attribute and a suitable frame encoder, compare frame features plus temporal aggregation as a lower-cost candidate. For motion, order, event intervals, or cross-frame correspondence, prioritize interfaces that preserve those distinctions. Tracking additionally requires object state, memory, and incremental updates. Use task evidence to determine how far frame features suffice.

Sparse sampling and global aggregation reduce cost but alter the observable process. If events or boundaries fall below the sampling resolution, revise sampling or representation first. If better frame features leave ordering errors, investigate temporal interaction. V-JEPA 2 provides video representations. Its action-conditioned variant learns an additional model for planning ([Assran et al., 2025](https://arxiv.org/abs/2506.09985)). Recognition or localization needs temporal features and a task head. Video generation requires a suitable conditional decoder. Planning requires action inputs, an outcome representation, and an identifiable range of consequences. Match the actual interface to the solver.

### 8.6 Choose multimodal fusion by required interaction and availability

Record which modalities arrive in deployment, when they arrive or update, whether they can be paired by object, and whether alignment is known at item, region, time, or entity level. Check available encoders, paired supervision, and missing inputs.

When encoders can run independently and object-level pairing suffices, begin by combining fixed features or predictions. This enables reuse and independent updates. When the task requires fine correspondence or local evidence must be interpreted jointly before readout, compare cross-attention or another joint representation. A multimodal foundation model is a candidate if it supports the actual modalities, outputs, and operating conditions. LLaVA connects a visual encoder to a language model for instruction-following multimodal responses ([Liu et al., 2023](https://arxiv.org/abs/2304.08485)). Check language, domain, and output quality on target data.

Specify pairing, always-available inputs, how missing or degraded inputs are represented, and the effect of different update frequencies. Learning a new cross-modal correspondence typically needs pairs and evidence for alignment. Reusing an existing fusion model instead requires transfer evidence, adaptation data, and compute. Look for gains on decisions that actually require interaction. Use [Chapter VII](../data/pretext.md) for modalities richer at training time. Choose the deployed encoders, fusion, and head for what can be observed at prediction.

## 9. Choose how a temporal model represents history and updates predictions

**What history must the model retain, which variables can interact, and what work must be repeated when new observations arrive?**

### 9.1 Establish how history reaches the learner

For lagged fields, summary statistics, and available exogenous variables, start with boosted trees on those fields. If raw sequences are available and order, elapsed time, or sequential outputs matter, prioritize a sequence model. Compare the two if it remains unclear what aggregation loses.

Distinguish observation index from actual time, past targets from past covariates, and covariates genuinely known in the future from future quantities still unknown. Preserve relevant missingness, timing, and scale in the input. Respect the previously established prediction-time boundary. Consider a simple forecasting baseline when only a few short series are available or when the trend has an established form. If a reliable forecasting formula already exists, evaluate it for direct reuse ([Chapter IX](reuse.md)). Choose a learned structure for the work that remains.

### 9.2 Choose the sequence model by historical interactions and operating conditions

Record accessible history, update frequency, permitted state, latency, and memory. Use any required temporal range as a constraint. Which parts of the available history add value remains a question for comparison.

| Approach | When to consider it | Benefit | Design condition or cost |
|---|---|---|---|
| Temporal convolution, multiscale, or hierarchical network | The system can read historical windows in batches and share local computation at known resolutions. | Explicit timescales and batched computation | Relate receptive field and compression to actual lengths. Test use of the required history. |
| Recurrent or state-space model | Data arrive continually and repeated encoding of history is expensive. | Update a carried state from new observations. | The state compresses history. Capacity and update dynamics must retain important long-range cues. |
| Attention or a patch-based sequence model | The historical window is accessible, position-specific interactions matter, and compute permits. | Access positions in the retained context according to current content. | Length, resolution, attention pattern, and caching affect cost. Compare reach with task benefit. |
| Hybrid state, local, and attention mechanisms | Inexpensive updates and direct access to selected details are both needed, or a single approach shows a corresponding limit. | Allocate computation differently to different kinds of history. | Higher operational complexity. Assess what each added component costs and contributes. |

Mamba's selective state-space update illustrates finite-state processing of a long sequence ([Gu and Dao, 2024](https://arxiv.org/abs/2312.00752)). Assess computational cost, information retained in the state, and efficiency on the target device. Parallel training, caching, and incremental inference are distinct capabilities. Require a streaming implementation to demonstrate how it updates on new observations.

### 9.3 Match temporal resolution to the evidence

Patching, downsampling, and multiscale aggregation can shorten a sequence and change the representation of brief events. When sparse events, transients, or fine order drive predictions, retain enough temporal resolution or compare a combination of coarse and fine paths.

For irregular observations and asynchronous variables, represent time, missingness, and source where required. Either align observations to a suitable grid or choose a model that accepts intervals or an event sequence. Verify that the conversion retains the necessary distinctions and can be repeated in deployment. In long histories, identify which observations need direct interaction and which can be compressed into state or statistics. Compare longer context against both actual historical use and cost.

### 9.4 Distinguish parameter sharing from interaction between variables

One model fitted across series can share temporal regularities. Whether a prediction for one series can use values from another depends on the input and computation. Channel-independent PatchTST shares embedding and Transformer parameters across channels. With patch length 16 and stride 8, a history of 512 observations produces about 64 tokens per channel, depending on end padding. Fewer tokens reduce attention cost ([Nie et al., 2023](https://arxiv.org/abs/2211.14730)).

Contemporaneous or lagged cross-variable and cross-object relationships require actual interaction, such as variable mixing, group attention, or graph edges. Define group membership, simultaneous availability at prediction, and how the relationship transfers to new groups. Sharing exploits repeated patterns. Interaction exploits other observations available for this prediction. Either or both may be justified.

### 9.5 Choose the output structure for the forecast horizon

A direct model can emit all requested horizon-specific statistics at once. A recursive model uses a conditional factorization to extend the forecast and feeds earlier predictions into subsequent steps. Check available future covariates, supported horizons, cross-time consistency, and whether the user needs point values, marginal quantiles, or coherent trajectories. Match the states seen in training and use as developed in [Chapters V](../data/supervision.md) and [VI](../data/allocation.md).

A path-dependent event, the distribution or quantile of a total, or tail risk across times generally requires joint variation. The expected total is the sum of marginal expectations when they exist. Separate marginal risk quantities may also suffice for a decision that uses them separately. [Section 11](#11-choose-outputs-for-scores-probabilities-distributions-and-structures) develops the corresponding probability interfaces.

### 9.6 Compare suitable pretrained forecasting models

TimesFM illustrates a pretrained patch-based decoder for forecasting. Chronos-2 supports multivariate and covariate-informed forecasting and can use related series as context ([Das et al., 2024](https://proceedings.mlr.press/v235/das24c.html); [Ansari et al., 2025](https://arxiv.org/abs/2510.15821)). [Chapter IX, §4.4](reuse.md#44-consider-multimodal-tabular-and-time-series-models) addresses direct invocation. Here compare the family with a task-specific temporal model.

Verify supported variables, past and future covariates, static information, sampling frequencies, context length, forecast horizon, missingness, and outputs for the actual version. Compare a compatible checkpoint directly. Add a specialized candidate for dynamics or output requirements it cannot serve.

Joint conditioning on inputs, joint output distributions, and incremental execution are separate capabilities. The 2026 Chronos-2 manuscript describes marginal quantiles by time and variable, and a full forward pass at each new forecast origin. Coherent joint trajectories need a further mechanism ([Ansari et al., 2026](https://arxiv.org/abs/2610.41956)). These distinctions matter for scenario generation and frequent low-latency forecasting. Even without task-specific fitting, account for input processing, context, prediction, and update costs.

### 9.7 Let error patterns and operating measurements direct revision

Brief events missed after coarse sampling favor a finer representation. A long input that fails to convey decisive history warrants checking interaction range and state capacity. Good univariate forecasts with persistent cross-variable errors warrant testing explicit interaction. Adequate quality with excessive repeated computation favors recursion, reusable state, or a justified hybrid.

Use diagnostics and credible validation to determine which proposed cause holds and whether revision helps. Reopen an earlier chapter when visibility or the learning target changes. Send architectural configuration to the modeling method.

## 10. Select inductive biases for sets, hierarchies, graphs, and geometry

**How can the model exploit established relationships and transformation laws while preserving distinctions the task requires?**

### 10.1 Choose the aggregation for a set

If enumeration order does not affect a group result, consider a shared element encoder and symmetric aggregation. Deep Sets studies functions of the form $f(X)=\rho\big(\sum_{x\in X}\phi(x)\big)$, which are invariant to permutations ([Zaheer et al., 2017](https://proceedings.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html)).

Choose aggregation for the needed counts, multiplicity, totals, extremes, or distributional information. A mean alone cannot distinguish a collection from uniformly repeating all its members. A coordinatewise maximum retains extreme responses but loses multiplicity. Explain which distinctions reach the readout when aggregations are used individually or together. For a prediction per element, use an interface whose outputs permute with the inputs. Compare set attention, a relational module, or a graph if independent encoding and aggregation cannot adequately express the necessary conditional relationships.

### 10.2 Choose the direction of information flow in a hierarchy

For groups, trees, and multilevel structures, aggregate children into parents, condition children on parents, or allow selected interactions among peers. Choose according to the need for local, global, or cross-branch information. Shared local encoders exploit repeated structure. Hierarchical aggregation reduces the number of objects processed together. More directions of interaction add information, computation, and update dependencies. Irregular or extensive cross-level links may favor a graph network.

If outputs must sum, nest, or satisfy another constraint, specify a suitable parameterization or deterministic calculation as well. A hierarchical input alone does not enforce output consistency.

### 10.3 Choose graph computation by the evidence for edges and the required reach

Reuse the nodes, edge sources, directions, types, times, and visibility established by [Chapter III](../formulation/joint.md) and data audit. Identify whether outputs refer to nodes, edges, or graphs. When the required neighborhoods exist at deployment, consider a message-passing neural network (MPNN), which combines local message updates with task-specific readout ([Gilmer et al., 2017](https://proceedings.mlr.press/v70/gilmer17a.html)).

Compare relational computation with prediction from attributes alone. Set propagation range from task requirements or an observed limitation. Long-range or whole-graph dependence can justify a graph Transformer with positional or structural encoding, or local messages combined with global attention. GraphGPS illustrates the latter approach ([Rampášek et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/5d4834a159f1547b267a05a4e2b7cf5e-Abstract-Conference.html)).

Account for node and edge counts, neighborhood reads, edge updates, encoding precomputation, and the actual attention operator. Linear-complexity GraphGPS configurations rely on suitable local and global operators and their scaling assumptions. Full standard attention incurs its actual pairwise cost. A fixed graph, a new node, and an unseen graph expose different identities and neighborhoods. Where new nodes lack edges, specify a path using available attributes. If edges mainly introduce noise, expense, or unavailable information, compare direct features, revised edges, or more restricted interaction.

### 10.4 Match invariance or equivariance to legitimate transformations

For a rotation $R$ and translation $t$, a scalar required to remain unchanged obeys $f(Rx+t)=f(x)$. A point coordinate required to move with the input obeys $f(Rx+t)=Rf(x)+t$. A free vector, by contrast, rotates without acquiring the translation. Equivariant graph neural networks (EGNNs) implement relationships under rotations, translations, reflections, and permutations ([Satorras et al., 2021](https://proceedings.mlr.press/v139/satorras21a.html)).

Specify whether the output is a scalar, vector, coordinate, or field, and which transformations should preserve or transform it. Chirality, an external direction, boundaries, or an applied field may rule out some symmetries or require transforming additional inputs. A valid constraint can reduce the variation the model must learn. An invalid one eliminates distinctions even unlimited data cannot restore. Symmetry, conservation, boundary conditions, and long-term stability each need a mechanism that supports the particular property.

### 10.5 Choose field and operator models for the functions and grids involved

On a regular grid, compare convolutions, multiscale networks, and grid attention. For irregular points or meshes, consider point, graph, or geometric models. A neural operator is a specialized candidate when learning a mapping between families of input and output functions.

The Fourier neural operator (FNO) learns field mappings using operations in the Fourier domain ([Li et al., 2021](https://arxiv.org/abs/2010.08895)). Establish the supported geometries, boundary conditions, grids, resolutions, and parameter ranges. Obtain evidence for transfer across resolutions separately from evidence for generalization across physical conditions. An operator can learn a complete mapping, an unknown quantity, an approximation, or a correction. [Chapter IX](reuse.md) determines what to reuse from an equation or solver.

### 10.6 Use the least costly structure that preserves the necessary relations

Identify the relation used, the property preserved, the objects that must appear together, and whether the input is available under real operating conditions. Independent encoding, symmetric aggregation, local messages, hierarchies, and global attention expose different information at different costs. Include confirmed necessary relationships. Judge additional interactions by quality and expense. If the model falls short, distinguish absent edges, insufficient propagation, compressed representations, and inadequate data support before changing the architecture. [Chapter III](../formulation/joint.md) establishes the problem's structure. This section selects a model that implements it.

## 11. Choose outputs for scores, probabilities, distributions, and structures

**Can the model and its training interface express the intended quantity and support the operations the downstream task actually performs?**

### 11.1 Check the meaning of each output against framework capabilities

One backbone can support different tasks through different heads. For tabular data, check native objectives first. For complex modalities, check compatible encoders and output structures before introducing a specialist model.

| Quantity to learn | Candidate interface | Selection criteria |
|---|---|---|
| Mean, median, quantile, or another point functional | Established regression objective or a neural regression head | Statistical meaning, support, tail evidence, and necessary constraints |
| Probabilities for mutually exclusive classes or marginal probabilities for multiple labels | Classifier or probability head | Class relationships, label visibility, dimension, and need for joint probability |
| Within-group rankings and match scores | Native ranking objective or an encoder and scoring head | Groups, relevance evidence, interaction granularity, and candidate count |
| Nonnegative quantity or count | Count or positive-response objective or distribution head | Meaning of the returned value, mass at zero, dispersion, and tails |
| Complete conditional distribution | Distributional boosting, neural distributional parameters, mixture, or generative model | Required density, cumulative probability, quantile, or sampling operation, supported shape, and cost |
| Event time and competing events | Survival objective or dedicated neural survival model | Censoring interface, time representation, assumptions, and quantity returned |
| Multivariate values, multiple times, or complete paths | Separate or shared outputs, with a joint distribution or generator when needed | Marginal statistics versus dependence, dimension, and conditioning inputs |
| Actions, structured answers, or constrained results | Policy head, structural score, conditional generator, or constrained output | Feasible space, dependencies, solver, and properties required on every result |

For example, XGBoost's Poisson objective returns a conditional mean. Its Cox output is on the hazard-ratio scale. Quantile and ranking objectives have other interpretations ([XGBoost Developers, 2026b](https://xgboost.readthedocs.io/en/stable/parameter.html)). Check which labels, groups, weights, censoring intervals, and task-availability indicators the fitting interface accepts. Evaluating a metric, optimizing an objective, and optimizing it on a particular device are separate capabilities. CatBoost documents optimization and accelerator support separately ([CatBoost Developers, 2026b](https://catboost.ai/docs/en/concepts/loss-functions-regression)).

### 11.2 Choose point estimates, quantiles, or a distribution from downstream use

A direct estimate can suffice if downstream decisions use one statistic. Consider a conditional distribution when they need several risk quantities, tail probabilities, samples, or decisions under different losses. Establish continuity or discreteness, support, an atom at zero, bounds, censoring, and truncation. Determine whether the consumer needs a density, cumulative probability, quantiles, or samples. Use these requirements to screen families, then check assumptions about shape, tails, and dispersion against observations and mechanism.

A distributional head can return location, scale, and other parameters. Let relevant parameters depend on the inputs when spread and mean must respond differently. Use a family that admits positive mass at zero when that outcome is distinct. Compare suitable count models, mixtures, or flexible generators for overdispersion, multiple modes, or complex tails. NGBoost fits conditional distribution parameters by boosting. Choose its family and scoring rule for the desired shape, tail quality, and computational operations ([Duan et al., 2020](https://proceedings.mlr.press/v119/duan20a.html)).

For quantile $\tau$, the pinball loss is $\rho_\tau(u)=\max\big(\tau u,(\tau-1)u\big)$ for $u=y-\hat q_\tau$. Separately fitted quantiles may cross. Rearrangement after prediction or a parameterization that accumulates nonnegative increments can enforce order. Direct quantiles serve selected risk levels. Parametric distributions connect more operations compactly while restricting shape. Choose for the evidence and operations needed.

### 11.3 Distinguish multiple predictions from a joint probability law

Separate models or several outputs on a shared backbone can provide marginal statistics. A probability of simultaneous events, a quantile of a total, joint tail risk, or coherent sample paths also requires dependence information. Options include conditional factorization, a suitable covariance or correlation model, shared latent variables, an explicit dependence model, or a joint generator. Each adds assumptions, data requirements, parameters, or sampling costs.

DeepAR uses a shared autoregressive network and a likelihood to generate temporal paths conditionally. Sharing parameters *across* series does not by itself define joint samples across those series ([Salinas et al., 2020](https://doi.org/10.1016/j.ijforecast.2019.07.001)). Vector leaves, multiple heads, and shared predictors can offer computational advantages. Specify which inputs interact, which parameters are shared, and which output random variables have modeled dependence.

### 11.4 Match event-time observations to the survival interface

Use [Chapter V](../data/supervision.md)'s event definition, follow-up cutoff, and censoring intervals. A tree framework with a Cox or accelerated failure time (AFT) objective can be a starting point. Verify the assumptions, accepted observations, and returned quantities for the implementation.

In a proportional hazards model $h(t\mid x)=h_0(t)\exp f(x)$, a fitted risk predictor can return $\exp f(x)$. A survival curve also requires the baseline cumulative hazard. An AFT model has $\log T=f(x)+\sigma\varepsilon$. A normal, logistic, or extreme-value error distribution implies a different distribution of event times. Distinguish ranking risk, estimating relative hazards, returning a survival curve, and estimating cumulative incidence.

A dedicated model may be useful for joint prediction of event type and time or when a standard survival interface cannot express the target. DeepHit models competing events and time on a finite discrete horizon. The original formulation assumes completely random right censoring ([Lee et al., 2018](https://doi.org/10.1609/aaai.v32i1.11842)). Check these assumptions against the observation process. Reuse established objectives when they already support the evidence and operations.

### 11.5 Select a generative model by the required sampling and probability operations

Identify whether the output is a discrete sequence, a continuous high-dimensional object, a conditional trajectory, or a multimodal numerical distribution. Establish whether the consumer needs step probabilities, an overall density, samples, or candidates for verification. The condition encoder and the generation mechanism can be chosen separately.

| Approach | When it fits | Benefit | Conditions and costs |
|---|---|---|---|
| Autoregressive generation | A meaningful order or conditional factorization is available. | Expresses dependence on previous outputs. Evaluable step probabilities or densities yield the joint probability or density by multiplication. | Serial decoding cost grows with length, and earlier predictions affect later ones. |
| Latent variable and decoder, including a variational autoencoder (VAE) | A compact latent space, conditional sampling, or shared latent causes of different outcomes are useful. | Organizes variation and can provide a direct sampling path. | Prior, decoder, and approximate inference must fit. The marginal likelihood often requires a bound or estimate. |
| Invertible normalizing flow | Continuous outputs require both sampling and an evaluable density. | Computes density by change of variables for the chosen transforms. | Invertibility, dimensionality, and tractable Jacobian determinants restrict design. |
| Diffusion or flow matching | Conditional sample quality for a complex continuous distribution is important. | Iterative denoising or a learned velocity field can express complex generation. | Steps, solver error, conditioning cost, and output granularity affect delivery. |
| Adversarial generation | Samples are the deliverable and a suitable generator or established implementation supports the output and conditions. | May provide a short sampling path. | Check actual coverage, quality, and latency. Adversarial training needs specific diagnostics, and evaluating density requires a separate interface. |

The VAE, Real NVP, and generative adversarial network (GAN) illustrate approximate latent inference, invertible density transformations, and adversarial generation ([Kingma and Welling, 2014](https://arxiv.org/abs/1312.6114); [Dinh et al., 2017](https://arxiv.org/abs/1605.08803); [Goodfellow et al., 2014](https://proceedings.neurips.cc/paper/2014/hash/f033ed80deb0234979a61f95710dbe25-Abstract.html)). Diffusion and flow matching offer different approaches to continuous generation ([Ho et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html); [Lipman et al., 2023](https://arxiv.org/abs/2210.02747)). Flow matching trains a velocity field. Density evaluation and sample cost depend on the resulting continuous flow, solver, and implementation. Distinguish these operations from those of a discrete sequence of invertible flow layers.

Latent diffusion moves the generative process into an encoded space to reduce high-dimensional computation. Check what detail the encoder and decoder preserve before choosing that tradeoff ([Rombach et al., 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.html)). Generators can also propose actions, trajectories, or candidate answers. Use the established solution space and supervision, and give subsequent search, verification, and repair their own roles.

### 11.6 Match reliability requirements to distinct model capabilities

Use a distributional output for outcome variation conditional on available information. To probe variation due to limited learning evidence, consider ensembles, Bayesian approximations, or another suitable method. Deep ensembles estimate predictive uncertainty from multiple fitted models at additional training and serving cost ([Lakshminarayanan et al., 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html)).

A normalized output, calibrated probabilities, and prediction interval coverage have different requirements. Calibration concerns the relation between predicted probabilities and observed frequencies ([Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html)). In split conformalized quantile regression (CQR), use fitted lower and upper quantiles and a separate calibration set of size $n$. Compute $E_i=\max\big(\hat q_{\mathrm{lo}}(x_i)-y_i,\;y_i-\hat q_{\mathrm{hi}}(x_i)\big)$. Take $Q$ at rank $\lceil(1-\alpha)(n+1)\rceil$ in the sorted scores, using $+\infty$ if the rank exceeds $n$. Return $[\hat q_{\mathrm{lo}}(x)-Q,\;\hat q_{\mathrm{hi}}(x)+Q]$. Exchangeability gives finite-sample marginal coverage of at least $1-\alpha$ across test cases. Coverage at each individual $x$ would require further conditions ([Romano et al., 2019](https://proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html)).

Reserve the output and data interfaces needed to assess the particular reliability claim. Establish what is wrong with an existing probability head before deciding to change the head or the backbone.

### 11.7 Enforce hard properties with mechanisms that guarantee them

Positivity, normalized probabilities, legal classes, monotonicity, allowed interactions, and structural consistency may require parameterization, native constraints, masks, projections, or a solver. Specify the input range, outputs, and stages across which the property must hold. Identify the functions excluded and whether export, quantization, and postprocessing preserve the guarantee. A training penalty can encourage average behavior. A per-result requirement needs enforcement throughout the relevant path.

Verify the full combination of objective, categorical inputs, multiple outputs, constraints, processor or accelerator, and export format. Individually supported features can be incompatible in combination, changing the choice within a family.

### 11.8 Choose a model for the particular role of policy, value, or structural score

For a learned policy, state representation and action output must fit visible information, discrete or continuous actions, admissible range, and necessary diversity. Several acceptable actions may warrant conditional distributions or a generator. A deterministic decision can use a direct readout.

For action values, local costs, or structural scores, select a scorer that can read the state and candidates and retain their relationships. For large action sets, combinatorial structures, or constrained outputs, specify how the solver will use the score. A learned environment or transition model instead receives conditions and predicts consequences over the agreed horizon and observation boundary. Earlier target and supervision decisions establish the basis for supervised, imitation, preference, or interaction learning. Specify each role and its output before deciding on shared computation ([§12](selection.md#12-assign-tasks-to-a-single-model-a-shared-model-or-separate-models)).
