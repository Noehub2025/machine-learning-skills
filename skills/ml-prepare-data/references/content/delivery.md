# Supply content features at the prediction unit

Chapter VIII · [§§1–2](units.md) · [§§3–4](extraction.md) · [§§5–6](alignment.md) · §7 · [Sources](#references)

## 7. Deliver features at the prediction unit and use them in conventional models

### 7.1 Assign each model input to the correct prediction example

Start from the prediction requests identified by their request keys. Construct the required examples and assign source items, segments, and derived values to the appropriate examples. Where one request has multiple required outputs, retain their result keys. For each feature group, maintain a trace to source versions, the role of each source, the region actually used, processing configuration, and final assignment. If a feature depends on another input, a query condition, or the region that this request may read, retain those conditions as well. Source identifiers support traceability. Decide separately whether they may serve as predictors. See Chapter II, §§[2](../examples/requests.md#2-map-prediction-requests-to-examples-and-required-outputs) and [4](../examples/identity.md#4-link-records-across-sources-and-retain-uncertain-matches), [5](../examples/instances.md#5-construct-derived-instances-and-preserve-their-correspondence), [6](../examples/labels.md#6-determine-which-outputs-each-label-can-describe) for example construction, supplied links, and label scope.

| Relationship between source items and predictions | How to form inputs |
|---|---|
| One source item produces multiple local outputs | For a whole-item prediction, combine local outputs into item-level features. For predictions at local positions, retain the source identifier and position key and link labels at the units they actually cover |
| Several source items serve one prediction | Assign fixed roles to their respective feature positions. For a variable number of items in one role, decide whether time, position, or content establishes an order. Aggregate with equal weight per item, by valid extent, or with other weights suited to the target |
| One source item serves multiple predictions | Share a request-independent representation only if the permitted versions, regions, context, and processing rules agree. Compute query-dependent filtering, matching, and pooling separately |
| A pair of source items is the target | Retain both identifiers, roles, shared coverage, and paired features. For directional tasks, keep order and signed differences. If swapping the sides should preserve the result, use symmetric combinations or specify how to combine both directions |

If several sources each have multiple segments, joining their segment tables directly by request key pairs every segment on one side with every segment on the other. When only overall attributes matter, first aggregate each source to the prediction unit, then join. When local comparison matters, compute joint quantities over admissible correspondences first, then aggregate to the prediction unit. Let every segment pair contribute separately only if the objective explicitly requires all combinations.

A label for a source item usually describes the whole item. Copying it to every segment adds the assumption that each segment has that label. It also gives items split into more chunks more appearances in training. Without evidence for local labels, first try combining inputs at the level to which the label applies. To retain a set of segments, consider multiple instance learning with supervision only at the set level (Ilse et al., 2018). Equal total training weight per source item cannot correct invalid local labels.

If deployment concerns new source items or new subjects, separate training from evaluation by the relevant source unit. Overlapping segments of the same source item cannot represent independent new examples. For future records of the same entity, reconstruct availability by time and check whether adjacent examples share content that should have been withheld until later. In activity recognition, apparent gains from overlapping windows varied substantially with whether evaluation held subjects apart (Dehghani et al., 2019).

### 7.2 Define distinct outputs for missing content, truncation, and rejected matches

**Keep the request key and determine which features remain defined.** When one side is unavailable, independent features on the other side can still be computed. Only quantities that depend on missing content require an unavailable state, a definition over a partial region, or a fallback.

| Actual state | Supported output | Unsupported inference |
|---|---|---|
| Source item absent, access denied, or decoding failed | Keep available sources and the relevant state. Content features from this source are missing | The item is empty or a pattern is absent |
| Source readable but local recognition or layout assignment unreliable | Preserve original region, cause for concern, and remaining reliable fields. Mark affected values uncertain or missing | Successful decoding establishes field reliability |
| Explicit negation in the source or adequate evidence of no mention | Record explicit negation and absence of mention separately, with supporting evidence or search extent | No mention is equivalent to negation |
| Model found no evidence, refused, stopped mid-output, or produced an unparseable result | Record each actual state. Leave unresolved fields missing and switch to a backup extractor if needed | The source omits the information or the field equals zero |
| Item confirmed empty or complete item has no eligible start | Relevant length or number of opportunities is zero. Occurrence count is zero where defined. A rate per opportunity is undefined | A meaningful average local vector comparable with other items |
| Item exists but processing covered only part of it | Return results for the processed region, coverage, and reason for incomplete processing. Keep confirmed hits | The mean for the observed portion represents the whole item, or a failed search establishes absence throughout |
| Comparable units exist but no match qualifies | Return zero matches and coverage for each side where defined. Match locations and conditional means are missing | An actual pair has zero distance |
| Mandatory matches, order, or minimum coverage cannot be jointly satisfied | Record infeasibility. If a predefined relaxation rule applies, report the conditions actually used separately | The optimization succeeded and rejected every candidate |
| Vector available but its direction is undefined or scores are incomparable | Retain meaningful lengths, explicit quantities, and reasons. Disable comparisons requiring direction or a shared space | The contents are identical, orthogonal, or unrelated |

If a downstream model needs fixed-length inputs, use imputation values determined within the eligible training data together with availability states, or switch to a backup model relying only on available sources. A numerical input requirement gives no basis for interpreting a missing vector as a genuine zero vector. Fallbacks must cover the combinations of unavailable sources that can arise in deployment. Missingness states are useful as predictors only where they are known at prediction time and their interpretation under the collection process remains dependable. Performance of multimodal models with missing inputs varies with the task and combination method (Ma et al., 2022). See Chapter III, §§[2](../observations/quality.md#2-apply-shared-rules-according-to-how-inputs-are-produced-and-used), [3](../observations/fallback.md#3-verify-prediction-coverage-and-decide-when-to-fall-back) for usable states and fallback coverage.

### 7.3 Combine features according to the learner

**Content features alone.** For large sparse collections of terms or local pattern counts, start with a regularized linear classifier or regressor that supports sparse inputs. For frozen dense vectors, a regularized linear model tests whether a weighted combination of coordinates can recover the necessary information. Where similar content should lead to similar outcomes and distance has a clear meaning, consider nearest neighbors or distance-based kernels. For thresholds, piecewise relationships, or combinations of a few explicit quantities, consider supplying those quantities to a tree model.

**Concatenation with tabular features.** Join request-wide attributes by request key and output-specific attributes by result key ([§5.1](alignment.md#51-establish-the-purpose-of-a-correspondence)). Check that each output has the intended matches. Fix source roles, column order, and dimensions. Keep sparse blocks sparse so that a few dense fields do not force the entire high-dimensional matrix into dense storage. If the model needs scaling, decide separately on unit conversions by tabular column, normalization of vector lengths by row, and the relative weight of each feature group.

For inputs compared by Euclidean distance, let $z$ be the content vector and $t$ the tabular vector. Multiply them by positive coefficients $\alpha,\beta$, respectively, before concatenating. The squared distance between two examples is

$$
d^2=\alpha^2\lVert z_1-z_2\rVert_2^2+
\beta^2\lVert t_1-t_2\rVert_2^2.
$$

Columnwise standardization does not ensure that the groups contribute equally to distance. Choose their relative scales from typical distances within each group between comparable examples and the needs of the task. In a linear model with a squared penalty, amplifying a group reduces the coefficients needed for the same predictive contribution, changing the effective penalty on the group (scikit-learn, *StandardScaler*). See Chapter IV, §§[2](../transforms/matrix.md#2-estimate-storage-and-computation-for-a-mixed-feature-matrix) and [4](../transforms/scales.md#4-choose-units-scales-and-the-direction-of-comparison) for storage, distances, and penalties.

For trees that split at thresholds on individual columns, ask whether a few coordinates and splits can express the necessary distinction. If the key information lies in the angle or distance between two vectors, consider adding that comparison explicitly (Grinsztajn et al., 2022).

**For high-dimensional vectors in tree models, separate the chance of entering the candidate set from competition for a split.** If $m$ of $d$ columns are sampled uniformly without replacement, each column enters the candidate set with probability $m/d$. At a fixed candidate count, adding vector dimensions lowers the inclusion probability for any individual tabular column. At a fixed sampling fraction the probability stays approximately constant. More dimensions increase storage. As more columns actually enter split search, the search generally costs more and more chances arise to select a column correlated with the target by accident. Extreme Gradient Boosting (XGBoost) supports column sampling per tree, level, and node. Their combined settings determine the actual candidates (XGBoost, *Parameters*).

When direct concatenation costs too much or new dimensions improve only training performance, consider compressing content features before combining them with tabular inputs.

- **Keep a multidimensional representation.** Fit principal component analysis (PCA) or truncated singular value decomposition (SVD) within each training fold. Apply the same projection to the corresponding held-out examples. Preserving more variance need not preserve the distinctions that matter to the target. If an encoder was trained specifically for nested representations of different lengths, follow its conventions for retaining the first several dimensions and renormalizing. Ordinary coordinate order provides no such guarantee (Kusupati et al., 2022).
- **Compress to task scores.** A regularized linear model can summarize content vectors with a small set of prediction scores. Supply these scores to the tree model alongside the original tabular fields. If content is useful only under particular tabular conditions, a score for predicting the target from content alone may miss the distinction. Compare a multidimensional representation as well.

**Supply joint quantities the model can use for cross-source interactions.** With direct concatenation, the two groups contribute additively to a linear predictor. The coefficients of one group cannot vary with the values of the other. For justified conditional relationships, consider products of content responses and conditioning variables, local summaries selected according to conditions, or differences from a specified reference. Compressing each source to one score first limits later use to information those scores preserve.

**Fit separate models and combine their scores.** If content and tabular fields favor different learners, fit one model per source. Average probabilities directly only when they refer to the same event and period and use comparable scales. A second model can also learn from scores for related targets if each score meets its own availability and fitting restrictions (Wolpert, 1992, and scikit-learn, *StackingClassifier*).

**Check each upstream model before using its scores as training inputs.** This applies both to compressing content into scores and to learning weights for combining predictions. Set aside the evaluation data first. Use [Chapter IX, §§3.1–3.2](../fitting/exclusions.md#31-separate-evaluation-holdouts-from-holdouts-for-generating-training-features) to identify which rows and related outcomes each upstream fit must exclude.

- If an independently fitted model is fixed and the downstream outcomes did not influence its preprocessing, adaptation, selection or calibration, use it directly to score eligible inputs.
- When the two stages share labeled data, generate out-of-sample scores. Apply the exclusions throughout preprocessing, fitting, selection and calibration. Use out-of-fold predictions when the folds reproduce the intended deployment conditions.
- For successive predictions with updates, generate scores in time order. Use only inputs available at each cutoff. A confirmed outcome can enter the next eligible update. Predictions can use the resulting model only after that version takes effect.

For new requests, use the eligible version of each model. See [Chapter IX, §5](../fitting/scores.md#5-use-upstream-model-outputs-as-downstream-features) for isolation across successive fits, calibration and score comparability.

### 7.4 Choose inputs by the information they add and their actual cost

When tabular inputs are available, compare tabular features alone, content alone, and the two together on the same requests with the same input cutoff and evaluation conditions. To decide whether running the encoder is worthwhile, further compare explicit content features, frozen representations, and their combination. To study the representation itself, keep the downstream learner and tuning conditions fixed where possible. If the model and fitting procedure also change, conclusions apply to the full design only.

On 18 tabular datasets with text fields, Shi et al. (2021) found that methods using contiguous sequences of words often outperformed the study's approach of extracting pretrained vectors before fitting tabular models. The comparison involved complete modeling procedures, so the differences cannot be attributed entirely to text representation.

In the visual–tabular learning benchmark VT-Bench, replacing image or tabular representations at inference with the corresponding mean embedding from the training set actually improved performance for some models (Jia et al., 2026, Table 3). This replacement probes how an already trained model depends on that source. To decide whether to remove it, refit using only the remaining sources and compare designs that can actually be deployed.

Include requests with incomplete sources, long items, and low local coverage. Examine performance separately for complete inputs and fallbacks. If gains appear to arise solely from the presence of a source, compare a design adding only availability indicators. If an improvement relies on complete content unavailable at prediction time, reassess it over the scope the system can deliver. See Chapter X, §§[3](../selection/value.md#3-distinguish-model-reliance-from-incremental-value-after-refitting), [4](../selection/value.md#4-compare-substitutes-and-complementary-inputs-jointly), [5](../selection/compression.md#5-choose-the-representation-and-its-capacity-by-task-loss) for model dependence, joint comparisons, and compression.

**Estimate routine computation and migration costs separately.** Precompute item representations shared across requests where possible. Defer query-dependent comparisons until the request arrives. Removing a group of output columns saves the associated reading, decoding, local encoding, or matching work only when no retained calculation still requires it.

When changing chunking, prefixes, or the encoder, locate the earliest affected step. If only pooling changes and enough local outputs remain, recompute from them. A change in input context usually requires reencoding affected items. Estimate the computation, time, and index rebuilding cost of one full recomputation. Then estimate peak storage, incremental writes, and service costs while both versions run.

Run matched versions of the query encoder, vector index, thresholds, and downstream model. Consider avoiding historical recomputation only after verifying that new query vectors are compatible with the old collection. That finding cannot be applied in reverse to old queries against the new collection (Shen et al., 2020).

Synchronize additions, revisions, and deletions while both versions operate. Switch reads only once the new collection contains the historical data and all subsequent changes. Keep the old collection up to date during the rollback period or retain records sufficient to bring it up to date before rollback. See Chapter XI, §§[4](../computation/reuse.md#4-choose-what-to-precompute-cache-or-compute-on-demand), [5](../computation/reuse.md#5-trace-changes-to-affected-outputs-and-choose-how-to-recompute-them), [6](../computation/updates.md#6-keep-incremental-updates-backfills-and-recovery-consistent), [7](../computation/updates.md#7-preserve-input-compatibility-during-changes-and-failures) for reuse, recomputation, and migration.

## Review and handoff checklist for features from structured content

Keep one record per feature group. Specify the adopted rules, actual parameters, or locations of the supporting materials. Explain any items marked inapplicable.

| Review item | Questions the handoff should answer | Decision or evidence |
|---|---|---|
| Predictions and sources | Which prediction does a row represent? Which source items, versions, and content available at the cutoff contributed? | |
| Parsing and coordinates | Can each local result be mapped to the original text, image, or time span? Which positions have uncertain interpretations? | |
| Splitting and coverage | What was read and what contributed? How were overlaps assigned? Which complete segments had no chance of being recognized? | |
| Extraction and fitting | Which processors, weights, prompts, and output definitions were fixed? Which parameters were fitted in training folds? Which scores came from independent models, held-out folds or chronological updates? | |
| Inference precision | Which runtime environment and precision were used? What deviation is allowed? What happens near thresholds or when rankings change? | |
| Correspondence and aggregation | Which units can be matched, reused, or left unmatched? How are ties handled? What is compared first, and what denominator is used for pooling? | |
| Missingness and fallback | What is returned for incomplete coverage, explicit negation, no mention, extraction failure, and no match? Which sources can be used independently? | |
| Combination and benefit | What results came from tabular features alone, content alone, and the combination? Which computations were actually saved or added? | |
| Service and version changes | Which representations are precomputed? Where does recomputation begin after a change? How do versions coexist, switch over, and roll back? | |

## References

The source manuscript records December 2026 as the access month for online materials.

### Research papers and books

- Chapel, L., Alaya, M. Z., & Gasso, G. (2020). [Partial Optimal Transport with Applications on Positive-Unlabeled Learning](https://proceedings.neurips.cc/paper_files/paper/2020/file/1e6e25d952a0d639b676ee20d0519ee2-Paper.pdf). *Advances in Neural Information Processing Systems*.
- Conti, M. et al. (2025). [Context is Gold to find the Gold Passage: Evaluating and Training Contextual Document Embeddings](https://aclanthology.org/2025.emnlp-main.1150/). *Conference on Empirical Methods in Natural Language Processing*. Table 2 and §5.
- Dai, X., Chalkidis, I., Darkner, S., & Elliott, D. (2022). [Revisiting Transformer-based Models for Long Document Classification](https://aclanthology.org/2022.findings-emnlp.534/). *Findings of the Association for Computational Linguistics, Conference on Empirical Methods in Natural Language Processing*. §5.2.
- Dalal, N., & Triggs, B. (2005). [Histograms of Oriented Gradients for Human Detection](https://doi.org/10.1109/CVPR.2005.177). *Conference on Computer Vision and Pattern Recognition*.
- Dehghani, A. et al. (2019). [A Quantitative Comparison of Overlapping and Non-Overlapping Sliding Windows for Human Activity Recognition Using Inertial Sensors](https://doi.org/10.3390/s19225026). *Sensors*.
- Dvornik, M. et al. (2021). [Drop-DTW: Aligning Common Signal Between Sequences While Dropping Outliers](https://proceedings.neurips.cc/paper/2021/hash/729c68884bd359ade15d5f163166738a-Abstract.html). *Advances in Neural Information Processing Systems*.
- Ethayarajh, K. (2019). [How Contextual Are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings](https://aclanthology.org/D19-1006/). *Conference on Empirical Methods in Natural Language Processing and International Joint Conference on Natural Language Processing*.
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). [Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?](https://proceedings.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html). *Conference on Neural Information Processing Systems, Datasets and Benchmarks Track*.
- Gururangan, S. et al. (2018). [Annotation Artifacts in Natural Language Inference Data](https://aclanthology.org/N18-2017/). *Conference of the North American Chapter of the Association for Computational Linguistics, Human Language Technologies*.
- Hara, T. et al. (2026). [Why Mean Pooling Works: Quantifying Second-Order Collapse in Text Embeddings](https://aclanthology.org/2026.acl-long.2183/). *Annual Meeting of the Association for Computational Linguistics*.
- Harris, F. J. (1978). [On the Use of Windows for Harmonic Analysis with the Discrete Fourier Transform](https://doi.org/10.1109/PROC.1978.10837). *Proceedings of the IEEE*.
- Ilse, M., Tomczak, J., & Welling, M. (2018). [Attention-based Deep Multiple Instance Learning](https://proceedings.mlr.press/v80/ilse18a.html). *International Conference on Machine Learning*.
- Ji, Y. et al. (2026). [UNIKIE-BENCH: Benchmarking Large Multimodal Models for Key Information Extraction in Visual Documents](https://aclanthology.org/2026.acl-long.287/). *Annual Meeting of the Association for Computational Linguistics*.
- Jia, Z. et al. (2026). [VT-Bench: A Unified Benchmark for Visual-Tabular Multi-Modal Learning](https://proceedings.mlr.press/v306/jia26a.html). *International Conference on Machine Learning*. §4.1.3 and Table 3.
- Khattab, O., & Zaharia, M. (2020). [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://people.eecs.berkeley.edu/~matei/papers/2020/sigir_colbert.pdf). *International Conference on Research and Development in Information Retrieval*. §3.1.
- Kusupati, A. et al. (2022). [Matryoshka Representation Learning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c32319f4868da7613d78af9993100e42-Abstract-Conference.html). *Advances in Neural Information Processing Systems*.
- Lazebnik, S., Schmid, C., & Ponce, J. (2006). [Beyond Bags of Features: Spatial Pyramid Matching for Recognizing Natural Scene Categories](https://thoth.inrialpes.fr/pubs/2006/LSP06/cvpr06_lana.pdf). *Conference on Computer Vision and Pattern Recognition*.
- Liang, V. W. et al. (2022). [Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/702f4db7543a7432431df588d57bc7c9-Abstract-Conference.html). *Advances in Neural Information Processing Systems*.
- Lo, M. M. et al. (2026). [Time Series Classification with Random Convolution Kernels: Pooling Operators and Input Representations Matter](https://doi.org/10.1007/s10618-026-01269-w). *Data Mining and Knowledge Discovery*, 40, 100. §3.
- Lowe, D. G. (2004). [Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf). *International Journal of Computer Vision*. §§5–7.
- Ma, M. et al. (2022). [Are Multimodal Transformers Robust to Missing Modality?](https://openaccess.thecvf.com/content/CVPR2022/papers/Ma_Are_Multimodal_Transformers_Robust_to_Missing_Modality_CVPR_2022_paper.pdf). *Conference on Computer Vision and Pattern Recognition*.
- Majurski, M., & Bajcsy, P. (2021). [Exact Tile-Based Segmentation Inference for Images Larger than GPU Memory](https://doi.org/10.6028/jres.126.009). *Journal of Research of the National Institute of Standards and Technology*. §§3–4.
- Manning, C. D., Raghavan, P., & Schütze, H. (2008). [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/html/htmledition/tf-idf-weighting-1.html). Cambridge University Press. Chapter 6.
- Marzal, A., & Vidal, E. (1993). [Computation of Normalized Edit Distance and Applications](https://doi.org/10.1109/34.232078). *IEEE Transactions on Pattern Analysis and Machine Intelligence*.
- Mieskes, M., & Schmunk, S. (2019). [OCR Quality and NLP Preprocessing](https://aclanthology.org/W19-3633/). *Workshop on Widening Natural Language Processing*.
- Muennighoff, N. et al. (2023). [MTEB: Massive Text Embedding Benchmark](https://aclanthology.org/2023.eacl-main.148/). *Conference of the European Chapter of the Association for Computational Linguistics*.
- Murty, K. G. (1968). [An Algorithm for Ranking All the Assignments in Order of Increasing Cost](https://doi.org/10.1287/opre.16.3.682). *Operations Research*.
- Radford, A. et al. (2021). [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). *International Conference on Machine Learning*. Figure 3.
- Reimers, N., & Gurevych, I. (2019). [Sentence-BERT: Sentence Embeddings Using Siamese BERT-Networks](https://aclanthology.org/D19-1410/). *Conference on Empirical Methods in Natural Language Processing and International Joint Conference on Natural Language Processing*. Tables 1 and 5.
- Sakoe, H., & Chiba, S. (1978). [Dynamic Programming Algorithm Optimization for Spoken Word Recognition](https://jeffe.cs.illinois.edu/teaching/compgeom/refs/Sakoe-Chiba-DTW.pdf). *IEEE Transactions on Acoustics, Speech, and Signal Processing*.
- Sarlin, P.-E. et al. (2020). [SuperGlue: Learning Feature Matching with Graph Neural Networks](https://openaccess.thecvf.com/content_CVPR_2020/papers/Sarlin_SuperGlue_Learning_Feature_Matching_With_Graph_Neural_Networks_CVPR_2020_paper.pdf). *Conference on Computer Vision and Pattern Recognition*. §3.
- Shen, Y. et al. (2020). [Towards Backward-Compatible Representation Learning](https://openaccess.thecvf.com/content_CVPR_2020/papers/Shen_Towards_Backward-Compatible_Representation_Learning_CVPR_2020_paper.pdf). *Conference on Computer Vision and Pattern Recognition*.
- Shi, X. et al. (2021). [Benchmarking Multimodal AutoML for Tabular Data with Text Fields](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/9bf31c7ff062936a96d3c8bd1f8f2ff3-Abstract-round2.html). *Conference on Neural Information Processing Systems, Datasets and Benchmarks Track*.
- Solovyev, R., Wang, W., & Gabruseva, T. (2021). [Weighted Boxes Fusion: Ensembling Boxes from Different Object Detection Models](https://doi.org/10.1016/j.imavis.2021.104117). *Image and Vision Computing*.
- Tsai, Y.-H. H. et al. (2019). [Multimodal Transformer for Unaligned Multimodal Language Sequences](https://aclanthology.org/P19-1656/). *Annual Meeting of the Association for Computational Linguistics*.
- Turian, J. et al. (2022). [HEAR: Holistic Evaluation of Audio Representations](https://proceedings.mlr.press/v176/turian22a.html). *Conference on Neural Information Processing Systems 2021 Competitions and Demonstrations Track*, Proceedings of Machine Learning Research, 176.
- Wang, S., & Manning, C. D. (2012). [Baselines and Bigrams: Simple, Good Sentiment and Topic Classification](https://aclanthology.org/P12-2018/). *Annual Meeting of the Association for Computational Linguistics*.
- Welch, P. D. (1967). [The Use of Fast Fourier Transform for the Estimation of Power Spectra: A Method Based on Time Averaging Over Short, Modified Periodograms](https://research.ibm.com/publications/the-use-of-fast-fourier-transform-for-the-estimation-of-power-spectra-a-method-based-on-time-averaging-over-short-modified-periodograms). *IEEE Transactions on Audio and Electroacoustics*.
- Wolpert, D. H. (1992). [Stacked Generalization](https://www.sciencedirect.com/science/article/pii/S0893608005800231). *Neural Networks*.
- Yeh, C.-C. M. et al. (2018). [Time Series Joins, Motifs, Discords and Shapelets: A Unifying View That Exploits the Matrix Profile](https://mcyeh.github.io/paper/2018_dmkd_time_series_joins.pdf). *Data Mining and Knowledge Discovery*.
- Zhang, R. (2019). [Making Convolutional Networks Shift-Invariant Again](https://proceedings.mlr.press/v97/zhang19a.html). *International Conference on Machine Learning*.
- Zhang, Z. et al. (2026). [Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch](https://proceedings.mlr.press/v306/zhang26ag.html). *International Conference on Machine Learning*.

### Model descriptions and technical documentation

- Google. [YAMNet](https://github.com/tensorflow/models/blob/master/research/audioset/yamnet/README.md). Audio input, framing, waveform span, embeddings, and class outputs.
- Google Cloud. [Cloud Speech-to-Text · WordInfo](https://docs.cloud.google.com/speech-to-text/docs/reference/rpc/google.cloud.speech.v2#wordinfo). Word-level time offsets and recognition confidence.
- Hugging Face. [Tokenizers · Components](https://huggingface.co/docs/tokenizers/python/latest/components.html). Text normalization and alignment with source positions.
- intfloat. [Multilingual E5 Base](https://huggingface.co/intfloat/multilingual-e5-base). Role prefixes, maximum length, pooling, and normalization.
- MathWorks. [Amplitude Estimation and Zero Padding](https://www.mathworks.com/help/signal/ug/amplitude-estimation-and-zero-padding.html). Zero padding and frequency resolution.
- Meta AI. [DINOv2 Model Card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md). Patches, auxiliary tokens, and output selection for different tasks.
- NVIDIA. [TensorRT · Accuracy Considerations](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/accuracy-considerations.html). Floating-point precision and quantization errors.
- OpenAI. [Structured Model Outputs](https://developers.openai.com/api/docs/guides/structured-outputs). Output structure, refusals, and field errors.
- Pillow. [ImageOps](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html#PIL.ImageOps.exif_transpose). Exif orientation transformations.
- PyTorch. [Autograd Mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html#evaluation-mode-nn-module-eval). Frozen parameters, gradient recording, and inference behavior.
- PyTorch. [LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html). Statistics computed from the current input during training and inference.
- PyTorch. [Numerical Accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html). Batched computations and numerical differences.
- scikit-learn. [Common Pitfalls and Recommended Practices](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage). Eligible fitting data and information leakage.
- scikit-learn. [StackingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html). Training inputs for the model that combines predictions.
- scikit-learn. [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html). Input scales and regularization.
- SciPy. [Polyphase Resampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html). Downsampling, low-pass filtering, and boundary conventions.
- SciPy. [Welch’s Method](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html). Segment averaging and units of power spectral density and power spectra.
- XGBoost. [XGBoost Parameters](https://xgboost.readthedocs.io/en/stable/parameter.html). Column sampling per tree, level, and node.
