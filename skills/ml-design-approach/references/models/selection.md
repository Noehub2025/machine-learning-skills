# Model responsibilities, scale and selection

Chapter VIII · [§§1–5](families.md) · [§§6–11](representation.md) · §§12–16

## 12. Assign tasks to a single model, a shared model, or separate models

**Which representations and parameters should be shared, and which quality or operational advantages justify separate models?**

### 12.1 Identify sharing opportunities from task conditions

For each task, record visible inputs, output granularity, label coverage, update frequency, and invocation time. Determine whether tasks read the same object or modality, can use the same preprocessing and encoder, and have corresponding records. Shared inputs, encoding, and invocation conditions can justify a shared candidate.

Several independent predictors can reuse the same fixed features without joint training. Jointly train the encoder when several objectives should change its representation. Check which tasks benefit from others' supervision and which suffer. Task names, organizational ownership, or storage locations can suggest possible relationships. Set actual sharing by the data, representation interface, and serving evidence. Different observation times, task-specific inputs, and update cycles may justify independent components. Distinguish a model returning several outputs, joint representation learning for multiple tasks, and several models predicting the same result.

### 12.2 Choose the degree of sharing

| Arrangement | When it fits | Benefit | Tradeoff to check |
|---|---|---|---|
| Independent models | Inputs, objectives, structure, or update requirements differ substantially. | Select, diagnose, and update each independently. | Measure duplicated encoding and learning. |
| Shared frozen encoder with independent conventional readouts | Tasks can use one feature interface, with limited labels or adaptation resources. Fit trees or regularized linear models to the features. | Reuse encodings with independent task training and updates. | Check each task, coordinate encoder versions, and encode new content. |
| Jointly trained shared backbone and task heads | Representations can be shared, labels map to tasks, and joint training is affordable. | Train features for several objectives and potentially save work. | Test transfer, conflicts, and actual serving savings. Training and release are coupled. |
| Partial sharing with task-specific modules | Common inputs coexist with task-specific information, granularity, updates, or conflict under full sharing. | Preserve reusable computation while allowing independent expression and updates. | Assess incremental value and maintenance of the extra modules. |
| Different families by task | Input structure, evidence, and resources differ by component. | Use established methods suited to each component. | Maintain feature, output, and version interfaces and account for propagated updates. |

Specify what each interface retains. Select conventional readouts on deep features under [§6](representation.md#6-choose-among-established-fields-frozen-features-and-joint-representation-learning). Use specialized interfaces for locations, sequences, or joint structures. [Chapters X](../system/interfaces.md) and [XI](../system/learning.md) address composition and learning across those interfaces.

### 12.3 Compare partial sharing and task conditioning when full sharing fails

Check label coverage, loss weights, and training configuration before attributing poorer performance under sharing to the architecture. If the task still performs worse than under separate training and it remains unclear which tasks should share a component, use [Chapter XV, §3.6](../deployment/sharing.md#36-locate-negative-transfer-by-task-and-interaction) to locate the conflict and [§5.1](../deployment/sharing.md#51-assign-a-responsibility-to-each-specialized-component) to decide what needs a specialist. With partial task labels or different sources, retain availability indicators and task-specific inputs. [Chapter VII](../data/pretext.md) addresses auxiliary supervision. [Chapter XI](../system/learning.md) addresses how final costs should affect shared parameters.

When tasks benefit from shared features but require different computations, compare task-specific layers, task conditioning, or gates on the affected tasks and measure their operating cost. A multi-gate mixture of experts (MMoE) shares expert subnetworks and mixes their outputs separately for each task ([Ma et al., 2018](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/)). For task $k$, $y_k=h_k\big(\sum_i g_k(x)_i f_i(x)\big)$ with $g_k(x)=\mathrm{softmax}(W_kx)$. Gate weights describe how the model weights experts for an input. Interpreting an expert's contribution to the result also requires its output and the task head.

### 12.4 Select internal expert routing by capacity and compute needs

A sparse mixture of experts (MoE) activates selected experts for each input. Switch Transformer routes each token to one expert and limits an expert's token capacity using a capacity factor. Overflow tokens skip that layer's expert computation in the described configuration ([Fedus et al., 2022](https://www.jmlr.org/papers/v23/21-0998.html)).

For a checkpoint, account for total resident weights, active computation, communication, load balance, and target hardware. Fewer active parameters can save arithmetic while all experts still require storage and scheduling. Use these criteria to choose routing *within* a model. To choose which complete model should handle a request before any answer is available, use [Chapter XIV, §5](../deployment/routing.md#5-route-using-information-available-before-an-answer). If the first answer determines whether a second call is worthwhile, use [Chapter XIV, §7](../deployment/combine.md#7-use-existing-results-to-decide-whether-to-call-another-responder). For combining completed predictions, see [§12.6](#126-add-models-for-established-responsibilities).

### 12.5 Verify sharing under actual invocation and update patterns

Encoding can be reused when tasks see the same input in the same request. For different request times, contexts, or versions, establish cache validity. Parameter sharing and runtime reuse can yield different savings.

Updating a shared feature extractor for one task may change another task's features, readout behavior, and calibration. Include joint validation, coordinated release, and rollback. Consider independent updates for rapidly changing parts and reuse for a stable common representation. Judge sharing by critical-task quality, data efficiency, and measured operating benefit. If an average gain hides a loss on an essential output, compare limited sharing or independent models.

### 12.6 Add models for established responsibilities

Keep a single model when it meets the input, output, quality, and cost requirements and the expected gain from adding another model is too small to justify the extra cost. A new learner should address a particular information structure, output, sharing conflict, resource bottleneck, or update condition. If the models make complementary errors on the same target, retain their predictions for comparison. Use [Chapter XIV, §9](../deployment/combine.md#9-combine-aligned-numerical-probabilistic-ranked-or-structured-predictions) to choose a combination for aligned predictions. A prespecified combination can be evaluated directly. If final supervision will determine the weights or train a combiner, use [Chapter XI, §3.5](../system/learning.md#35-fix-the-base-models-and-learn-to-combine-their-predictions) to design the fit and its independent evaluation. Compare the gain with the cost of serving and maintaining all required predictors.

## 13. Match model scale to learning, serving, and update budgets

**Which deployable artifact can achieve the required quality at the actual input scale and over the intended period of use?**

### 13.1 Match trainable capacity to the available evidence

Form a small set of feasible sizes using available frameworks or checkpoints, the adjustable components, input scale, and budget. Limited labels and coverage favor testing frozen features, smaller predictors, or limited adaptation. Wider coverage and relevant pretraining may support more trainable capacity. Consider independent objects, noise, related tasks, and source representations.

Insufficient capacity, absent input information, a poorly defined target, and an inadequate fitting procedure suggest different investments. Use learning responses and specialist diagnosis to distinguish them. Training error or one validation difference is only partial evidence. Specify a feasible capacity range and adopt a smaller model directly if it already meets delivery.

### 13.2 Estimate cost at the actual input scale

| Scale that drives cost | What to record | Choices affected |
|---|---|---|
| Tabular fields, categories, and nonzero entries | Rows, columns, sparsity, cardinality, embedding tables, and statistical state | Framework, categorical representation, model size, and storage |
| Text and sequences | Distribution of input and output lengths and retained history | Attention range, state, chunks, or hierarchy |
| Images, audio, and video | Resolution, duration, sampling density, and local output granularity | Multiscale computation, encoder, and decoding cost |
| Candidates and reference cases | Count per request, eligible precomputation, retrievals, and pairwise interactions | Independent encoding, late interaction, joint encoding, or stand-alone prediction |
| Sets and graphs | Objects, edges, neighborhood size, and precomputed encodings | Symmetric aggregation, local messages, or global interaction |
| Distributional and generative outputs | Dimension, steps, sample count, and downstream operations | Direct parameters, factorization, approximation, or sequential generation |

Parameter count measures only one aspect of resource use. Even a small model can exceed a deadline through long context, many candidates, or repeated generation.

### 13.3 Assess latency, throughput, and resident memory separately

Measure single-request response, allowable batched throughput, and tail latency under representative load. Offline work that can wait for a batch and continuously arriving requests need different evidence. MLPerf Inference defines distinct workload scenarios for this reason ([Reddi et al., 2020](https://arxiv.org/abs/1911.02549)).

Include weights, activations, intermediate features, state, attention caches, reference data, and simultaneously resident models. Count active expert work, forward passes through frozen encoders, and cold starts where relevant. Verify quality and resources for actual concurrency, precision, batch size, engine, and device. Say whether an estimate comes from specifications, an existing deployment, representative measurements, or an unverified calculation. Estimates screen candidates. Decisions close to a hard memory or time limit need evidence from the intended run configuration.

### 13.4 Trade training cost against the cost of repeated use

Record initial development, preparation, adaptation, retraining frequency, and release deadlines. Long-lived services or large request volumes can justify greater offline investment to lower per-request cost. Short-lived or low-volume tasks may favor direct reuse. Language-model scaling studies that include inference demand illustrate the tradeoff ([Sardana et al., 2024](https://proceedings.mlr.press/v235/sardana24a.html)). Use project traffic, models, hardware, and quality requirements to estimate it. Carry reuse, compression, and distillation choices from [Chapters VII](../data/pretext.md) and [IX](reuse.md) into the comparison of actual artifacts. Identify when any extra development cost would be recovered.

### 13.5 Evaluate the artifact intended for deployment

Specify precision, compression or distillation, runtime engine, and preprocessing for each candidate. Quality measured on original weights and latency measured on a different artifact describe two different configurations. Quantization, pruning, and compilation may change key outputs as well as cost. Assess both on the same artifact. Verify permitted use, interface access, maintenance, and update paths. Reuse established permissions and identify specific additional access only if the candidate requires it.

### 13.6 Include dependencies affected by updates

Identify features, vectors, indexes, calibrators, and downstream models invalidated by a change. Updating a shared encoder repeatedly can cost more in downstream work than a single training run. Freezing a shared representation or updating readouts or local predictors independently may improve lifecycle cost. Established implementation, serving infrastructure, and team experience inform that comparison. Where candidates are otherwise close, favor one the team can maintain reliably. For a new model with a specific advantage, identify the capability and time required to deploy it.

## 14. Select a preferred model and define when to consider alternatives

**Which feasible candidate warrants the next investment, and what uncertainty could make another candidate preferable?**

### 14.1 Establish capability and resource feasibility first

Check visible inputs, preservation of known essential information, output and enforcement mechanisms, available prior capabilities, supervision interfaces, resource limits, and terms of use. Whether the representation preserves *enough* information for the desired accuracy may remain uncertain. Drop clearly incompatible candidates. Include modest feasible interface changes in the candidate specification.

Use established tabular boosting for field-based tasks, suitable pretrained models and task structure for complex modalities, and fixed deep features with a conventional readout when appropriate features are available but adaptation data or resources are limited. Reuse credible project comparisons. Retain a targeted alternative for a consequential unresolved question. Feasibility establishes what can run. Priority establishes what to try first. An adoption decision additionally needs suitable quality and operational evidence.

### 14.2 Describe the preferred candidate as an executable design

Specify input representation, principal model and source, trainable scope, output and training interfaces, division of work, deployment dependencies, and the reason for priority. Ground that reason in project facts. An established framework supports the required objective on the available hardware. A checkpoint exports appropriately detailed features and the labels support fitting a readout. Joint representation has corresponding supervision. A necessary relationship requires a particular input or structure. Or a measured artifact already meets quality and cost requirements.

Record unresolved assumptions, such as whether frozen features suffice or extra interaction will help. Family names, parameter counts, and benchmark averages help locate options. The project conditions and expected contribution make the choice actionable.

### 14.3 Attach an entry condition to each alternative

| Uncertainty in the preferred model | Alternative | Finding that warrants comparison |
|---|---|---|
| Do tabular fields omit accessible content or relationships? | Add pretrained features or a model for the missing structure. | Required content, order, or links are absent from fields and available at deployment. |
| Can cross-task pretraining help with limited labels or development resources? | A tabular foundation model supporting the task. | A compatible checkpoint fits the data scale and budget, and target evidence can test the gain. |
| Do frozen features limit prediction? | Finer features, a different encoder, or adaptation. | Required distinctions are lost or difficult to recover with the present readout. |
| Does independent encoding miss an essential interaction? | Late interaction, joint encoding, or a relational model. | Local or conditional errors justify additional computation. |
| Does the present output suffice? | A distributional head, joint structure, or generator. | The consumer needs probabilities, paths, or feasible results beyond the interface. |
| Does sharing damage a critical task? | Dedicated modules, partial sharing, or separate models. | After diagnosis, the conflict persists and the proposed component can express the difference. |
| Does the full artifact meet serving requirements? | Smaller checkpoint, cached features, sparse or recurrent computation, or a student model. | An identified bottleneck puts the preferred model over budget. |

Include additional inputs, labels, pretraining, storage, devices, or maintenance that each alternative would require. Keep an alternative provisional until the question warrants training. Close the branch when the evidence settles it.

### 14.4 Use automated machine learning to organize candidates and budgets

Automated machine learning (AutoML) can reuse results from historical tasks, configure established models, and return comparable artifacts within an agreed task and budget. TabRepo retains model predictions and evaluations for selection studies. AutoGluon-Multimodal (AutoMM) integrates foundation models into multimodal tasks ([Salinas and Erickson, 2024](https://proceedings.mlr.press/v256/salinas24a.html); [Tang et al., 2024](https://proceedings.mlr.press/v256/tang24a.html)).

Specify permitted inputs, outputs, families, and resources before search. Inspect the result, including fitted fold models, stacking levels, ensemble dependencies, feature processing, and any full-data refit. Interpret limits as defined by the tool. AutoGluon's documented inference-time estimate assumes a specified batch size and resident models. With bagging, the estimate applies to the models produced by a full-data refit. Its memory limit is soft ([AutoGluon Developers, 2026](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html)). Check the actual artifact under intended load. Automated search reduces configuration work. Information adequacy, required structure, permissions, and the value of another model family still require project judgment.

## 15. Use findings to revise the selection or end the comparison

**Which finding calls for a different model, and which is better addressed within the existing approach?**

### 15.1 Establish what the comparison is intended to distinguish

To compare readouts, hold the feature interface fixed. To select between complete solutions, give each appropriate inputs and configuration and compare under common delivery requirements and realistic budgets. Give boosted trees and neural models competitive configurations, a fixed encoder a suitable predictor, and a pretrained model a checkpoint matched to the input and output. Diagnose inadequate implementation before attributing a difference to the family. Validation design owns splits, metrics, reproducibility, and evidence for adoption. Specify the expected difference so the comparison resolves a real choice.

### 15.2 Use responses to data and capacity to direct investment

Continued target improvement with additional data supports further investment in the current representation and relevant sources. Improvement in both fit and target performance as capacity increases supports testing the next size. Better training performance without a target gain points toward supervision, generalization, or structural diagnosis.

Similar errors across candidates under the same conditions warrant inspecting shared inputs, labels, coverage, and solver interfaces. Complementary errors may justify a combination if the runtime budget permits. These observations help distinguish hypotheses. Interpret them with pretraining, optimization, noise, and distribution conditions.

### 15.3 Connect concrete findings to specific changes

| Finding | Change or comparison | Return to |
|---|---|---|
| Boosting fails on content, order, or relationships missing from the fields. | Supply richer features or choose a model that reads the structure. | [§3.8](families.md#38-decide-whether-to-retain-the-tree-or-introduce-another-model), [§6.5](representation.md#65-combine-raw-modalities-with-structured-fields-at-the-required-level) |
| Predictions flatten beyond the training range or lack the required smooth trend. | Compare an explicit baseline with tree corrections, linear or smooth features, or an appropriate deep model. | [§3.5](families.md#35-examine-threshold-interactions-smoothness-and-extrapolation) |
| The linear reference approaches the more complex model. | Retain the readout or invest in missing information. | [§4.4](families.md#44-use-differences-among-references-to-direct-the-next-comparison) |
| Several predictors fail on the same fixed features. | Change extraction layer, granularity, source, or adaptation scope. | [§6.2](representation.md#62-choose-features-at-the-granularity-required-by-the-result), [§6.4](representation.md#64-locate-the-part-of-the-representation-that-needs-to-adapt) |
| Global features work but local or conditional distinctions remain difficult. | Preserve local features or compare multivector and joint encoding. | [§6.2](representation.md#62-choose-features-at-the-granularity-required-by-the-result), [§7.2](representation.md#72-establish-which-encodings-can-be-reused-across-candidates) |
| Critical evidence falls beyond the truncation point. | Change length, chunking, or hierarchical organization. | [§7.4](representation.md#74-check-text-length-tokenization-and-domain-coverage-on-actual-requests), [§7.5](representation.md#75-use-the-pattern-of-text-errors-to-choose-a-revision) |
| Better single-frame quality leaves errors about order. | Add temporal interaction or first correct insufficient sampling resolution. | [§8.5](representation.md#85-choose-a-video-model-by-temporal-evidence-and-output-responsibility) |
| Coarse sampling misses brief events. | Preserve finer temporal resolution or compare coarse and fine paths. | [§9.3](representation.md#93-match-temporal-resolution-to-the-evidence), [§9.7](representation.md#97-let-error-patterns-and-operating-measurements-direct-revision) |
| Univariate patterns are captured but cross-variable behavior is missing. | Add variable mixing, group attention, or suitable graph edges. | [§9.4](representation.md#94-distinguish-parameter-sharing-from-interaction-between-variables), [§9.7](representation.md#97-let-error-patterns-and-operating-measurements-direct-revision) |
| Graph edges add noise or acquisition cost with little gain. | Compare direct attributes, different relationships, or more limited interaction. | [§10.3](representation.md#103-choose-graph-computation-by-the-evidence-for-edges-and-the-required-reach) |
| Downstream needs a joint probability, aggregate risk, or coherent path and the model gives marginal quantities. | Add a joint structure, conditional generation, or a dependence model. | [§11.3](representation.md#113-distinguish-multiple-predictions-from-a-joint-probability-law), [§9.5](representation.md#95-choose-the-output-structure-for-the-forecast-horizon) |
| A critical task suffers persistently under a shared backbone. | Try partial sharing, task-specific gating, or independent models. | [§12.3](#123-compare-partial-sharing-and-task-conditioning-when-full-sharing-fails) |
| Quality suffices but the artifact exceeds latency or memory limits. | Test a smaller model, cached features, sparse or recurrent computation, or distillation. | [§13.3](#133-assess-latency-throughput-and-resident-memory-separately), [§14.3](#143-attach-an-entry-condition-to-each-alternative) |
| Several candidates fail similarly under the same conditions. | Investigate shared inputs, labels, coverage, and the solver interface. | [§15.2](#152-use-responses-to-data-and-capacity-to-direct-investment) |

Use the finding to prioritize a change. Confirm causal explanations and practical gains through appropriate diagnosis and validation.

### 15.4 Close the decision when a candidate meets delivery requirements

When the preferred model meets the quality, resource, and usage requirements and alternatives offer little expected benefit, proceed to implementation or delivery. Reopen the choice when a new capability addresses an actual limitation or a material change in requirements, inputs, coverage, framework, or operating environment invalidates an assumption. A local model revision can retain unaffected decisions.

## 16. Hand off the model selection and the remaining specialist decisions

**What must a reader know to implement, validate, or revise the selected model?**

### 16.1 Record the complete choice for each learned component

| Item | What to specify |
|---|---|
| Learning responsibility | Input object, quantity to learn, and contribution to the final result |
| Actual inputs and representations | Fields, modalities, granularity, timing, relationships, existing features, and representations to learn |
| Preferred model | Family, framework or checkpoint, version, and implementation maturity |
| Output and supervision interfaces | Returned quantity, support, groups, censoring, available labels, and required operations |
| Reuse and learning scope | Which capabilities are fixed, adapted, or learned from current evidence |
| Division among models | Roles assigned to one model, shared, independent, or served by different families |
| Required properties | Mechanism enforcing each property and conditions under which it holds |
| Runtime dependencies | Encoder, reference data, context, state, caches, indexes, and version dependencies |
| Full cost | Setup, retraining, latency, throughput, memory, updating, and maintenance for the intended artifact |
| Rationale and strength of evidence | Project facts, mechanistic support, project measurements, and unresolved assumptions |
| Conditional alternatives | Expected contribution, new requirements, and finding that justifies comparison |
| Specialist handoff | What must be implemented, verified, or compared, and which decision the result could change |

For a local choice, specify the affected items. Refer to existing records of inputs, targets, permissions, and validation when they already answer the question.

### 16.2 State what has been established

Distinguish **confirmed conditions**, such as inputs, outputs, available models, and budget, from a **candidate to pursue first**, whose rationale may still depend on feature adequacy or a gain from sharing. **Adoption** additionally requires evidence that the particular artifact meets quality and operating requirements. For each open question, identify the result that could change the decision. The handoff should make clear which model performs each learned task, why it fits the available evidence and resources, and what would make an alternative preferable.

## References

- Ansari, A. F., Shchur, O., Küken, J., et al. (2025). [Chronos-2: From Univariate to Universal Forecasting](https://arxiv.org/abs/2510.15821). Author technical report, arXiv:2510.15821.
- Ansari, A. F., Shchur, O., Küken, J., et al. (2026). [Chronos-2: A foundation model for multivariate time series forecasting](https://arxiv.org/abs/2610.41956). Author manuscript, arXiv:2610.41956, v1 (2026-10-30).
- Assran, M., Bardes, A., Fan, D., et al. (2025). [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985). Author technical report, arXiv:2506.09985.
- AutoGluon Developers (2026). [TabularPredictor.fit](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html). Official API documentation, stable version 1.6.1 when consulted.
- Baevski, A., Zhou, Y., Mohamed, A., & Auli, M. (2020). [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://proceedings.neurips.cc/paper/2020/hash/92d1e1eb1cd6f9fba3227870bb6d7f07-Abstract.html). NeurIPS 2020.
- Breiman, L. (2001). [Random forests](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf). Machine Learning 45:5–32, 2001. Author's archive.
- Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A., & Zagoruyko, S. (2020). [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872). ECCV 2020; author manuscript arXiv:2005.12872v3.
- CatBoost Developers (2026a). [CatBoost documentation: categorical features, missing values, and input order](https://catboost.ai/docs/en/features/categorical-features). Official documentation, accessed 1 December 2026.
- CatBoost Developers (2026b). [Regression: objectives and metrics](https://catboost.ai/docs/en/concepts/loss-functions-regression). Official documentation.
- Chen, T., & Guestrin, C. (2016). [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754). KDD 2016:785–794.
- Das, A., Kong, W., Sen, R., & Zhou, Y. (2024). [A decoder-only foundation model for time-series forecasting](https://proceedings.mlr.press/v235/das24c.html). ICML 2024, PMLR 235, pp. 10148–10167.
- Dinh, L., Sohl-Dickstein, J., & Bengio, S. (2017). [Density estimation using Real NVP](https://arxiv.org/abs/1605.08803). ICLR 2017; author manuscript arXiv:1605.08803v3.
- Donahue, J., Jia, Y., Vinyals, O., Hoffman, J., Zhang, N., Tzeng, E., & Darrell, T. (2014). [DeCAF: A Deep Convolutional Activation Feature for Generic Visual Recognition](https://proceedings.mlr.press/v32/donahue14.html). ICML 2014, PMLR 32(1):647–655.
- Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al. (2021). [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929). ICLR 2021.
- Duan, T., Avati, A., Ding, D. Y., Thai, K. K., Basu, S., Ng, A., & Schuler, A. (2020). [NGBoost: Natural Gradient Boosting for Probabilistic Prediction](https://proceedings.mlr.press/v119/duan20a.html). ICML 2020; Proceedings of Machine Learning Research 119:2690–2700.
- Erickson, N., Purucker, L., Tschalzev, A., Holzmüller, D., Desai, P. M., Salinas, D., & Hutter, F. (2025). [TabArena: A Living Benchmark for Machine Learning on Tabular Data](https://arxiv.org/abs/2506.16791). NeurIPS 2025, Datasets and Benchmarks Track.
- Fedus, W., Zoph, B., & Shazeer, N. (2022). [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://www.jmlr.org/papers/v23/21-0998.html). Journal of Machine Learning Research, 23(120):1–39, 2022.
- Gilmer, J., Schoenholz, S. S., Riley, P. F., Vinyals, O., & Dahl, G. E. (2017). [Neural Message Passing for Quantum Chemistry](https://proceedings.mlr.press/v70/gilmer17a.html). ICML 2017, PMLR 70, pp. 1263–1272.
- Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). [Generative Adversarial Nets](https://proceedings.neurips.cc/paper/2014/hash/f033ed80deb0234979a61f95710dbe25-Abstract.html). Advances in Neural Information Processing Systems 27, 2014.
- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). [Revisiting Deep Learning Models for Tabular Data](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html). NeurIPS 34, 2021.
- Gorishniy, Y., Rubachev, I., & Babenko, A. (2022). [On Embeddings for Numerical Features in Tabular Deep Learning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html). NeurIPS 35, 2022.
- Gorishniy, Y., Rubachev, I., Kartashev, N., Shlenskii, D., Kotelnikov, A., & Babenko, A. (2024). [TabR: Tabular Deep Learning Meets Nearest Neighbors](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4ef594af0d9a519db8fb292452c461fa-Abstract-Conference.html). ICLR 2024.
- Graves, A. (2012). [Sequence Transduction with Recurrent Neural Networks](https://arxiv.org/abs/1211.3711). ICML 2012 Workshop on Representation Learning; arXiv:1211.3711.
- Grinsztajn, L., Flöge, K., Key, O., Birkel, F., Jund, P., Roof, B., Jäger, B., et al. (2025). [TabPFN-2.5: Advancing the State of the Art in Tabular Foundation Models](https://arxiv.org/abs/2511.08667). arXiv:2511.08667, first released 11 November 2025.
- Gu, A., & Dao, T. (2024). [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752). COLM 2024; author preprint first released in 2023.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). ICML 2017; Proceedings of Machine Learning Research 70:1321–1330.
- Ho, J., Jain, A. N., & Abbeel, P. (2020). [Denoising Diffusion Probabilistic Models](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html). NeurIPS 2020, Advances in Neural Information Processing Systems 33.
- Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., & Hutter, F. (2025). [Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6). Nature 637:319–326, 2025.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). NeurIPS 30, 2017.
- Kingma, D. P., & Welling, M. (2014). [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114). ICLR 2014; author manuscript arXiv:1312.6114.
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html). NeurIPS 2017; Advances in Neural Information Processing Systems 30.
- Lee, C., Zame, W. R., Yoon, J., & van der Schaar, M. (2018). [DeepHit: A Deep Learning Approach to Survival Analysis with Competing Risks](https://doi.org/10.1609/aaai.v32i1.11842). AAAI 2018:2314–2321.
- Li, Z., Kovachki, N., Azizzadenesheli, K., et al. (2021). [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895). ICLR 2021.
- LightGBM Developers (2026). [LightGBM documentation: advanced topics, features, and parameters](https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html). LightGBM 4.7.0 documentation, accessed 1 December 2026.
- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747). ICLR 2023. Author manuscript v2, 8 February 2023.
- Liu, Z., Lin, Y., Cao, Y., et al. (2021). [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030). ICCV 2021.
- Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545). CVPR 2022.
- Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023). [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485). NeurIPS 2023.
- Lou, Y., Caruana, R., Gehrke, J., & Hooker, G. (2013). [Accurate Intelligible Models with Pairwise Interactions](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/06/kdd13.pdf). KDD 2013:623–631.
- Ma, J., Zhao, Z., Yi, X., Chen, J., Hong, L., & Chi, E. H. (2018). [Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/). KDD 2018.
- Naumov, M., et al. (2019). [Deep Learning Recommendation Model for Personalization and Recommendation Systems](https://arxiv.org/abs/1906.00091). arXiv:1906.00091, 2019.
- Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). [A Time Series Is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730). ICLR 2023.
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). [CatBoost: unbiased boosting with categorical features](https://arxiv.org/abs/1706.09516). NeurIPS 31, 2018.
- Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2025). [TabICL: A Tabular Foundation Model for In-Context Learning on Large Data](https://proceedings.mlr.press/v267/qu25d.html). ICML 2025, PMLR 267:50817–50847.
- Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2026). [TabICLv2: A Better, Faster, Scalable, and Open Tabular Foundation Model](https://proceedings.mlr.press/v306/qu26a.html). ICML 2026, PMLR 306:102477–102555.
- Radford, A., Kim, J. W., Xu, T., et al. (2023). [Robust Speech Recognition via Large-Scale Weak Supervision](https://proceedings.mlr.press/v202/radford23a.html). ICML 2023, PMLR 202, pp. 28492–28518.
- Rampášek, L., Galkin, M., Dwivedi, V. P., Luu, A. T., Wolf, G., & Beaini, D. (2022). [Recipe for a General, Powerful, Scalable Graph Transformer](https://proceedings.neurips.cc/paper_files/paper/2022/hash/5d4834a159f1547b267a05a4e2b7cf5e-Abstract-Conference.html). NeurIPS 2022.
- Rasmussen, C. E., & Williams, C. K. I. (2006). [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/). MIT Press, 2006. Open electronic edition from the authors.
- Ravi, N., Gabeur, V., Hu, Y.-T., et al. (2025). [SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714). ICLR 2025; author preprint first released in 2024.
- Reddi, V. J., et al. (2020). [MLPerf Inference Benchmark](https://arxiv.org/abs/1911.02549). ISCA 2020.
- Reimers, N., & Gurevych, I. (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/). EMNLP-IJCNLP 2019.
- Romano, Y., Patterson, E., & Candès, E. (2019). [Conformalized Quantile Regression](https://proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html). NeurIPS 2019; Advances in Neural Information Processing Systems 32.
- Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). [High-Resolution Image Synthesis With Latent Diffusion Models](https://openaccess.thecvf.com/content/CVPR2022/html/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.html). CVPR 2022:10684–10695.
- Salinas, D., & Erickson, N. (2024). [TabRepo: A Large Scale Repository of Tabular Model Evaluations and its AutoML Applications](https://proceedings.mlr.press/v256/salinas24a.html). AutoML 2024; Proceedings of Machine Learning Research 256:19/1–30.
- Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020). [DeepAR: Probabilistic forecasting with autoregressive recurrent networks](https://doi.org/10.1016/j.ijforecast.2019.07.001). International Journal of Forecasting 36(3):1181–1191.
- Santhanam, K., Khattab, O., Saad-Falcon, J., Potts, C., & Zaharia, M. (2022). [ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction](https://aclanthology.org/2022.naacl-main.272/). NAACL 2022, pp. 3715–3734.
- Sardana, N., Portes, J., Doubov, S., & Frankle, J. (2024). [Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://proceedings.mlr.press/v235/sardana24a.html). ICML 2024; Proceedings of Machine Learning Research 235:43445–43460.
- Satorras, V. G., Hoogeboom, E., & Welling, M. (2021). [E(n) Equivariant Graph Neural Networks](https://proceedings.mlr.press/v139/satorras21a.html). ICML 2021, PMLR 139, pp. 9323–9332.
- scikit-learn Developers (2026). [Linear Models](https://scikit-learn.org/stable/modules/linear_model.html). scikit-learn 1.9.1 documentation, accessed 1 December 2026.
- Siméoni, O., Vo, H. V., Seitzer, M., et al. (2025). [DINOv3](https://arxiv.org/abs/2508.10104). Author technical report, arXiv:2508.10104.
- Tang, Z., Fang, H., Zhou, S., Yang, T., Zhong, Z., Hu, C., Kirchhoff, K., & Karypis, G. (2024). [AutoGluon-Multimodal (AutoMM): Supercharging Multimodal AutoML with Foundation Models](https://proceedings.mlr.press/v256/tang24a.html). AutoML 2024; Proceedings of Machine Learning Research 256:15/1–35.
- Tschannen, M., Gritsenko, A., Wang, X., et al. (2025). [SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features](https://arxiv.org/abs/2502.14786). Author technical report, arXiv:2502.14786.
- Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention Is All You Need](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html). Advances in Neural Information Processing Systems 30.
- Warner, B., Chaffin, A., Clavié, B., et al. (2025). [Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference](https://aclanthology.org/2025.acl-long.127/). ACL 2025, pp. 2526–2547.
- XGBoost Developers (2026a). [XGBoost documentation: categorical data, missing and sparse values, and monotonic constraints](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html). XGBoost 3.4.2 documentation, accessed 1 December 2026.
- XGBoost Developers (2026b). [XGBoost Parameters: Learning Task Parameters](https://xgboost.readthedocs.io/en/stable/parameter.html). Official documentation, stable version 3.4.2 when consulted.
- Zaheer, M., Kottur, S., Ravanbakhsh, S., et al. (2017). [Deep Sets](https://proceedings.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html). Advances in Neural Information Processing Systems 30.
- Zou, H., & Hastie, T. (2005). [Regularization and variable selection via the elastic net](https://doi.org/10.1111/j.1467-9868.2005.00503.x). Journal of the Royal Statistical Society: Series B 67(2):301–320.
