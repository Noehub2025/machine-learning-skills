# Model families and tabular predictors

Chapter VIII · §§1–5 · [§§6–11](representation.md) · [§§12–16](selection.md)

**For each part of the solution that requires learning, which model and representation fit the available inputs, supervision, and delivery constraints? Which components can share a model, which need distinct models, and what makes one candidate preferable to its alternatives?**

Use the learning target, admissible answers, relationships among objects, available information, and existing capabilities to specify what the model must express. Decide which representations can be used directly, which need to be learned with the task, whether the output interface supports the intended use, and whether the complete solution can run within its resource limits.

For established numerical, categorical, or summary fields, start with a mature gradient-boosted decision tree (GBDT) framework such as XGBoost, LightGBM, or CatBoost. A random forest (RF) and a regularized linear model provide comparisons with different inductive biases. For raw text, images, audio, video, or complex relational inputs, first consider models that exploit the corresponding structure and available pretraining. When a suitable encoder can export features but target labels or adaptation resources are scarce, freeze the encoder and train a conventional predictor on its features. Tabular deep learning warrants consideration when there is a specific opportunity for representation learning, entity interactions, retrieval, or cross-task pretraining. Other requirements can favor a more specialized model.

| Related decision | What it establishes | How model selection uses it |
|---|---|---|
| [I. Learning target](../formulation/targets.md), [II. Solution space](../formulation/candidates.md), and [III. Structure](../formulation/joint.md) | Quantity to learn, candidate space, units of computation, relationships, and required properties | Identify models and outputs capable of expressing them. |
| [IV. Observation](../data/observations.md), [V. Supervision](../data/supervision.md), and [VI. Allocation](../data/allocation.md) | Available inputs, meaning and coverage of feedback, and learning resources | Decide which degrees of freedom and forms of representation learning the evidence can support. |
| [VII. Auxiliary objectives and transfer](../data/pretext.md) | Pretraining, auxiliary tasks, teacher guidance, and transfer mechanism | Choose a model and interface that can use the acquired capability. |
| [IX. Reuse of existing capabilities](reuse.md) | Fixed and adjustable components and the remaining learning problem | Choose the model family, specific source, and representation for that problem. |
| [X. Component interfaces](../system/interfaces.md) and [XI. Task-oriented learning](../system/learning.md) | How components connect and how the final cost can guide them | Supply each model's role, capabilities, and interface requirements. |
| Specialist modeling and validation | Implementation, training, inference, diagnosis, and credible comparisons | Carry the candidates, conditions, and expected differences into implementation and obtain evidence for adoption. |

The decision may concern all learned components or a single tabular predictor, encoder, ranker, distributional model, or local controller.

## 1. Specify the capability each learned component requires

**Which requirements concern the input, representation, output, or operating environment, and which can rule out a candidate?**

### 1.1 Start with the quantity to be learned

Use the established target, whether a class, numerical value, score, ranking, probability distribution, structured result, unknown mechanism, action, or local decision in a longer process. Identify the deliverable it serves and how error affects that deliverable.

Different components may face different inputs, availability of labels, update cycles, and latency limits. Match the model to each role. If one learner can produce the complete result, establish what further work another model would perform before adding it.

Preserve the independent meaning and quality requirements of an intermediate prediction that has other consumers. When only a downstream solver uses it, specify the information that solver actually needs. Targets involving probabilities or joint variation require an output that can represent those quantities.

### 1.2 Describe the input the model will actually receive

Record deployment input types, granularity, length, dimensions, missingness, time span, and means of acquisition. Distinguish tabular fields, features from a frozen encoder, raw modalities, and relationships that require access to multiple objects.

Summaries of a history allow a model to learn relationships among fields. An ordered sequence also exposes the evolution of the process. An overall vector, local features, and explicit connections between objects preserve different distinctions. Use the appropriate transfer mechanism from [Chapter VII](../data/pretext.md) for extra information available during training. Select the deployed model for the information and interfaces it will actually retain.

### 1.3 Choose inductive biases from established structure and required properties

Identify the ordering and spacing of observations, spatial positions, connections, groups, hierarchies, and changes of coordinates or viewpoint that the data actually supports. Specify how the relationships, symmetries, and constraints established in [Chapter III](../formulation/joint.md) enter this learner.

Locality and repeated spatial patterns can favor a spatial encoder. Order and visible history can favor a sequence model. Connections or geometric transformation laws may warrant a relational or geometric model. If observations already enter as fields per object, begin with a tabular model.

Whether the response is approximately additive, which nonlinear interactions matter, and how easily a representation can be read out are questions for comparison. Form candidates from the inputs, task, and available capabilities, then use results to assess those hypotheses. Extra freedom to learn a relationship requires corresponding supervision or prior learning.

### 1.4 Assess the effective amount of learning data

Count labeled and unlabeled observations, independent objects, time coverage, related tasks, and reusable pretrained capabilities. Repeated measurements, overlapping windows, records from one entity, and synthetic variants contribute different amounts and kinds of evidence per row.

A suitable pretrained encoder may concentrate the remaining learning in a smaller task model when labels or adaptation resources are limited. Rich target data covering the relevant variation may support learning more of the representation jointly. Compare on target data to establish which distinctions a frozen representation preserves. Sample count, feature count, and parameter count inform the choice, alongside input quality, prior knowledge, target noise, pretraining, and observed responses to additional data or capacity. A fixed count threshold cannot capture those differences.

### 1.5 Translate delivery constraints into conditions for selection

Record required quality, request size, latency deadline, throughput, peak memory, available devices, artifact size, update frequency, and time to first usable model. Express any need for monotonicity, meaningful probabilities, streaming, or interpretable effects as a capability that can be checked.

Use hard deadlines and device capacity to screen candidates for feasibility. Use acceptable tradeoffs between quality and cost to rank feasible options. Check both the mathematical capability and the available implementation. A constraint may apply at a particular interface. Account separately for a large encoder run offline and a small predictor run online, then assess the whole path.

### 1.6 Distinguish the model family, concrete source, and deployment configuration

The family specifies how the model represents a function. The framework or checkpoint determines which capabilities are available. The deployed artifact determines how a request is served. A boosted-tree family and an XGBoost configuration, a Transformer and a pretrained encoder, or a distributional model and its particular output head are decisions at different levels.

Models in one family may differ substantially in supported inputs, objectives, pretraining coverage, layout of computation, and resource needs. Identify the implementation or checkpoint, version, interface, and intended use. Specify the input representation, principal computation, output, role of existing parameters, and deployed artifact. If the scope of reuse is already known, use it to screen candidates. If keeping or changing part of a particular source would change the family or representation you choose, compare those alternatives using [Chapter IX, §2.2](reuse.md#22-match-alternatives-to-the-source-of-the-shortfall).

## 2. Prioritize candidates by input structure and delivery conditions

**Which model deserves the first investment, and what would another candidate test or improve?**

### 2.1 Establish an engineering starting point

Choose the initial approach for the input that this learner actually receives, then decide how much prior learning to reuse. Relevant facts include fields and modalities, order and connectivity, available encoders, exportable feature granularity, target labels, and budget.

| Observable condition | Initial approach | Decision to resolve next |
|---|---|---|
| The learner receives numerical, categorical, count, or summary fields. | Start with an established GBDT framework. Use an RF and a regularized linear model as references. | Match the framework to fields, target, and deployment. Identify additional inputs if content or relationships must be supplied. |
| The learner must process raw text, images, audio, or video. | Consider a modality-specific deep encoder or task model, starting with available pretrained sources. | Determine output granularity, which sources transfer, and whether to freeze or adapt the representation. |
| Sequence order, connections, hierarchy, or geometry must be preserved. | Consider a sequence, relational, or geometric model that can use the required structure. | Specify how the model receives the structure, the reach of relevant relationships, the scope for sharing, and the cost. |

These conditions can coexist. Choose by component and specify how the components connect. Dimensionality, sparsity, and memory narrow the options. A useful reference comparison tests whether additive or nonlinear relationships suffice.

**When a deep encoder already exists, decide how much of the task must be learned anew.** Check its pretraining coverage, modalities, evidence from comparable tasks, and feature export interface. If suitable global or local features are available but target labels, coverage, or adaptation resources are limited, fix the encoder and preprocessing, extract features at the task's granularity, prepare them for the downstream learner, and fit a regularized linear model, GBDT, or RF.

The source, granularity, interface, and costs can be established in advance. Compare task results to determine whether the features suffice and which readout works best. Freezing an encoder reuses learned structure while concentrating training in the task model. Allow for extraction, storage, and encoding new inputs ([§6](representation.md#6-choose-among-established-fields-frozen-features-and-joint-representation-learning)). If the required distinction depends on changing the encoder and resources allow, compare limited adaptation or joint learning. If no suitable source exists, select a specialized model from the actual structure and learning evidence. For tabular deep learning, identify the entity interaction, learnable representation, accessible reference records, or cross-task prior it would exploit ([§5](#5-identify-what-tabular-deep-learning-or-a-foundation-model-would-add)).

Apply the requirements for distributions, censoring, joint behavior, and multiple learned components to every candidate. The initial order directs effort. A reference model that meets the delivery requirement at lower cost may become the deployed model.

### 2.2 Screen for representational and operational feasibility

A candidate must accept the real input, express the required output, and run in the target environment. Ranking needs scores and correct group membership. Temporal models must respect information timing. Distributional models need the appropriate support and dependence structure. Streaming models need access to the permitted history or state.

Decide whether an input conversion or output head supplies a missing capability, or whether the principal structure must change. Include feasible adaptations and their costs in the candidate. Compare a more direct alternative if extensive new components would be required.

Check interfaces, data scale, and operating conditions separately for each learner before sharing or separating models. Distributional outputs and sharing can be relevant to any input modality ([§§11](representation.md#11-choose-outputs-for-scores-probabilities-distributions-and-structures)–[12](selection.md#12-assign-tasks-to-a-single-model-a-shared-model-or-separate-models)). Use documentation, existing implementations, and specialist diagnostics to identify interface gaps before training.

### 2.3 Give each alternative a distinct question

An alternative may supply a different interaction, jointly learned representation, reusable pretraining, explicit structure, richer distributional output, or better use of resources. Identify the difference that could affect delivery.

A linear versus tree comparison tests the practical value of more complex field relationships. Global versus local features from one encoder test extraction granularity. A frozen versus partially adapted encoder tests the value of changing the representation. A pretrained tabular model can test whether a cross-task prior reduces learning on target labels. Interpret each result in light of the data, configuration, and opportunity afforded to each candidate. Retain enough alternatives to address the important uncertainties. Add a targeted candidate when existing evidence already identifies a limitation.

### 2.4 Assess the implementation as well as the method

An established framework may supply stable data and objective interfaces, efficient execution, serialization, and serving tools. For a research model, check code, checkpoint, supported conditions, and deployable implementation. Native support makes engineering cost more predictable. Count the work of building a missing training or inference procedure. Multiple sources may implement the same useful family under different operating requirements.

### 2.5 Compare quality and resources under the same delivery requirements

Specify expected quality, data requirements, training and inference cost, updates, and maintenance. More capable models may justify greater training cost, yet per-request expense can still favor a lighter alternative. At fixed budget compare delivered quality. At fixed quality compare resources. When several quantities matter, retain tradeoffs the project can actually accept. Include planned caching, offline extraction, or compression in the configuration being compared.

### 2.6 Follow the question that remains open

[Sections 3](#3-select-a-gradient-boosted-tree-framework-for-tabular-inputs)–[5](#5-identify-what-tabular-deep-learning-or-a-foundation-model-would-add) cover tabular candidates and references. [Section 6](representation.md#6-choose-among-established-fields-frozen-features-and-joint-representation-learning) addresses fixed features and representation learning. [Sections 7](representation.md#7-choose-text-interfaces-for-understanding-matching-and-generation)–[10](representation.md#10-select-inductive-biases-for-sets-hierarchies-graphs-and-geometry) examine text, multimodal, temporal, and relational inputs. [Sections 11](representation.md#11-choose-outputs-for-scores-probabilities-distributions-and-structures)–[13](selection.md#13-match-model-scale-to-learning-serving-and-update-budgets) cover output capabilities, division of work among models, and resources. [Sections 14](selection.md#14-select-a-preferred-model-and-define-when-to-consider-alternatives)–[16](selection.md#16-hand-off-the-model-selection-and-the-remaining-specialist-decisions) specify the first choice, alternatives, revision criteria, and handoff. Return from the relevant section with the model's job, the evidence for choosing it, the conditions it requires, and the result that would justify switching.

## 3. Select a gradient-boosted tree framework for tabular inputs

**Which framework should handle established fields, and what limitation would justify adding a representation or changing the model?**

### 3.1 Start with boosted trees when the learner receives established fields

Numerical and categorical fields, counts, summary statistics, and computed relationships can form a stable interface. Boosted trees fit thresholds, nonlinearities, and interactions among these fields. Learning and validation determine which relationships predict the target.

XGBoost combines tree boosting with sparsity-aware learning, efficient memory access, and scalable computation ([Chen and Guestrin, 2016](https://arxiv.org/abs/1603.02754)). In the paper's regularized second-order formulation, each round adds a tree $f_t$. The penalty $\Omega(f)=\gamma T+\tfrac12\lambda\lVert w\rVert^2$ applies to the number of leaves $T$ and the vector of leaf weights $w$. For fixed leaf assignments, the optimal weight is $w_j^*=-G_j/(H_j+\lambda)$, where $G_j$ and $H_j$ sum the first and second loss derivatives over records in leaf $j$. Splitting into left and right children has gain $\tfrac12\big[\tfrac{G_L^2}{H_L+\lambda}+\tfrac{G_R^2}{H_R+\lambda}-\tfrac{(G_L+G_R)^2}{H_L+H_R+\lambda}\big]-\gamma$. Thus $\lambda$, the split penalty $\gamma$, and a minimum sum of second derivatives per child affect whether sparse evidence supports a split and how large the resulting prediction can be.

Confirm field meaning, prediction time, and availability at deployment. If fields omit important order, local content, or relationships, compare supplying richer features with a model that reads the structure directly. Trees offer an established way to use features on different scales and fit interactions. Their value and cost depend on feature construction, representable relationships, model size, and maintenance.

### 3.2 Choose a framework by the capabilities the project will use

| Candidate | When to prioritize it | What to verify |
|---|---|---|
| **XGBoost** | The serving stack, objectives, sparse input, and compute support an established general-purpose boosting configuration. | Objective and device combination, categorical interface, conversion, serialization, and actual resource use |
| **LightGBM** | Histogram-based learning fits the data, memory, and hardware, or its categorical or ranking interface meets a specific need. | Tree growth relative to data support, sparse-value semantics, objective and device support, and end-to-end runtime |
| **CatBoost** | Categorical fields and their combinations matter and framework-managed encoding is useful. | Categorical statistics, training mode, processor and accelerator support for the objective, prediction and export costs |

Check the versions under consideration on the same task. The papers explain the methods. Documentation establishes what a particular implementation supports ([Ke et al., 2017](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html); [Prokhorenkova et al., 2018](https://arxiv.org/abs/1706.09516)). Start with a framework the team can operate reliably if it meets the requirements. Add a comparison for a specific question about categorical handling, native objectives, resources at equivalent quality, or deployment compatibility.

### 3.3 Select categorical representations for both familiar and new objects

Establish consistent category meanings and mappings between training and prediction. XGBoost, LightGBM, and CatBoost offer categorical handling with different input, split, statistical, and serialization requirements. For example, the [XGBoost categorical-data documentation](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html) specifies which model formats preserve categorical splits. Consider cardinality, observations per category, the long tail, and the rate of new categories. Repeated labels can support category-specific effects. Unseen objects may require descriptors or other transferable attributes. Identity and descriptors can be supplied together.

| Representation | When to consider it | Tradeoff |
|---|---|---|
| Native categorical handling | The framework accepts the field and its splits or statistics suit the relationship. | Less separate encoding. Check mapping, unseen categories, device support, and saved artifacts. |
| One-hot indicators | Cardinality is manageable, sparse computation is suitable, and discrete identity matters. | A direct interface. High cardinality expands the input and the learner must supply any sharing across categories. |
| Target-based statistics | Labels provide useful category summaries and matching historical evidence will be available at prediction. | Compact encoding requires control of sparse estimates, information timing, and construction of the training encodings. |
| Learned embeddings or content features | Categories should share information, interact with other fields, or generalize to new objects through descriptions. | Greater capacity requires appropriate supervision or pretraining and maintained identity and content interfaces. |

Use only labels legitimately visible when a target-based statistic is formed. For row $i$ in a random permutation, a CatBoost ordered target statistic for category $c$ is $\hat x_i=\big(\sum_{j<i,\,c_j=c}y_j+a\,p\big)\big/\big(\sum_{j<i}\mathbb 1[c_j=c]+a\big)$, with prior $p$ and prior weight $a>0$. The current row's label is excluded. Ordered boosting separately addresses prediction shift. The paper's Plain mode also uses ordered target statistics, so record both the encoding and boosting mode ([Prokhorenkova et al., 2018](https://arxiv.org/abs/1706.09516); [CatBoost Developers, 2026a](https://catboost.ai/docs/en/features/categorical-features)). External encodings still need to respect entity, time, and label availability. Data preparation implements them and data audit checks their evidentiary basis. When identity alone carries little of the relevant semantics, compare an encoder of category content with a tree or neural readout.

### 3.4 Distinguish missing observations, implicit sparse entries, and true zeros

An unmeasured or unavailable value can carry different information from an observed zero. An omitted entry in a sparse matrix is a storage convention whose interpretation depends on the learner. The XGBoost tree booster treats unstored sparse entries as missing. LightGBM treats them as zeros by default and provides a setting to change that behavior. [XGBoost FAQ](https://xgboost.readthedocs.io/en/stable/faq.html) and [LightGBM documentation](https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html) describe the two conventions. Verify that the representation delivered by conversion matches what the framework will read.

Missingness patterns can change with collection policy, region, time, or deployment environment. Decide whether the relationship learned from a missing value will persist. Trees often accommodate differing numerical scales, but field definitions, outliers, category mappings, and availability at prediction still affect use.

### 3.5 Examine threshold interactions, smoothness, and extrapolation

A tree represents conditional relationships through splits. Ensembles combine them across features and trees. Data coverage, informative fields, and complexity determine what can be learned. Ordinary constant-leaf trees give piecewise constant predictions. Suppose the training range is $[0,10]$ and the target is $y=2x$. In a univariate constant-leaf ensemble, $x=20$ follows the same paths as the upper boundary, so its prediction equals the fitted boundary prediction. If the latter is near 20, the model still predicts near 20 where the linear trend gives 40. Sums of trees can nevertheless produce values outside the range of observed labels.

When extrapolation, smooth derivatives, or a known law matters, compare a trend or mechanistic baseline with a tree correction, a linear or smooth representation, or another model with suitable structure. Check linear-leaf variants separately. State which evidence supports the relation outside the observed input range. Increasing tree or network size alone supplies little such evidence. [Chapter IX](reuse.md) covers mechanistic reuse and residual learning.

### 3.6 Verify native support for the target and constraints together

Classification, regression, and ranking use different interfaces. Verify quantiles, counts, censoring and survival times, multiple outputs, monotonicity, and interaction constraints for the chosen objective, device, and implementation. Determine whether the output is a mean, risk score, quantile, or distribution. Identify any necessary transformation or extra component. Several output values need not define a joint probability law ([§11](representation.md#11-choose-outputs-for-scores-probabilities-distributions-and-structures)).

Native support can reduce development and maintenance. Check combinations of features. In LightGBM's linear-leaf mode, monotonic constraints govern split selection but do not constrain the within-leaf linear fit, as documented in the [LightGBM linear-tree parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html#linear_tree). If the complete prediction must be monotone, choose a configuration that guarantees it ([LightGBM Developers, 2026](https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html)). For custom objectives or structures, check the optimization and prediction interfaces.

### 3.7 Account for training, serving, and updating the complete tree model

Training costs depend on rows, fields, categorical structure, sparsity, and tree complexity. Prediction costs depend on model size, runtime, batch size, and device. Estimate and measure these on representative inputs. Linkage, aggregation, external lookup, or feature extraction may dominate a light tree model. Many trees or complex outputs can make model execution itself the bottleneck.

Frequent updates also require data processing, retraining, calibration, publication, and version coordination. Check whether the complete artifact can be refreshed by the required deadline.

### 3.8 Decide whether to retain the tree or introduce another model

Keep the tree when fields suffice and it meets the delivery requirements. Errors tied to omitted content or relationships favor a richer input. Missing smoothness, extrapolation, or joint structure favors a model that expresses those properties. A need for extensive shared representations can justify tabular deep learning or a hybrid. Use diagnostics to distinguish data, feature, target, and configuration limitations before selecting the alternative ([§15](selection.md#15-use-findings-to-revise-the-selection-or-end-the-comparison)).

## 4. Use random forests and regularized linear models as informative references

**Which affordable comparison tests a different assumption, and when does the reference itself meet the delivery requirement?**

### 4.1 Give each reference a specific engineering question

A regularized linear model or random forest can reveal how much predictive structure the fields already expose, whether more complex interactions add value, and how large the cost difference is. Give each a suitable input and configuration. Linear models may need scaling, categorical encoding, or basis functions. Trees require correct field and missing-value semantics. Compare them under the same delivery conditions. Small quality differences may leave the simpler, more stable, or cheaper reference preferable in production.

### 4.2 Test how easily a regularized linear model can read the representation

A linear readout is a useful low-cost reference for established fields, sparse features, or fixed learned features, particularly with few labels, many dimensions, or tight memory and latency limits. For regression, consider ridge regression, the lasso, or the elastic net. For classification, consider regularized logistic regression and specify the classes, probability link, and penalty.

The elastic net combines sparsity and shrinkage, which matters for correlated predictors in high dimensions ([Zou and Hastie, 2005](https://doi.org/10.1111/j.1467-9868.2005.00503.x)). The scikit-learn regression objective is $\frac{1}{2n}\lVert y-Xw\rVert_2^2+\alpha\rho\lVert w\rVert_1+\frac{\alpha(1-\rho)}{2}\lVert w\rVert_2^2$. At $\rho=1$ this has the lasso penalty. At $\rho=0$ it has the ridge penalty, with the strength interpreted under this objective's scaling. Bring features to comparable scales when the penalty should act comparably on their coefficients. Elastic net names a penalty as well as a particular regression estimator. For classification, choose a classifier that supports the desired penalty and probability model ([scikit-learn Developers, 2026](https://scikit-learn.org/stable/modules/linear_model.html)).

Linear models give inexpensive access to distinctions explicit in the representation. Supply any needed nonlinearity or interaction through features or structure. Coefficients depend on encoding, scale, correlations, and conditioning variables. A successful linear readout of frozen deep features may suffice for delivery. If it performs poorly, distinguish limited readout capacity, missing information in the features, and inadequate evidence for fitting the readout.

### 4.3 Use a random forest as a different nonlinear reference

A random forest combines randomized trees, whereas boosting fits successive corrections. A forest can test the value of nonlinearities and interactions on the same tabular interface. For the limiting classification forest with positive strength $s$, Breiman's bound on generalization error is $\bar\rho(1-s^2)/s^2$. Here $s$ is the expected classification margin and $\bar\rho$ is the paper's weighted mean correlation of raw margin functions. Sampling candidate features aims to lower dependence without losing too much strength. With $n$ bootstrap draws from $n$ records, the probability a record is out of bag for a tree is $(1-1/n)^n\approx e^{-1}\approx36.8\%$ ([Breiman, 2001](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf)).

Include the forest when an established nonlinear reference is useful and training, storage, and prediction costs are acceptable. It can reveal whether a direct tree ensemble already suffices or offers a more stable gain. More or larger trees increase artifact size and serving cost. Constant leaves retain the extrapolation limitations in [§3.5](#35-examine-threshold-interactions-smoothness-and-extrapolation). Out-of-bag estimates can guide diagnosis. Deployment still requires validation that respects grouping, time, and intended use. Adopt the forest if its measured quality and total cost are preferable.

### 4.4 Use differences among references to direct the next comparison

| Finding | What to examine | Possible decision |
|---|---|---|
| A linear readout approaches more complex models. | Does the representation expose the important distinctions? Does the remaining difference affect delivery? | Retain the light readout or invest in missing information. |
| Trees improve substantially on the linear model. | Which fields, input processing, and configuration contribute? | Continue with the tree model that demonstrated the gain. Add a representation if residual errors implicate missing content or structure. |
| Forests and boosting differ. | Compare expressiveness, coverage, complexity, and training configurations. | Adopt the one that fits delivery or introduce a candidate for a particular limitation. |
| All field-based models fail under the same conditions. | Do inputs preserve the relevant content and structure? Is supervision adequate? | Enrich the representation, acquire observations, or revise the affected learner. |
| The more complex model improves quality but exceeds the budget. | Which features could be retained? Is compression feasible? Where is the bottleneck? | Change serving, train a smaller student, or retain a simpler model. |

These findings suggest explanations. Input preparation, configuration, and training opportunity also change model performance. Use specialist diagnosis and validation when the choice depends on attributing the difference to one factor.

### 4.5 Add specialized tabular models for explicit requirements

A prescribed shape, interpretability, probability law, or mechanism can justify an additional candidate. Generalized additive models expose feature effects. The GA²M formulation adds selected pairwise interaction terms to univariate effects ([Lou et al., 2013](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/06/kdd13.pdf)). A few numerical variables, expensive observations, and a defensible similarity or smoothness assumption may favor a Gaussian process. Interpret its predictive distribution under the chosen kernel, noise model, data coverage, and approximation, and account for how computation grows with sample size ([Rasmussen and Williams, 2006](https://gaussianprocess.org/gpml/)).

Use these candidates for the requirement that motivates them. For ordinary tabular tasks, concentrate initial effort on boosting, informative references, and neural alternatives with a specific advantage. For raw complex modalities, prioritize models capable of learning their structure.

## 5. Identify what tabular deep learning or a foundation model would add

**Which capability is missing, which neural approach can supply it, and what data and operating costs would that choice introduce?**

### 5.1 Identify the structure or prior capability the neural model would use

Alongside boosted trees and informative references, consider a neural model for a concrete opportunity. Repeated interactions may support shared entity representations. Fields may need to interact with local content. Labeled reference records may remain accessible during prediction. A pretrained checkpoint may supply a useful prior across tabular tasks.

Check entity identities and interaction counts, the necessary alignment between fields and content, reference-set availability, and checkpoint support for the task and input size. Specify what parameters are shared, how objects and fields enter the model, what records it can read, or how pretraining contributes. These choices exploit different evidence. Entity embeddings share statistical strength across interactions. Joint encoders interpret fields in context. Retrieval supplies local evidence. Foundation models reuse prior learning across tasks.

When boosting leaves a consequential gap, first ask whether the gap concerns missing information, object structure, supervision, output, or the fitted configuration. Choose a candidate addressing that limitation. Specialist modeling determines layers and training settings.

### 5.2 Design field representations together with the structure that uses them

Numerical fields may enter as scalars or value-dependent embeddings, categories as entity embeddings, and text or other content through a suitable encoder. Preserve field identity and object correspondence. Piecewise linear and periodic numerical encodings have been compared in tabular deep learning. Select them with regard to useful resolution, range, input scale, and added parameters ([Gorishniy et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html)).

Repeated observations of an entity can support an identity-specific representation. Long tails and new objects may instead require accessible attributes, content, or an initialization and update procedure. When learned features coexist with established fields, specify which features are fixed and which should adapt with the task. Representation learning can facilitate sharing across entities or tasks, at the cost of more parameters, data, and version dependencies. Use the fixed-feature route in [§6](representation.md#6-choose-among-established-fields-frozen-features-and-joint-representation-learning) when the available features already suffice.

### 5.3 Consider field-level attention for joint processing of fields and other representations

The Feature Tokenizer Transformer (FT-Transformer) represents the numerical and categorical fields of one object as tokens and learns interactions among them ([Gorishniy et al., 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html)). Consider it or a compatible extension when there is a reason to learn field representations jointly or let them interact with other content. Identify how each column retains its meaning, which interactions are needed, and whether the implementation supports them.

Field-level attention provides input-dependent interactions. More fields mean more tokens and greater interaction costs. Encoding quality affects what can be learned. The original within-record interface does not itself provide reference cases, ordered histories, or relationships across objects. Supply a separate interface if any are required. Compare the gain with the complete tabular alternative, including deployment complexity and training requirements.

### 5.4 Consider retrieval when similar labeled records can inform prediction

TabR combines a parameterized predictor with retrieved features and labels from reference cases. Parameters capture shared regularities and the reference set supplies local observations ([Gorishniy et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4ef594af0d9a519db8fb292452c461fa-Abstract-Conference.html)). Establish where references come from, when their labels become known, and which records a request may access. Prevent the query from supplying its own target in training. Respect the same time, entity, and group boundaries as at deployment.

Include a candidate when access to labeled neighbors is meaningful and retaining, updating, and querying them is affordable. Deliver the reference set, its encoding, index or cache, and compatibility with the model. Assess how quickly new reference data can affect predictions. Compare incremental task value under realistic availability. When the deployment population lacks those neighborhood relationships, redefine the reference set or compare a stand-alone predictor. The retrieval here supplies *evidence to a predictor*. [Chapter II](../formulation/candidates.md) addresses retrieval of candidates that may themselves be the delivered answer.

### 5.5 Consider a tabular foundation model when a cross-task prior may help

TabPFN and TabICL learn across tasks and use labeled target-task records as context for predicting new records. The parameters can remain fixed while target data directly affect the predictions. The published 2025 TabPFN model covers classification and regression. The original TabICL study emphasizes classification, and TabICLv2 covers both classification and regression ([Hollmann et al., 2025](https://www.nature.com/articles/s41586-024-08328-6); [Qu et al., 2025](https://proceedings.mlr.press/v267/qu25d.html); [Qu et al., 2026](https://proceedings.mlr.press/v306/qu26a.html)). [Chapter IX, §4.4](reuse.md#44-consider-multimodal-tabular-and-time-series-models) discusses direct reuse. Here the question is how this family compares with other predictors.

Consider an accessible checkpoint when labels or opportunities for per-project training are limited, or many tabular tasks must be addressed quickly. Training across synthetic tasks supplies a prior through the dependencies, functions, noise models, and class-generation processes used during pretraining. Test on target data whether this prior is helpful.

Verify task type, row and column limits, class count, handling of categories and missing values, output semantics, use of column names or free text, and device memory for the chosen checkpoint. The 2025 TabPFN paper targeted datasets with up to about 10,000 examples and 500 features. The TabPFN-2.5 authors give 50,000 training examples and 2,000 features as recommended maxima. Their classification benchmark also includes datasets with up to 100,000 training examples. Later versions of TabPFN and TabICL change the applicable scales and capabilities ([Grinsztajn et al., 2025](https://arxiv.org/abs/2511.08667); [Qu et al., 2026](https://proceedings.mlr.press/v306/qu26a.html)). Treat these as reported settings for particular versions.

The benefit is less training and search specific to each target task. Costs include the context data, computational work per prediction, and restrictions inherited from pretraining. Fixed parameters still require encoding, caching where available, and processing the context. When frequent low-latency service is required, compare direct inference, caching, and a light stand-alone predictor. [Chapters VII](../data/pretext.md) and [IX](reuse.md) address transferring capability to another model.

### 5.6 Give each candidate a comparable opportunity to demonstrate its contribution

| Capability worth testing | Candidate | Expected contribution | Conditions and costs |
|---|---|---|---|
| Many entities and repeated interactions | Entity embeddings and a specialized interaction model such as DLRM | Share representation parameters and combine identities, numerical conditions, and content. | Sufficient interaction data, a path for rare and new entities, embedding storage and updates |
| Learned fields must interact with other representations | FT-Transformer or another compatible field-level architecture | Preserve field identity and jointly interpret relevant representations. | An implementation supporting the inputs and sufficient data and compute |
| Accessible labeled reference cases | Retrieval-augmented predictor such as TabR | Combine broad regularities with local evidence. | Visible reference labels and joint maintenance of records, index, and predictor |
| A prior learned across tasks | TabPFN or TabICL family | Reduce target-task training and search. | A suitable checkpoint, supported context, and compatible device |

These approaches can compete or work together when each has a defined role. Public comparisons help identify starting candidates. Benchmarks such as TabArena also show why model version, configuration, tuning budget, and ensembling must accompany the result ([Erickson et al., 2025](https://arxiv.org/abs/2506.16791)). Give priority to the most plausible incremental capability for this task. Label count, recency, and average benchmark rank each address only part of the decision. Compare task quality, training opportunity, and full delivery cost.

### 5.7 Use embeddings and an interaction model for sparse relationships among many entities

High-cardinality identities, numerical conditions, and interactions may jointly determine the result. The Deep Learning Recommendation Model (DLRM) connects sparse categorical embeddings, numerical features, and explicit interactions. Its embedding tables motivate storage and parallelization choices ([Naumov et al., 2019](https://arxiv.org/abs/1906.00091)).

Decide which relationships can share parameters, how independently the two sides can be encoded, whether a dot product, bilinear interaction, or more flexible network is warranted, and whether order in the history needs a separate encoder. Repeated interactions support identity-specific learning. Unseen entities need content, attributes, or a suitable initialization and update path. Compare the value of shared latent representations with table size, supervision in the tail, update cost, and per-request interaction cost.
