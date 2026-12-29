# Proxies, conflicting sources and supervision quality

Chapter V · [§§1–7](supervision.md) · [§§8–12](partial.md) · §§13–16

## 13. Establish the relationship between proxy feedback and the true target

**How can a readily observed quantity help the system learn its intended outcome? What evidence supports the connection, and where can the proxy substitute for or supplement direct outcomes?**

### 13.1 Define the proxy and the target separately

Proxies include indirect measurements, early outcomes, visible behavior, computable metrics, teacher estimates, and evaluator scores. Define the true target, the proxy, their timing and unit of correspondence, and why the proxy may be informative.

The system can predict a proxy for its own sake, use it to estimate the main outcome, impose a partial constraint, construct primary-task supervision, or learn a representation through an auxiliary task. The intended use determines the additional evidence needed. Keep [Chapter I](../formulation/targets.md)'s learning target as the reference.

Predicting a proxy can form a well-defined intermediate task. To turn it into the final deliverable, specify the downstream calculation or relationship connecting it to the target. If the task requires improving a real consequence, evidence of that relationship belongs in the adoption decision.

### 13.2 Compare direct prediction, a learned connection, combination, and auxiliary use

| Use | Suitable conditions | Benefit and principal cost |
|---|---|---|
| Predict the proxy as an intermediate quantity | It has a clear meaning and a reliable downstream use | Uses abundant feedback. Final quality depends on the downstream relation and propagation of errors. |
| Learn the relation between proxy and main outcome from paired records | Some real outcomes can be linked to proxies and relevant conditions | Combines broad proxy coverage with fewer direct outcomes. Requires generalization of the relation and comparability across sources. |
| Retain several proxies and direct outcomes together | Quantities supply complementary information or measure different quality dimensions | Reduces reliance on one indicator. Requires correspondence and assessment of errors and shared dependencies. |
| Use the proxy as soft, partial, or probabilistic primary-task supervision | The proxy estimates the target or a range with supporting quality evidence | Extends usable supervision. Retain estimation error and actual coverage. |
| Use the proxy only in an auxiliary task | It relates to the capability, but evidence for substituting it for the target is weak | May teach shared patterns. [Chapter VII](pretext.md) designs the auxiliary objective and assesses its contribution to the primary task. |

Compare or combine these uses according to direct reference outcomes, availability at deployment, acquisition costs, and delays. Retain original component measures to assess each proxy's contribution.

### 13.3 Use paired outcomes to establish where the relationship holds

Determine whether the proxy and real outcome concern the same object and target window and how actions, environment, or selection affect both. For pairs drawn from different sources, reuse [Chapter IV](observations.md)'s findings about meaning, linkage, and timing.

Assess the proxy's incremental information about the real outcome, its error distribution, and coverage of consequential conditions. To apply a relation learned from mature cases to recent or new ones, justify transfer and identify conditions that still require direct outcomes.

A model linking proxies to outcomes supplies an estimate. It can provide a probability, range, or teacher reference if its provenance and uncertainty are retained. Data preparation implements correspondence, modeling implements the relationship, and validation measures benefit on the real task.

### 13.4 Establish prediction and substitution for action effects separately

A proxy that predicts the real outcome may support prediction or ranking. Before choosing actions that increase the proxy, examine whether the relationship survives changes in actions and whether any pathways to the true outcome have been omitted.

[Athey et al. (2026)](https://academic.oup.com/restud/article/93/4/2284/8268796) combine short-term proxy observations and long-term outcome data to identify long-term treatment effects under conditions including experimental assignment, surrogacy, and comparability across sources. Their surrogacy condition requires the long-term outcome to be conditionally independent of treatment assignment given the surrogates and relevant pretreatment variables. The design makes the assumptions required for substitution explicit.

For a project, use a supported mechanism, paired action consequences, controlled feedback, or another suitable identification design. Keep conclusions within the supported objects and actions. Specify the real outcomes or observation method needed for wider use.

### 13.5 Check proxies on outputs optimized against them

Once a model score or heuristic becomes a reward, the system will increasingly produce high-scoring outputs. Check whether the evaluator's evidence covers those new outputs and how actual quality changes as the score rises.

[Leo Gao et al. (2023)](https://proceedings.mlr.press/v202/gao23h.html) use a fixed reference reward model as the target in a controlled study of how proxy and reference scores diverge under continued optimization. In deployment, retain real-outcome references, evaluate current outputs, keep quality dimensions separate, or limit reliance on the proxy where needed.

If the proxy keeps improving while the true target stalls or declines, inspect the target definition, evaluator coverage, scale, shared errors, and behavioral changes. Then revise the proxy, add direct evidence, or change how it is used. Validation design supports the comparison.

### 13.6 Balance timeliness against gains on the real outcome

Cheaper or earlier proxies can reduce waiting and broaden coverage. Direct outcomes keep the system anchored to the true target. One option is to use proxies for recent records and backfill mature outcomes. Another is to use proxies only for local or auxiliary learning.

State the cost and time saved, distinctions improved, relationships still assumed, and when direct outcomes must confirm them again. [Chapter IV](observations.md) addresses additional sources and [Chapter VI](allocation.md) chooses where to collect them.

## 14. Combine sources and handle errors and conflict

**What does each source contribute? How should the system combine or correct evidence, when should disagreement remain, and how should learning represent uncertainty?**

### 14.1 Locate the source of a conflict before combining labels

An object can have an actual outcome, human judgment, rule output, teacher prediction, and proxy feedback. Before integration, align the object, time window, target definition, and information available. Even identically named labels require a semantic match.

Distinguish recording or linkage errors, incorrect application of a labeling rule, systematic source error, different judgment criteria, multiple valid outcomes, and evidence about different parts of the target. Judgment distributions from [Section 4](supervision.md#4-use-human-judgments-and-handle-disagreement) and partial or aggregate constraints from Sections 8 and 9 can represent the combined target.

Repair correspondence in the underlying records. For incompatible criteria, agree on a common definition or retain conditions. Correct verifiable labeling errors against a reference. Preserve genuine disagreement or target uncertainty as a distribution, set, or conditional target. Select a method of combination once the cause is clear.

### 14.2 Assign each source a role before choosing a combination

Sources can extend coverage, verify one another, or constrain different levels of detail. Specify where each is reliable, when it abstains, and which objects it covers. Preserve raw judgments and shared upstream sources.

| Combination | When to consider it | Benefit and work involved |
|---|---|---|
| Give a reliable source priority and use others to supplement or review it | A source provides strong confirmation within a defined domain | Easy to interpret and correct. Specify where precedence holds and how to resolve conflict. |
| Vote, weight judgments, or adjudicate | Source meanings agree and there is adequate overlap and reference evidence | Relatively simple to implement and inspect. Assess shared errors, coverage, and the basis for weights. |
| Fit a probabilistic label model | Several overlapping weak sources abstain or conflict | Can estimate source error and yield probabilistic supervision. Requires identifiable error and dependence structures. |
| Learn under several constraints | Sources establish sets, relations, proportions, intervals, or local structures | Preserves observed information and unknown parts. Check compatibility and what the constraints jointly establish. |
| Combine direct references with weak, soft, or partial supervision | Sources complement one another in coverage, detail, or cost | Uses broad evidence with ongoing checks against direct references. Modeling methods design the joint learning procedure. |

Ask whether sources judge the same target, whether relative reliability can be established, whether their information is complementary, and whether combining them improves the distinctions that matter. A few sources with well-defined domains may need only division of responsibility and adjudication. Several overlapping weak sources may justify a label model.

### 14.3 State identifying assumptions for a label model

A **label model** describes how sources produce judgments conditional on an unknown true label and uses coverage, disagreement, and dependence to estimate that label. A separate predictor consumes deployment inputs. Snorkel represents rules and external knowledge as labeling functions that return a judgment or abstain, then combines them into probabilistic training labels ([Ratner et al., 2017](https://vldb.org/pvldb/vol11/p269-ratner.pdf)).

Check source overlap, whether the error model distinguishes alternative explanations, what anchors class meanings and label orientation, and whether reliability varies by object or context. A few trusted labels, a known domain of reliability, or other information about the mechanism can help. Which are needed depends on the model.

Retain unknown or unlabeled status when all sources abstain. To construct primary-task supervision there, identify additional support from a model that predicts the target from the inputs, another source, or a prior.

Prompts to the same base model, rules drawing on one knowledge base, and external sources copying the same record share dependencies. [Bach et al. (2017)](https://proceedings.mlr.press/v70/bach17a.html) study learning dependence among weak sources under specified model and identifiability conditions. Explicitly represent known dependence, pool near-duplicates, obtain independent references, or use a simpler combination whose assumptions can be checked.

When many sources fail together on the same cases, adding a similar source may mainly stabilize the existing judgment. Different information, a different mechanism, or more direct confirmation can address the shared error.

### 14.4 Choose correction according to the error mechanism

Label errors may be approximately independent of the object or vary by true class, input difficulty, source, time, or judgment conditions. Establish which description the records and references support before selecting a method.

| Finding and conditions | Alternatives to compare | What to check |
|---|---|---|
| Most errors can be traced to specific records, links, or labels | Repair correspondence, review, and correct the labels | Can corrections be traced? Do other records depend on the corrected one? |
| True classes have reasonably stable confusion patterns | Estimate noise transitions from trusted references or under suitable identification assumptions, then correct learning | Are transitions accurate and stable enough across target classes and settings? |
| Errors depend strongly on objects or source conditions | Condition source reliability, retain partial targets, or obtain matched references | Are conditions observable and are there enough cases to distinguish hard examples from mislabeled ones? |
| Only some labels can be confirmed but weak sources remain informative | Combine direct and weak supervision, retaining ranges or unknowns | Which confirmed parts take precedence, and which coverage gaps can weak sources fill? |
| The error mechanism is poorly known but quality references exist | Compare robust learning, softened targets, review, or defensible downweighting | Do important settings and overall quality improve? Which records still contribute little to learning? |

[Patrini et al. (2017)](https://arxiv.org/abs/1609.03683) correct the loss using noise transitions under assumptions about the noise model and transition estimates. If errors are mainly input-dependent, verify whether a class-only transition is a satisfactory approximation in the intended domain.

Disagreement between a predictor and a label can identify cases worth checking. Confident learning estimates label problems and class confusion under assumptions about noise and probability estimates ([Northcutt et al., 2021](https://doi.org/10.1613/JAIR.1.12125)). Also consider genuine rare cases, distribution shifts, missing inputs, or model limitations before correcting a label, adding information, retaining uncertainty, or changing its weight.

### 14.5 Define what each number in a soft label means

Soft labels can retain more information than a single class. Define each vector component and determine whether normalization, smoothing, or filtering changes its meaning.

Possible meanings include the conditional probability of a real outcome, the fraction of raters giving an answer, teacher prediction probabilities, a label-model posterior over an unknown truth, or how strongly each class describes an object. [Geng (2016)](https://arxiv.org/abs/1408.6027) models this last interpretation in label distribution learning. Similar arrays can have distinctly different statistical meanings and require different quality references.

For judgment frequencies, retain rater counts, composition, and shared conditions. For teacher probabilities, retain model, inputs, and version. For a combined posterior, retain the integration mechanism. For degrees of description, retain the annotation definition. The same frequency from a few opinions and from many independent opinions has different precision.

For calibrated probabilities or task costs, verify the event, population, and scale against the intended use. A soft label used primarily to transfer relative ordering among candidates can be judged on that purpose. Modeling methods implement learning and calibration.

### 14.6 Distinguish target uncertainty, source reliability, and training weights

- **Target uncertainty.** Which outcomes are possible given the inputs and conditions, and with what probabilities?
- **Source reliability.** How well supported is a label, judgment, or estimate, and under what conditions does the source make errors?
- **Population or selection weights.** How much should the record contribute to the target population? Does sampling, exposure, or visibility of feedback require adjustment?
- **Task cost.** What loss does an error cause, and which consequences matter in the final decision?

Model confidence, rater agreement, a passed check, and a high task loss bear on different questions. They can be used together if the reason for each weight or filter is retained. One source's confidence alone cannot establish correctness, population representativeness, and task importance.

Preserve how class balancing, negative sampling, or high-confidence filtering selected training records. Give modeling and validation the conditions they need to recover target incidence, probabilities, or population loss.

### 14.7 Choose combination complexity by incremental information and final gains

Integration may fill coverage gaps, correct common errors, improve resolution, reduce delays, or lower acquisition costs. Assign each new source a particular contribution and compare whether the combined evidence better supports learning.

If disagreement concentrates in interpretable conditions, first assign responsibility by condition. If weak sources complement one another and identification is defensible, compare joint estimation. If consequential ambiguity survives integration, express a partial target or request a specific additional reference.

Choose according to the distinctions the primary task requires. A source that teaches a related skill but whose labels have no direct primary-task interpretation may serve an auxiliary objective in [Chapter VII](pretext.md). Modeling methods design joint objectives and training.

## 15. Use findings to choose, improve, or supplement supervision

**What evidence justifies a construction, where would more investment help, and what observations would warrant a change?**

### 15.1 Assess correctness, sufficiency, and learnability

First check whether the supervision correctly expresses the observation. Then ask whether it distinguishes the outcomes that matter to the deliverable. Finally, ask whether the deployed model can learn those distinctions from its own inputs.

A complete and accurate group proportion can support a group target. Individual outcomes need further identifying conditions. A teacher's correct judgment may rely on extra measurements. The student can learn regularities supported by its own inputs. A process check can establish that a step complies with a rule, while choosing a more useful subsequent action requires evidence about outcomes or values.

These findings suggest different changes. Correct the record or its construction, add evidence that distinguishes the target, or revise the inputs or learning approach. Improving average source accuracy addresses only some failures. Reuse existing audit, research, or validation findings when they settle the choice.

### 15.2 Obtain the reference most likely to change the choice

When uncertain, list competing explanations and the reference that distinguishes them. For inconsistent annotation standards, adjudicate the same material under shared criteria. For a common error among weak sources, obtain an independent direct outcome. For an unclear proxy relationship, collect the paired real outcome. Compare suspect recent feedback with comparable mature records.

Use a limited number of complete or fine-grained records to check what partial and aggregate feedback means and what it can recover. Examine selection procedures, logged probabilities, and actual execution to determine where behavior logs support comparison. Compare teacher trajectories with actual tool returns, local checks, and final outcomes to establish which outputs genuinely supervise learning.

References should cover conditions that can change the decision and distinguish the principal explanations. Specify here the kind of evidence and the question it should answer. [Chapter VI](allocation.md) chooses the objects, number of additional opportunities, and point at which to stop collecting.

### 15.3 Compare supervision quality and learning gains at four levels

1. **Construction quality.** Check target meaning, object correspondence, time definitions, known and unknown states, and source or verification errors.
2. **Coverage and support.** Assess how much of the target population, classes, candidates, actions, states, and outcome windows receive the evidence they require.
3. **Usability for learning.** Determine whether the learning component can use the distinction given its information, the granularity of supervision, and how the target is expressed.
4. **Final task benefit.** Assess the quality, cost, timeliness, and reliability of the delivered result.

Use record checks or existing results to eliminate clearly unsupported approaches. Arrange credible comparisons for choices that remain consequential. If changing the construction alters label definitions, maturity windows, evaluable objects, or negative sampling rates, preserve a common interpretation of the final objective. Adapt the validation comparison and conclusions accordingly.

If sources are already accurate but the student gains little, inspect what it can learn from its inputs and training arrangement. If local performance improves without a final gain, determine whether the supervision corrects an error that actually affects the deliverable. These findings lead to different technical changes.

### 15.4 Compare the total cost of usable evidence

Count waiting time, human work, model calls, retrieval and material acquisition, tool execution, integration, verification, corrections, version maintenance, and necessary references. The price per annotation is only one input. Compare how much useful supervision the model can actually exploit after all costs.

A cheap teacher label may need substantial review, while an expensive local annotation may correct the dominant error. Abundant delayed or selective feedback may support only a limited population. Value duplicated opinions with a common upstream source and strongly correlated trajectories by the information they add.

Compare complete alternatives, such as a small direct sample, broad weak supervision, direct references with weak labels, or partial constraints with targeted additions. Separate initial development costs, recurring acquisition, and maintenance after changes to decide whether a construction suits a pilot, sustained use, or one local decision.

### 15.5 Connect specific findings to technical changes

| Established finding | Changes to compare first | Evidence needed to choose |
|---|---|---|
| One input has several valid outputs and single-label evaluation repeatedly rejects them | Acceptance criteria, acceptable sets, equivalence targets, or separate acceptability and preference judgments | Which differences are allowed, and must the task still choose among valid outputs? |
| Preferences are stable but winners often violate requirements | Verify acceptability, revise candidates, add quality dimensions, or change comparison criteria | Which requirement failed, and did the preference criterion capture it? |
| A teacher is correct but the student repeatedly fails to reproduce it in certain conditions | Add permitted deployment inputs, retain a conditional distribution, change the student target, or change how the teacher is used | Relation between extra teacher information and errors, and distinctions supported by student inputs |
| Most checks pass but consequential errors persist | Extend the relevant check, add direct outcomes, or combine independent judgments | Relationship between properties checked and errors missed |
| Candidate sets often omit the true class | Revise generation, verify exclusions and coverage, then compare ways to disambiguate | Conditions of omission, source errors, and obtainable true labels |
| Only selected positives are visible and target incidence is unclear | Establish population and selection, obtain a prior or direct references, and restrict conclusions to supported cases | Label selection, sampling of positive and unlabeled records, and basis for the target class proportion |
| Predictions are good on labeled parts and repeatedly fail in unlabeled regions | Recover information about missingness, revise the selection model, or add matched complete references | Why labels are missing and how labeled and unlabeled regions differ |
| Group statistics fit well but required individual distinctions are unstable | Add groups with independent information, collect finer references, or use an already permitted aggregate output | Membership, aggregation, conditions for identifying individual outcomes, and required output resolution |
| Many recent negatives later become positives | Revise the maturity window, model delays or event times, and backfill outcomes | Event and reporting times, end of follow-up, and changes in delays |
| Adjustment weights are extreme or important actions or states lack coverage | Narrow the change under consideration, use suitable robust or conservative methods, or collect allowed feedback | Selection probabilities, gaps in support, identification, and feasibility of new feedback |
| Individual steps receive good judgments but the task often fails | Add terminal feedback, continuation values, or branch comparisons and reconsider the role of step labels | Relation between local validity and downstream value, and the continuation policy |
| Proxy scores rise while the true outcome stalls or declines | Collect direct outcomes for current outputs, revise the proxy, or narrow its role | Relationship between proxy and target on new outputs, actions, and objects |
| Weak sources agree strongly but share errors | Obtain information from another mechanism, account explicitly for dependence, or obtain an independent reference | Shared upstream sources, overlap, conditional errors, and label orientation |
| Automated corrections or filters repeatedly remove genuinely hard cases | Retain and review the cases, revise filters, or use partial supervision | Evidence distinguishing labeling errors, missing information, distribution shift, and model limitations |

Each change can be applied locally. [Chapter IV](observations.md) addresses new observations, [Chapter VI](allocation.md) assigns acquisition and labeling opportunities, and [Chapter VII](pretext.md) revises auxiliary targets. Return to the relevant earlier chapter if the learning target, candidates, or joint structure must change.

### 15.6 Reach an explicit decision

Choose a construction, combine sources with assigned roles, adopt a method for specified objects and conditions, run a pilot that separates plausible alternatives, or obtain a currently indispensable observation, judgment, or fact about the mechanism.

For a well-supported local choice, state the decision, scope, treatment of unresolved parts, and what downstream work must implement. If a consequential uncertainty remains, identify the two choices it could change and how each possible finding would affect the decision.

## 16. Specify supervision so that others can implement it

**What decisions do data preparation, modeling, and validation need in order to use the evidence with a consistent interpretation?**

### 16.1 Deliver the construction specification

For a whole task, specify the items below. For a local revision, link to existing conclusions and describe what changed, remains unresolved, or must be known downstream.

| Item | Content |
|---|---|
| Learning purpose | Learning target, component, final decision, and error to improve |
| Units and conditions | Object, candidate, action, group, or process, time window, judgment conditions, and available information |
| Raw evidence | Outcomes, records, documents, human and teacher judgments, rules, tool returns, and their sources |
| Meaning of supervision | What each value, class, acceptable set, candidate set, interval, distribution, comparison, constraint, or reward establishes |
| Construction | Mapping, correspondence, aggregation, comparison, and mechanisms linking raw observations to supervision |
| Known and unresolved parts | Confirmed, rejected, partially known, disputed, abstained, pending, or unavailable states and how to use them |
| Observation and action mechanisms | Label selection, maturity, exposure, action selection, feedback visibility, support, and applicable identification conditions |
| Training and deployment information | Extra information available to the teacher or label constructor, student input, and evidence for learnability |
| Source quality and integration | References, error types, dependencies, combination, soft-label meanings, and required weights |
| Choice among approaches | Alternatives compared, benefits, scope, total cost, and retained limitations |
| Versions and updates | Correspondence among sources, criteria, teachers, checks, construction versions, and late outcomes |
| Decisive unknowns | Which findings would change the choice, where to obtain them, and which change each finding would support |

### 16.2 Retain records from which the meaning of supervision can be recovered

Link a record to the original object and evidence, applicable conditions, target produced, confirmation status, and source version. Distinguish original observations from subsequent adjudication, estimation, filtering, aggregation, or backfilling.

Keep the information each construction requires. For preferences, keep shared context, candidates, and criteria. For aggregates, keep members, denominator, and window. For teacher labels, retain inputs, outputs, tool returns, and verification. For actions, retain the selection, actual execution, feedback, and applicable selection probabilities. For delayed outcomes, retain the origin, entry into observation, event, report, end of follow-up, and maturity status.

For trajectories, also preserve whether the task ended or the log was cut short, the interval over which rewards were accumulated, and the continuation policy and budget defining a value reference. For proxies, retain linkage to the true outcome, the relationship used to estimate it, and the domain in which it holds.

Require only fields that explain the selected construction. Data preparation handles schemas, identifiers, version storage, and generation programs. Define here which information affects the meaning of supervision and what substitute is acceptable when a field is unavailable.

### 16.3 State when the choice needs to be revisited

When target definitions, input conditions, sources, teacher versions, checks, action policies, feedback maturity, or the target population change, recheck the affected construction and assumptions. Reuse conclusions that still apply.

If local supervision keeps improving while final quality stalls, agreement rises while common errors increase, or new objects and actions fall outside observed coverage, use [Section 15](#15-use-findings-to-choose-improve-or-supplement-supervision) to locate the gap. Then revise supervision, add observations, change the learning target, or adjust the solution procedure.

The specification should let the next practitioner identify the traceable judgments that will correct model outputs, the conditions under which those judgments hold, the unknowns that remain, and the reasons to use the construction for this task.

## References

- Arjona-Medina, J. A., Gillhofer, M., Widrich, M., Unterthiner, T., Brandstetter, J., & Hochreiter, S. (2019). [RUDDER: Return Decomposition for Delayed Rewards](https://proceedings.neurips.cc/paper/2019/hash/16105fb9cc614fc29e1bda00dab60d41-Abstract.html). NeurIPS.
- Athey, S., & Wager, S. (2021). [Policy Learning With Observational Data](https://doi.org/10.3982/ECTA15732). *Econometrica*, 89(1), 133–161. [Open manuscript](https://arxiv.org/abs/1702.02896).
- Athey, S., Chetty, R., Imbens, G. W., & Kang, H. (2026). [The Surrogate Index: Combining Short-Term Proxies to Estimate Long-Term Treatment Effects More Rapidly and Precisely](https://academic.oup.com/restud/article/93/4/2284/8268796). *The Review of Economic Studies*, 93(4), 2284–2312. DOI: 10.1093/restud/rdaf087. [NBER Working Paper 26463](https://www.nber.org/papers/w26463) (2019 working paper).
- Bach, S. H., He, B., Ratner, A., & Ré, C. (2017). [Learning the Structure of Generative Models without Labeled Data](https://proceedings.mlr.press/v70/bach17a.html). ICML, PMLR 70, 273–282.
- Bai, Y. et al. (2022). [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073). arXiv:2212.08073.
- Bartók, G., Foster, D. P., Pál, D., Rakhlin, A., & Szepesvári, C. (2014). [Partial Monitoring—Classification, Regret Bounds, and Algorithms](https://doi.org/10.1287/moor.2014.0663). *Mathematics of Operations Research*, 39(4), 967–997. [Full text](https://sites.ualberta.ca/~szepesva/papers/partial_monitoring-mor.pdf).
- Bekker, J., Robberechts, P., & Davis, J. (2019). [Beyond the Selected Completely At Random Assumption for Learning from Positive and Unlabeled Data](https://arxiv.org/abs/1809.03207). ECML-PKDD. Preprint first posted in 2018.
- Bradley, R. A., & Terry, M. E. (1952). [Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons](https://academic.oup.com/biomet/article-abstract/39/3-4/324/326091). *Biometrika*, 39(3–4), 324–345.
- Chapelle, O. (2014). [Modeling Delayed Feedback in Display Advertising](https://doi.org/10.1145/2623330.2623634). KDD. [Full text](https://wnzhang.net/share/rtb-papers/delayed-feedback.pdf).
- Christiano, P. F. et al. (2017). [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741). NeurIPS.
- Cole, E., Mac Aodha, O., Lorieul, T., Perona, P., Morris, D., & Jojic, N. (2021). [Multi-Label Learning From Single Positive Labels](https://openaccess.thecvf.com/content/CVPR2021/html/Cole_Multi-Label_Learning_From_Single_Positive_Labels_CVPR_2021_paper.html). CVPR, 933–942. [Open manuscript](https://arxiv.org/abs/2106.09708).
- Cui, G. et al. (2024). [UltraFeedback: Boosting Language Models with Scaled AI Feedback](https://proceedings.mlr.press/v235/cui24f.html). ICML, PMLR 235, 9722–9744.
- Dawid, A. P., & Skene, A. M. (1979). [Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm](https://doi.org/10.2307/2346806). *Journal of the Royal Statistical Society: Series C (Applied Statistics)*, 28(1), 20–28.
- DeepSeek-AI (2025). [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948v1). arXiv:2501.12948v1.
- Ding, B. et al. (2023). [Is GPT-3 a Good Data Annotator?](https://aclanthology.org/2023.acl-long.626/). ACL, 11173–11195.
- Dudík, M., Langford, J., & Li, L. (2011). [Doubly Robust Policy Evaluation and Learning](https://icml.cc/2011/papers/554_icmlpaper.pdf). ICML.
- Elkan, C., & Noto, K. (2008). [Learning Classifiers from Only Positive and Unlabeled Data](https://cseweb.ucsd.edu/~elkan/posonly.pdf). KDD.
- Ganchev, K., Graça, J., Gillenwater, J., & Taskar, B. (2010). [Posterior Regularization for Structured Latent Variable Models](https://www.jmlr.org/papers/v11/ganchev10a.html). *Journal of Machine Learning Research*, 11(67), 2001–2049.
- Gao, Leo, Schulman, J., & Hilton, J. (2023). [Scaling Laws for Reward Model Overoptimization](https://proceedings.mlr.press/v202/gao23h.html). ICML, PMLR 202, 10835–10866.
- Geng, X. (2016). [Label Distribution Learning](https://arxiv.org/abs/1408.6027). *IEEE Transactions on Knowledge and Data Engineering*, 28(7), 1734–1748. DOI: 10.1109/TKDE.2016.2545658.
- Gneiting, T., & Raftery, A. E. (2007). [Strictly Proper Scoring Rules, Prediction, and Estimation](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf). *Journal of the American Statistical Association*, 102(477), 359–378. DOI: 10.1198/016214506000001437.
- Hinton, G., Vinyals, O., & Dean, J. (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). NeurIPS Deep Learning and Representation Learning Workshop.
- Ilse, M., Tomczak, J., & Welling, M. (2018). [Attention-based Deep Multiple Instance Learning](https://proceedings.mlr.press/v80/ilse18a.html). ICML, PMLR 80, 2127–2136.
- Ishida, T., Niu, G., Menon, A., & Sugiyama, M. (2019). [Complementary-Label Learning for Arbitrary Losses and Models](https://proceedings.mlr.press/v97/ishida19a.html). ICML, PMLR 97, 2971–2980.
- Jiang, N., & Li, L. (2016). [Doubly Robust Off-policy Value Evaluation for Reinforcement Learning](https://proceedings.mlr.press/v48/jiang16.html). ICML, PMLR 48, 652–661.
- Joachims, T., Swaminathan, A., & Schnabel, T. (2017). [Unbiased Learning-to-Rank with Biased Feedback](https://doi.org/10.1145/3018661.3018699). WSDM. [Full text](https://www.cs.cornell.edu/~schnabts/downloads/joachims2017ltr.pdf).
- Kiryo, R., Niu, G., du Plessis, M. C., & Sugiyama, M. (2017). [Positive-Unlabeled Learning with Non-Negative Risk Estimator](https://papers.nips.cc/paper/2017/hash/7cce53cf90577442771720a370c3c723-Abstract.html). NeurIPS.
- Kumar, A., Zhou, A., Tucker, G., & Levine, S. (2020). [Conservative Q-Learning for Offline Reinforcement Learning](https://proceedings.neurips.cc/paper/2020/hash/0d2b2061826a5df3221116a5085a6052-Abstract.html). NeurIPS.
- Lakkaraju, H., Kleinberg, J., Leskovec, J., Ludwig, J., & Mullainathan, S. (2017). [The Selective Labels Problem: Evaluating Algorithmic Predictions in the Presence of Unobservables](https://doi.org/10.1145/3097983.3098066). KDD. [Full text](https://cs.stanford.edu/~jure/pubs/contraction-kdd17.pdf).
- Lee, C., Zame, W. R., Yoon, J., & van der Schaar, M. (2018). [DeepHit: A Deep Learning Approach to Survival Analysis with Competing Risks](https://doi.org/10.1609/AAAI.V32I1.11842). AAAI. [Full text](https://cdn.aaai.org/ojs/11842/11842-13-15370-1-2-20201228.pdf).
- Lightman, H. et al. (2024). [Let's Verify Step by Step](https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html). ICLR.
- Lv, J., Xu, M., Feng, L., Niu, G., Geng, X., & Sugiyama, M. (2020). [Progressive Identification of True Labels for Partial-Label Learning](https://proceedings.mlr.press/v119/lv20a.html). ICML, PMLR 119, 6500–6510.
- Ng, A. Y., Harada, D., & Russell, S. (1999). [Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf). ICML.
- Northcutt, C. G., Jiang, L., & Chuang, I. L. (2021). [Confident Learning: Estimating Uncertainty in Dataset Labels](https://doi.org/10.1613/JAIR.1.12125). *Journal of Artificial Intelligence Research*, 70, 1373–1411. [Open manuscript](https://arxiv.org/abs/1911.00068).
- Patrini, G., Rozza, A., Menon, A., Nock, R., & Qu, L. (2017). [Making Deep Neural Networks Robust to Label Noise: A Loss Correction Approach](https://arxiv.org/abs/1609.03683). CVPR. Preprint first posted in 2016.
- Plank, B. (2022). [The "Problem" of Human Label Variation: On Ground Truth in Data, Modeling and Evaluation](https://aclanthology.org/2022.emnlp-main.731/). EMNLP, 10671–10682.
- Quadrianto, N., Smola, A. J., Caetano, T. S., & Le, Q. V. (2009). [Estimating Labels from Label Proportions](https://jmlr.org/papers/v10/quadrianto09a.html). *Journal of Machine Learning Research*, 10(82), 2349–2374.
- Rafailov, R. et al. (2023). [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html). NeurIPS.
- Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017). [Snorkel: Rapid Training Data Creation with Weak Supervision](https://vldb.org/pvldb/vol11/p269-ratner.pdf). *Proceedings of the VLDB Endowment*, 11(3), 269–282.
- Raykar, V. C. et al. (2010). [Learning From Crowds](https://www.jmlr.org/papers/v11/raykar10a.html). *Journal of Machine Learning Research*, 11(43), 1297–1322.
- Rubin, D. B. (1976). [Inference and Missing Data](https://doi.org/10.1093/biomet/63.3.581). *Biometrika*, 63(3), 581–592.
- Smith, R. et al. (2022). [Language Models in the Loop: Incorporating Prompting into Weak Supervision](https://arxiv.org/abs/2205.02318). arXiv:2205.02318.
- Sohn, K. et al. (2020). [FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence](https://papers.nips.cc/paper_files/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html). NeurIPS.
- Swaminathan, A., & Joachims, T. (2015). [Counterfactual Risk Minimization: Learning from Logged Bandit Feedback](https://proceedings.mlr.press/v37/swaminathan15.html). ICML, PMLR 37, 814–823.
- Swaminathan, A., Krishnamurthy, A., Agarwal, A., Dudík, M., Langford, J., Jose, D., & Zitouni, I. (2017). [Off-policy Evaluation for Slate Recommendation](https://proceedings.neurips.cc/paper/2017/hash/5352696a9ca3397beb79f116f3a33991-Abstract.html). NeurIPS.
- Turnbull, B. W. (1976). [The Empirical Distribution Function with Arbitrarily Grouped, Censored and Truncated Data](https://academic.oup.com/jrsssb/article/38/3/290/7027379). *Journal of the Royal Statistical Society: Series B*, 38(3), 290–295. DOI: 10.1111/j.2517-6161.1976.tb01597.x.
- Yang, J. et al. (2025). [SWE-smith: Scaling Data for Software Engineering Agents](https://papers.nips.cc/paper_files/paper/2025/hash/8b86cf5ace600c48fd188efbb8dedec8-Abstract-Datasets_and_Benchmarks_Track.html). NeurIPS Datasets and Benchmarks.
- Zelikman, E., Wu, Y., Mu, J., & Goodman, N. D. (2022). [STaR: Bootstrapping Reasoning With Reasoning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/639a9a172c044fbb64175b5fad42e9a5-Abstract-Conference.html). NeurIPS.
- Zhang, J., Wang, Y., & Scott, C. (2022). [Learning from Label Proportions by Learning with Label Noise](https://proceedings.neurips.cc/paper_files/paper/2022/hash/ac56fb3fab015124b541f6299016a21c-Abstract-Conference.html). NeurIPS.
- Zheng, L. et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html). NeurIPS Datasets and Benchmarks.
