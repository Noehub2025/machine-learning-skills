# Escalation, selection and aggregation

Chapter XIV · [§§1–6](routing.md) · §§7–10 · [§§11–16](deferral.md)

If a large language model (LLM) selects an answer, check which evidence the judge receives.

## 7. Use existing results to decide whether to call another responder

**Which signals from a first result justify another call, whom should the system call, and how will it use the next result?**

In a cascade some requests finish with the first responder and others proceed. A useful cascade needs a first answer or execution result that reveals a problem and a later capability that can improve it. Charge for the first result, the decision, and any escalation.

### 7.1 Identify what the first answer adds to the decision

Compare what was visible before answering with what becomes visible afterward. Completeness, constraint checks, execution failure, a prediction interval or margin, a quality score, or agreement with available evidence may reveal a limitation. Identify which responder can address it.

Direct routing avoids duplicate work when the request alone reliably identifies that responder. A cascade gains value from information in the output. A system can also route the first call and choose again afterward. [Dekoninck et al. (2025)](https://proceedings.mlr.press/v267/dekoninck25a.html) unify these information settings in a sequential model-selection framework. The first responder may be an inexpensive generalist or the most promising specialist. Choose from its chance of delivering immediately, signals produced, and full path cost. Size or price suggests an order to test.

### 7.2 Choose escalation signals according to what a check establishes

| Signal after the first answer | Judgment it supports | Limits to retain |
|---|---|---|
| Missing content, bad format, constraint violation, or execution failure | Complete, repair, or replace the affected output | What the check covers and what remains unchecked |
| Conflict with existing evidence | Locate the conflict, answer again, or involve a qualified reviewer | Evidence source, currency, and scope |
| Validated quality or confidence score | Likelihood of meeting the requirement and cases needing more work | Quality target, version, and population reaching this stage |
| Disagreement, distance to a boundary, or conflicting checks | A discrepancy merits comparison | Ability of a subsequent responder to resolve it |

Checks can use deterministic tests, task evaluators, dedicated verifiers, or agents with evidence. FrugalGPT scores the request and generated answer and uses stage thresholds. AutoMix self-verifies against supplied context and routes using noisy verification outcomes ([Chen et al., 2024a](https://openreview.net/forum?id=cSimKw5p6R); [Aggarwal et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ecda225cb187b40ea8edc1f46b03ffda-Abstract-Conference.html)). Syntax and execution checks establish specific properties. Correct content needs a source that covers it. Compare self-reported confidence, token probabilities, and dedicated scores on task discrimination and cost. Their usefulness varies by task and model ([Tian et al., 2023](https://aclanthology.org/2023.emnlp-main.330/)).

### 7.3 Assess both the current deficiency and the prospect of improvement

Low confidence mixes recoverable cases with those no available responder can solve. The overall performance of an expensive model says little about its added value on this branch. Among actual arrivals, distinguish adequate first answers, inadequate ones a later responder can improve, ones both fail, and usable first answers a later responder could spoil. Retain responsibility for selecting among results.

AutoMix models self-verification as noisy evidence and uses training data to distinguish degrees of difficulty and prospects for improvement, primarily on tasks with supplied context ([Aggarwal et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ecda225cb187b40ea8edc1f46b03ffda-Abstract-Conference.html)). Diagnose erroneous releases, fruitless escalations, and missed beneficial escalations. Overall calibration helps interpret a score. Performance on actual stage arrivals determines whether its escalation rule works. [Section 11](deferral.md#11-decide-which-results-can-be-delivered-and-which-need-further-handling) addresses delivery thresholds and risk.

### 7.4 Define the second responder's job before calling it

| Additional job | Required capability | Input and return |
|---|---|---|
| Independent answer | Complementary strengths or higher completion on this type of request | Original task and necessary evidence. Return a comparable complete answer. |
| Targeted repair | Correct the located defect and retain unaffected content | Current artifact, failure location, and constraints. Return revision and checks. |
| Review or adjudication | More reliable evidence on the disputed quality dimension | Claim or result and relevant evidence. Return findings and grounds. |
| Complete remaining work | Resume from existing state and finish the assigned job | Completed work, unresolved issues, and state. Return remaining deliverables. |

Possible recipients include models, specialist solvers, deterministic checkers, and authorized experts. Verify access to the missing capability and evidence. Compare a larger model with a different mechanism, existing tool, or specialist matched to the failure. [Chapter XVI](../interaction/history.md) chooses new observations or actions when evidence must be acquired. Here assign the authorized responder. Section 10 addresses coordination across repeated reviews and repairs.

### 7.5 Choose fixed stages, skipped stages, or dynamic routing

Few candidates with a stable escalation order favor a fixed cascade, such as FrugalGPT's ordered models and stage thresholds ([Chen et al., 2024a](https://openreview.net/forum?id=cSimKw5p6R)). Its paths are straightforward to cost and its erroneous releases and escalations to locate.

When defects call for different specialists, choose the next responder directly from the first answer. Skip a stage that adds little on that branch or update expected gains and costs for several candidates. Cascade routing extends selection beyond a fixed successor and requires more computation and better quality estimates ([Dekoninck et al., 2025](https://proceedings.mlr.press/v267/dekoninck25a.html)). Add branches only for assignments they can improve. A two-stage design may capture most of the gain. [Chapter XIII](../inference/reuse.md) sets stage and computation limits.

### 7.6 Decide whether the next responder should see the first answer

For an independent answer, supply the original request, common evidence, and constraints, then compare the answers afterward. This preserves the opportunity for a distinct solution and repeats some work.

For repair or continuation, send the artifact, original goal, verified portions, defect location, execution feedback, and outstanding conditions. Sharing the first answer can save work and influence judgment. Measure performance under the actual presentation and retain access to original evidence. A reviewer may inspect key evidence independently before reading the explanation. Record the source of each conclusion. Agreement, fluency, and length are observable features. A task check establishes whether the repair succeeded.

Preserve the original requirements, input version, and valid prior outputs. Recheck affected constraints after revision and specify when the revision replaces the earlier candidate.

### 7.7 Cost the full call path and deadline

Escalation includes the first responder, checks, transfer, prompts, tools, and state restoration. Reading a long answer and rewriting it can cost more than answering directly. Include repeated self-checks, reviewer samples, and parsing.

At a stage, compare the prospective gain and marginal cost of continuing. For deployment, include sunk first-stage costs on every path and serial waits on escalated ones. Retain branch frequencies, average cost, and total latency and resource use on difficult cases. Early exits reduce average calls, but frequent upgrades, costly checks, or slow final stages can dominate tail latency. If starting a later stage in parallel, include actual work and cancellation conditions. A different first responder or threshold changes the mix reaching later stages. Update their quality and cost estimates.

### 7.8 Define continuation, delivery, and the outcome when further work cannot help

At each stage return valid candidates, completed checks, unresolved issues, and state available to the next recipient. Choose further processing, delivery, or an authorized alternative. A later call can lead to replacement, retention of the first answer, a verified revision, or selection among candidates under Sections 8–10. Use the agreed partial result, delay, referral, or other outcome when budgets or capabilities run out or services fail.

Adopt a cascade when its signals identify cases worth further work, the next responder improves them, and the gain pays for obtaining the signals and calls within the deadline. Investigate shared missing information, common capability limits, or indistinguishable quality where those explain the failure.

## 8. Select one complete result for delivery

**Given several complete answers, which checks, scores, preferences, or comparisons can identify the one that best meets the delivery requirements?**

### 8.1 Determine whether to retain an answer intact

When candidates address the same deliverable and depend on their own internal assumptions or structure, whole-answer selection preserves those relationships and its grounds can be inspected. Check that consequential differences exist and that a runtime signal can identify them. Shared errors leave little room for selection. Frequent better candidates justify examining what a checker or judge can detect.

Consider Section 9 for compensating numerical errors and Section 10 for complementary evidence, local content, or corrections. [Chapter X](../system/interfaces.md) connects different subproblems. All candidates considered here have already incurred their calls, delays, and failures. Selecting a cheaper responder's output does not recover the cost of the others.

### 8.2 Compare candidates under a common delivery definition

Align target, prediction time and scope, units, classes, hard constraints, and quality standard. Resolve differences such as current versus future state or conditional versus unconditional prediction before comparison. Retain each candidate's authorized sources and their timing, including additional information genuinely obtainable in deployment.

For structures and text, retain the request, constraints, known facts, citations, executable parts, and output status. Complete, unfinished, failed-check, and timed-out outputs carry different meanings. Admit candidates that qualify for the delivery type. Names, style, length, and self-reported confidence need independent task evidence before guiding selection. Across scoring systems, establish the score's object and meaning before calibration, conversion, or pairwise comparison.

### 8.3 Check directly verifiable conditions before comparing qualified candidates

Specify the proposition tested, such as parsability, required fields, feasibility, execution under defined conditions, a numerical relationship, or support for a claim in a cited record. Record passed, failed, or undetermined and the check's scope.

Filter on reliably computable hard requirements. If the complete task objective is computable, compare survivors directly. Preserve the scope of partial tests and proxies and obtain other judgments for unresolved quality. A finite test suite covers tested behavior, format checks establish parsability, and feasibility tests cover specified constraints. Final error, factual completeness, and consequences need their own evidence.

Cheap checks can remove definite failures ahead of expensive judgments. [Chapter XIII](../inference/reuse.md) determines order, sampling, and budget. Sections 11–13 handle cases with no qualifying answer.

### 8.4 Choose pointwise scoring, pairwise comparison, or listwise ranking

| Mechanism | When it fits | Benefit and cost |
|---|---|---|
| Pointwise scoring | A common standard evaluates each candidate independently | Cache scores and add candidates easily. The scale must stay stable and sensitive to important differences. |
| Pairwise comparison | Relative quality is easier to judge than an absolute score | Focus on disputed points. All-pairs cost grows quadratically. Handle ties and nontransitive preferences. |
| Listwise ranking | A judge can read all candidates while retaining key distinctions | Compare overall tradeoffs directly. Context length, order, and omissions affect quality. |
| Staged comparison | Inexpensive evidence can narrow the field | Reduce expensive judgments while preserving good candidates through the early filter. |

For $n$ candidates there are $n(n-1)/2$ pairs. Checking both orders to assess or mitigate position bias doubles calls. Eight candidates yield 28 pairs and 56 calls, and 16 yield 120 pairs and 240 calls. Screen a larger pool cheaply before detailed pairwise evaluation.

Rules, executable objectives, learned scores, ranking models, and LLM judges can implement these interfaces. A pairwise interface may compare task losses, human preference, or verified quality dimensions. A learned ranker needs reusable comparisons, supervision, and reasonably stable candidates. LLM-Blender's PairRanker compares pairs with the request to rank candidates. A separate component generates a new answer ([Jiang et al., 2023](https://aclanthology.org/2023.acl-long.792/)).

Define how to aggregate inconsistent local preferences and resolve close or indistinguishable answers, including when evidence, completeness, or downstream execution cost breaks a tie. Generation costs have already been incurred. Executing alternative plans, programs, or actions may carry different future costs. [Chapter XI](../system/learning.md) covers learning objectives and supervision.

### 8.5 Give an LLM judge evidence that exposes the target errors

Consider an LLM judge when requirements can be stated but rules cover only part of them and the judge can distinguish the relevant errors. Specify required information, claims needing sources, permissible variation, costly errors, and priorities in a conflict.

Provide authorized facts or verification for factual judgments, execution state for behavioral judgments, and confirmed requirements for preferences. Present candidate text as material being evaluated, with instructions, request, and evidence identifiable separately. [Zheng et al. (2023)](https://papers.nips.cc/paper_files/paper/2023/file/91f18a1287b398d378ef22505bf41832-Paper-Datasets_and_Benchmarks.pdf) study pointwise, pairwise, and reference-guided judgments and identify effects of position, verbosity, self-preference, and limited reasoning. [Panickssery et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7f1f0218e45f5414c79c0679633e47bc-Abstract.html) examine evaluators recognizing and favoring their own generations in the settings studied.

Compare source anonymization, reversed order, or a specialist judge when addressing an observed bias. Verify their effect on consequential choices. Charge for reading, judging, explanation, and necessary verification. An explanation can reveal the basis of a judgment. Its factual claims still require evidence.

### 8.6 Use voting or consensus where answers can be normalized

Map equivalent answers to the same discrete conclusion and choose by vote, reliability weight, or verified support. Preserve units, conditions, entity identity, time range, and tolerances. Text similarity can suggest a cluster. The task defines equivalence. For complex outputs with a clear conclusion, vote on that conclusion, then select a checked complete answer from the corresponding group.

Compare the gain from stable conclusions with generation, equivalence checking, and selection costs. Record source identity and sample count. Repeated draws from one model, models sharing records, and agents that saw one another's answers have different dependencies. Repetition alone can give a source a majority. Count distinct factual support when evidence matters. [Chapter VI, §7.2](../data/allocation.md#72-weigh-new-objects-against-better-evidence-on-existing-ones), illustrates the effect of error correlation on voting. [Chapter XIII, §7.2](../inference/refine.md#72-choose-independent-candidates-or-sequential-revision-from-the-available-feedback), covers self-consistency from repeated sampling.

Agreement or disagreement can trigger checks or escalation once task evidence links it to error. For a shared knowledge gap, compare acquiring verifiable evidence with generating more similar answers.

### 8.7 Choose by expected utility when the task loss can be expressed

Minimum Bayes risk (MBR) selection chooses the candidate with the smallest expected task loss under a chosen reference distribution. Samples from a model can serve as pseudo-references for that expectation:

$$
\hat y=\arg\min_{y\in\mathcal C}\sum_j a_j\,\ell(y,r_j),
\qquad a_j\geq0,\quad\sum_j a_j=1.
$$

Here $\mathcal C$ is the deliverable candidate set, $r_j$ are reference outcomes, and $a_j$ are their weights. Maximizing expected utility gives the corresponding utility formulation. Specify candidate sources, the distribution the references approximate, and the quality encoded by the loss. Accurate numerical approximation of the expectation and fidelity of the reference distribution to real outcomes are distinct. With equally weighted answer samples and unit utility for equivalent answers, the most frequent equivalence class maximizes empirical expected utility ([Chapter II, §8.3](../formulation/solve.md#83-use-answer-equivalence-to-choose-between-voting-self-consistency-and-risk-minimization)).

[Freitag et al. (2022)](https://aclanthology.org/2022.tacl-1.47/) use sampled pseudo-references and neural evaluation metrics for machine translation. Check that the reference distribution is useful, the comparison function detects the right differences, and selected outputs improve actual quality. Several responders may supply candidates, references, or both. Their counts and weights change the empirical distribution. [Chapter XIII](../inference/reuse.md) handles sampling and comparison budgets.

### 8.8 Retain a selection mechanism on the gain it actually recovers

Distinguish candidate quality from selection quality. If a better answer appears frequently and the selector misses it, improve the evidence, judge, or ranking. If the pool seldom beats the baseline, revisit the responders, information, or generation procedure. Per-case hindsight selection measures potential for the existing pool. Score deployment on answers actually selected with then-visible signals. Recheck when pool size, source, or answer length changes.

Return the selected result, source version, grounds, checks, and unresolved state. Define ties, failed judgments, missing candidates, and deadlines. An authorized single-responder default may cover some of them. Retain affordable selection that realizes the required gain with maintainable evidence. [Chapter XI](../system/learning.md) specifies supervision, frozen candidates, and training records. [Section 14](deferral.md#14-decide-whether-additional-responders-justify-their-full-costs) compares full quality and cost.

## 9. Combine aligned numerical, probabilistic, ranked, or structured predictions

**Where can several predictions of the same target usefully complement one another, what should the system combine, and which properties must the result retain?**

### 9.1 Establish what fusion could improve and which outputs align

Look for information no one prediction fully exploits or errors a combination might reduce. Identify the objects, settings, or quality dimensions involved. Architecture and training differences suggest where to look. Contribution on the same task supplies evidence for adoption.

Align target, identity, forecast origin and horizon, units, class order, conditioning information, coordinates, and constraints. Align events for probabilities, candidate identity for rankings, and elements for structures. Intermediate quantities serving different functions need the computational relationships of [Chapter X](../system/interfaces.md).

For probabilities, go to §9.2. For rankings use §9.5. For sets or spatial predictions use §9.6.

#### How disagreement affects squared error

For the same scalar target, fixed nonnegative weights summing to one, and squared loss, member errors and their cross terms determine ensemble error. With member predictions $f_i$ and aggregate $\bar f=\sum_i w_i f_i$, the following identity holds for each case:

$$
(\bar f-y)^2=\sum_i w_i(f_i-y)^2-\sum_i w_i(f_i-\bar f)^2.
$$

The squared ensemble error equals the weighted mean of constituent squared errors less their weighted disagreement around the ensemble prediction ([Krogh & Vedelsby, 1994](https://proceedings.neurips.cc/paper/1994/hash/b8c37e33defde51cf91e1e03e51657da-Abstract.html)). With truth 10 and predictions 8 and 13, squared errors average 6.5. The equal-weight estimate 10.5 has squared error 0.25, equal to 6.5 less disagreement of 6.25. For $M$ zero-mean errors with common variance $\sigma^2$ and common pairwise correlation $\rho$, the equal-weight error variance is $\sigma^2[\rho+(1-\rho)/M]$. Five members with $\rho=0.8$ yield $0.84\sigma^2$, with a limiting floor of $0.8\sigma^2$. With $\rho=0.3$, five yield $0.44\sigma^2$. Error dependence can matter more than member count.

A weaker predictor can add value and a strong predictor with overlapping errors can add little. For other task losses, evaluate the complete fused output under the relevant loss. [Caruana et al. (2004)](https://doi.org/10.1145/1015330.1015432) select members by ensemble performance. Check each marginal addition with its runtime and maintenance costs and investigate complementarity with small, interpretable subsets.

### 9.2 Compare simple combinations for a common value or class

| Output and method | Difference it can address | Conditions to check |
|---|---|---|
| Equal or fixed weighted mean of point predictions | Errors differ usefully on the same quantity | Common units and scale, stable basis for weights, and deliverable mean |
| Median, trimming, or other robust aggregation | Occasional outlier predictions distinguishable from genuine extremes | Statistic matches task loss and preserves important tail information |
| Hard vote on labels | Candidates supply only normalized discrete decisions | Aligned classes, justified vote weights, and separate ties, ineligibility, and abstentions |
| Pool class probabilities and then decide | Probabilities retain differences lost in hard labels | Common events, calibration, defined pool, and a final threshold or action based on task cost |

Equal weights offer a reproducible reference. Fixed weights can represent stable differences. Distinguish weights specified in advance from weights chosen using observed outcomes and then held fixed in deployment. The latter still require evidence independent of weight selection when estimating performance. Condition-dependent weights require additional evidence and maintenance (Section 9.7).

With asymmetric costs, distinguish the predicted quantity from the action. Pooling probabilities and choosing the least costly action can differ from voting on actions chosen separately. An average of actions must belong to the permitted action space and make sense under task loss. A convex combination of points in one convex feasible set remains feasible. Integer, permutation, logical, and nonconvex constraints may call for whole-result selection, another solve, or repair through [Chapter X](../system/interfaces.md).

### 9.3 Choose linear or logarithmic pooling according to the intended probability

For distributions over the same event or variable, a linear pool uses

$$
p_{\mathrm{mix}}(y\mid x)=\sum_i w_i p_i(y\mid x),
\qquad w_i\geq0,\quad\sum_i w_i=1.
$$

Common class probabilities, continuous densities, and cumulative distributions can each be mixed under their respective definitions. A mixture can retain regions and modes supported by different positive-weight members. Its weights express their contributions. Evaluate the resulting calibration, dispersion, and downstream decisions separately ([Gneiting & Ranjan, 2013](https://doi.org/10.1214/13-EJS823)).

A logarithmic pool adds weighted log probabilities and normalizes, giving a weighted geometric mean. For discrete outcomes it is

$$
p_{\log}(y\mid x)=\frac{\prod_i p_i(y\mid x)^{w_i}}{\sum_{y'}\prod_i p_i(y'\mid x)^{w_i}}.
$$

For densities the normalizer is an integral. With nonnegative weights summing to one, the positive-weight members need sufficient common support for a positive normalizer. A zero from any positive-weight member excludes the outcome. For disjoint supports or unreliable zeros, justify any smoothing or compare a linear pool or whole-answer selection. Check tail reliability and whether shared support has the intended meaning ([Heskes, 1997](https://papers.nips.cc/paper_files/paper/1997/hash/59f51fd6937412b7e56ded1ea2470c25-Abstract.html)).

Given binary-event probabilities 0.9 and 0.6, an equal-weight linear pool gives 0.75. The logarithmic pool gives $\sqrt{0.9\times0.6}/(\sqrt{0.9\times0.6}+\sqrt{0.1\times0.4})\approx0.79$, closer to the more confident member in this example. If the second probability is zero, the linear pool gives 0.45 and the logarithmic pool zero.

For softmax models with aligned classes, take each member's logits after its own temperature adjustment. A softmax of their weighted sum equals the normalized weighted geometric mean of the corresponding probabilities. Averaging probabilities gives the linear pool. Similarities and rank scores need a justified interpretation to enter probability pooling. Retain any scale adjustments that change decisions.

Models can share records and pretraining. Combining such forecasts differs from updating a probability with distinct observations, which requires an account of dependence and duplicate evidence. Weights optimized for predictive performance also have a different interpretation from posterior model weights derived from a full probability model ([Yao et al., 2018](https://doi.org/10.1214/17-BA1091)).

### 9.4 Preserve the required properties of quantiles, intervals, and joint forecasts

Average positions at matched quantile levels, or mix distributions and take the quantiles of the mixture. These produce different dispersion and shape ([Lichtendahl et al., 2013](https://doi.org/10.1287/mnsc.1120.1667)). For $\mathcal N(0,1)$ and $\mathcal N(2,1)$, equally weighted quantile averaging gives $\mathcal N(1,1)$, with a central 90% interval of about $[-0.64,2.64]$, width 3.29 using unrounded endpoints. The equal probability mixture remains unimodal here but has standard deviation $\sqrt2\approx1.41$ and a central 90% interval near $[-1.28,3.28]$, width 4.57. The location disagreement disappears from the first distribution's spread but widens the second. Determine whether it represents uncertainty in the task.

Using the same nonnegative averaging weights at all levels preserves monotone member quantiles. Separate selection or weights at each quantile need a mechanism to preserve ordering. Recheck interval coverage, width, and relevant tail errors after combining endpoints.

For multiple objects, times, or variables, decide whether the downstream task needs marginals or a joint distribution. Mix full joint distributions or scenario trajectories as units when available. Marginals alone need a dependence model. Drawing a member independently at every time or object changes relationships. Provide the dependencies a solver needs for joint scenarios, extremes, and common constraints under Chapters III and X.

Independently trained deep ensembles offer one way to estimate predictive uncertainty ([Lakshminarayanan et al., 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html)). Distinguish member disagreement, uncertainty within members, and observed reliability of the final distribution. Recheck under target distribution shifts ([Ovadia et al., 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html)).

### 9.5 Fuse rankings according to score comparability

Resolve candidate identities, duplicates, aliases, groups, and eligibility. Determine whether each list is complete, top-ranked only, thresholded, or scored over a restricted pool. This determines the meaning of absence.

Weighted scores or a learned combiner can preserve magnitudes when scores have comparable, verified meanings. Handle different conditions, missing scores, and scales. Rescaling all scores into one interval does not establish common quality semantics. When rank is more reliable than magnitude, reciprocal rank fusion sums contributions that decay with each candidate's rank across lists ([Cormack et al., 2009](https://doi.org/10.1145/1571941.1572114)). [Chapter II, §4.5](../formulation/candidates.md#45-check-complementarity-before-combining-retrieved-lists) gives the formula and customary smoothing parameter. The basic method weights sources equally. Specify smoothing and check list truncation. Compare explicit source weighting if reliability differs consistently.

Represent unretrieved, explicitly low-scoring, ineligible, and failed calls separately. Honor upstream missingness semantics and keep final candidates within the allowed pool. [Chapter II](../formulation/candidates.md) handles insufficient candidate coverage and [Chapter X](../system/interfaces.md) the retrieval and ranking interface.

### 9.6 Match elements before combining spatial, set, or structural predictions

Establish which elements refer to the same object, using shared coordinates, scale, time, labels, entity identifiers, or permutation mappings. Map different views or transformations back to a common space, retaining ambiguity and unmatched elements.

Choose field-specific aggregation once correspondence is reliable. Weighted Boxes Fusion groups overlapping detections and combines their coordinates using confidence weights ([Solovyev et al., 2021](https://doi.org/10.1016/j.imavis.2021.104117)). Check weights, matching thresholds, and confidence for the actual object density and errors.

Elementwise selection in sequences, graphs, sets, plans, or joint actions can create a combination no candidate proposed. Preserve links, order, counts, exclusion, conservation, and geometry from [Chapter III](../formulation/joint.md). Select whole outputs or compatible substructures, solve again with combined scores, or generate and repair. Prefer structural fusion when correspondence and constrained construction realize local complementarity in the complete output. If matching confuses identities or repair repeats most of the solve, compare selecting an intact answer. Include checking and repair costs.

### 9.7 Learn a combiner when the relationship is stable

Stacking supplies first-stage predictions to a second-stage learner that combines or corrects them, estimating constrained weights, conditional weights, a correction, or the final target ([Wolpert, 1992](https://doi.org/10.1016/S0893-6080%2805%2980023-1)). Match complexity to stable error patterns and available supervision. Consider stacking when strengths vary with identifiable conditions, fixed weights leave systematic errors, or relationships among outputs reliably improve the task. Check data volume, deployment inputs, and member version support.

Require base predictions that represent errors on new requests. Agree on the target, member outputs, permitted changes, costs and adoption criteria. For choices about who fits what and how to evaluate the combination, use [Chapter XI §3.5](../system/learning.md#35-fix-the-base-models-and-learn-to-combine-their-predictions). Check [§13.2](../system/credit.md#132-give-downstream-training-inputs-representative-of-actual-use) if training inputs may omit a source available in use or the deployed producers will change.

If weights depend on all realized predictions, all those predictions must be obtained. A gate that should skip calls in advance needs the routing design in Sections 5–6. With small samples, frequent updates, or weak evidence, retain an effective simple combination or single deployment.

### 9.8 Decide on actual dependencies, missing members, and maintenance

Consider different architectures, training data, modalities, or specializations and independent runs of one architecture with different initializations, data orders, or training randomness. Deep ensembles demonstrate useful variation from the latter in their settings ([Lakshminarayanan et al., 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html)). Check reproducible marginal contribution on the intended task.

Bagging, boosting, and internal expert layers belong to model design. Here the decision concerns aligning and using multiple runtime outputs and making the final decision. Repeated runs of one model still incur separate per-case costs.

Missing members can trigger weight renormalization, a missingness indicator for a learned combiner, a specified standalone model, or waiting. Establish conditions and quality for each branch. Timeout, low confidence, absent score, and zero have different meanings. Maintain linked versions for members, preprocessing, output definitions, weights, calibration, combiner, and fallback. Recheck relative quality, error dependence, and score scale after changes. Adopt the deployment when its measured gain pays for these dependencies and their upkeep. [Section 14](deferral.md#14-decide-whether-additional-responders-justify-their-full-costs) compares alternatives.

## 10. Coordinate generative outputs and agents through explicit responsibilities

**How should responders exchange, compare, and use their contributions to produce one result that meets the requirements?**

### 10.1 Distinguish complete answers, material for synthesis, and assigned outputs

When several LLMs can answer the same request, compare choosing one intact answer under Section 8. This preserves each candidate's argument, structure, or plan and avoids reconstruction. Add synthesis when candidates supply complementary facts, constraints, explanations, or local results that can be reliably aligned, checked, and combined into a new answer.

When participants retrieve information, construct candidates, check defects, revise, or calculate, specify their distinct products and dependencies under [Chapter X](../system/interfaces.md). A system may use both competition among complete answers and a division of labor. State which kind of complementarity each stage uses.

Here an *agent* accepts a defined runtime responsibility, uses authorized information or tools, and returns an artifact. Roles may call the same model, distinct models, rules, solvers, or specialists. Verify the relationship between the role and the actual capability on task evidence.

### 10.2 Synthesize aligned content into a new result

Identify what each input contributes, such as a complete candidate, claim, calculation, evidence fragment, diagnosis, or proposed revision. Align objects, times, units, premises, and constraints. Retain sources and present conflicting claims alongside evidence that can resolve them.

Use rules for clearly defined fields, select and reorganize supported passages, or use a generator for new prose. Programs, plans, and interdependent structures may need construction, execution, or another solve. Choose by the product and the checks available. LLM-Blender uses PairRanker to rank candidates and GenFuser to generate from selected candidates ([Jiang et al., 2023](https://aclanthology.org/2023.acl-long.792/)). Filtering low-quality or redundant material and synthesizing the remainder require distinct abilities and evidence.

Measure the contribution of the material brought together against the cost of additional input, generation, verification, and any new errors. Recheck new statements, connections, and constraints. More content or more consistent phrasing has value only insofar as the task calls for it.

### 10.3 Define each role's capabilities, visible information, and output

| Role | Inputs and capability | Deliverable |
|---|---|---|
| Propose candidates | Request, constraints, knowledge, and construction ability | Candidate, assumptions, grounds, and outstanding issues |
| Check facts or constraints | Claims, original sources, executable rules, or verification ability | Finding, scope, and identifiable failure |
| Propose changes | Current result, defect diagnosis, and conditions to preserve | Specific change linked to the problem |
| Compute or retrieve | Query, program, parameters, and authorized data interfaces | Original return, execution state, time, and source |
| Synthesize and deliver | Original requirements, valid candidates, checks, and unresolved disagreements | A deliverable of the agreed type or explicit further-processing state |

Combine roles as appropriate. If one capability can both generate and check effectively, compare different calls within one deployment. A specialized tool, source, or skill may justify another recipient.

Persona prompts may change emphasis. Judge a role on the valid candidates, reliable evidence, accurate diagnoses, or necessary execution it actually supplies. Merge or remove roles that only paraphrase or repeat judgments without a gain. Define reading permissions, shared history, time of assignment, and recipient. Measure performance under the actual information shown, since extra context can save work and influence judgment.

### 10.4 Choose independent proposals, one-way review, or layered synthesis

Obtain independent proposals from the original request when distinct solutions matter. Use proposal, check, and revision stages when repairing a known error. Section 7 determines whether a later responder sees the first answer. Here specify how to use the accumulated results.

Roles covering different dimensions can work in parallel and send outputs to a designated synthesizer. Specify whether to wait for every necessary input, continue when evidence suffices, or branch on missing inputs. These choices affect quality, expense, and tail latency.

Mixture-of-Agents separates proposers from aggregators. Each subsequent layer reads multiple previous-layer outputs, and one model can serve in several positions or samples ([Wang et al., 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5434be94e82c54327bb9dcaf7fca52b6-Abstract-Conference.html)). Check the benefit and reading cost of each layer. Evaluate an aggregator on preserving useful material, resolving conflicts, excluding errors, and honoring the original task. Generating good individual answers and synthesizing others' answers are distinct jobs. The model chapters handle internal mixture-of-experts parameters and training. Independently run agents have explicit interfaces and costs.

### 10.5 Use discussion or debate when participants can supply corrective evidence

Debate needs an analyzable disagreement and reasons, counterexamples, computations, or evidence capable of changing the judgment. Identify the target error, proposer, challenger, verifier, and authority to accept a change. Participants may answer independently, exchange feedback, and revise, or a checker can question specific claims for the original author to address. Retain the evidence for changes and portions of the earlier answer that still hold.

[Du et al. (2024)](https://proceedings.mlr.press/v235/du24e.html) report gains on their factuality and reasoning tasks from multiple rounds of reading, critique, and revision. In comparisons primarily using GPT-3.5, [Smit et al. (2024)](https://proceedings.mlr.press/v235/smit24a.html) found that original debate protocols did not consistently outperform methods such as self-consistency. Some configurations improved after protocol changes, including adjustments to participants' inclination to agree. Match a conclusion to the model, task, and actual exchange.

Compare independent answers followed by selection, generation with checking and repair, one stronger deployment, and the complete debate procedure. Identify new valid evidence, corrected errors, and propagated misunderstandings. Include all rounds and the stopping rule.

### 10.6 Retain source evidence, unresolved disagreements, and the accepted version

Shared state should carry original requirements, object and time, constraints, current artifact, check status, and unresolved issues. Link claims to source records, execution results, or conditions of derivation. Track a shared original source when several agents repeat it. Repetition adds no independent source coverage. Retain conditions, exceptions, numbers, and uncertainty through paraphrase and compression.

Parallel agents may use different versions. On receiving a change, record its base version, affected content, surviving checks, and required rechecks. Keep proposed changes separate from accepted revisions and assign responsibility for the current version. Resolved discussion can be compressed into findings and traceable evidence. Keep consequential disputes and failures visible. [Chapter XII](../inference/retrieval.md) handles context selection and compression, and [Chapter X](../system/interfaces.md) defines state interfaces.

Refer questions that require new records, measurements, or external action to [Chapter XVI](../interaction/history.md) with the evidence so far. Distinguish an agent's suggestion, a tool's actual return, and a change that has occurred in the world.

### 10.7 Assign authority to accept revisions and end collaboration

A rule, solver, learned selector, synthesizing agent, or authorized expert can make the final judgment if it can apply the task standard. Define what it receives, how it handles conflict, and what it returns. Verify that a change fixes its target and preserves affected dependencies across the complete answer before replacing the current candidate. Retain a valid fallback version.

Stop when required artifacts and checks are complete, the quality condition is met, the expected value of further work is too small, or the budget ends. [Chapter XIII](../inference/reuse.md) sets compute and stopping budgets. Specify who chooses what to deliver at that point and who owns unfinished work. Agreement, repetition, or the end of argument can indicate stability. Task checks and quality evidence determine delivery. Refer unresolved mandatory conditions to an authorized branch in Sections 11–13.

### 10.8 Retain collaboration on its added contribution and full cost

Start with the minimum necessary roles, such as a responder and a capable checker, or complementary proposers and a synthesizer. Name the limitation each added member, stage, or round should improve and how that improvement will be recognized.

Include generation, reading other answers, tools, transfer, state preparation, comparison, synthesis, and final checks. Repeatedly reading the full history increases communication volume. Serial dependencies increase waiting and parallel calls consume concurrent service capacity. Compare under the real request distribution and deadlines.

Stable rules, recurring checks, or high-quality results available offline may become deterministic components, training records, or distillation supervision. Chapters VIII, IX, and XI address reuse and learning. [Section 14](deferral.md#14-decide-whether-additional-responders-justify-their-full-costs) compares runtime collaboration and single deployments. Record entry conditions, contribution of each role, use of its artifacts, resolution of missing or conflicting results, and when delivery occurs. Retain the arrangement when it reliably improves required quality at full cost, with conditions for revisiting it.
