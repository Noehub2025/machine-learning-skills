# Compare alternatives and decide whether to switch

Chapter I · [§1](feasibility.md) · [§2–3](support.md) · [§4–5](families.md) · **§6–8**

Check the update cycle and cost in §6 when delivery is at risk. For a recommendation use §7.1. Match the comparison to the claim in §7.3 and check the adoption criteria in §7.4.

[6. Include updates and operating costs in selection](#6-include-updates-and-operating-costs-in-selection) · [7. Use the comparison to decide whether to switch](#7-use-the-comparison-to-decide-whether-to-switch) · [8. Record the choice and the conditions for review](#8-record-the-choice-and-the-conditions-for-review)

## 6. Include updates and operating costs in selection

### 6.1 Identify what changes and how quickly the system must respond

Distinguish event time $t_e$, label availability $t_y$, completion of a new state incorporating the label $t_s$ and activation $t_p$. For updates in this order,

$$
t_p-t_e=(t_y-t_e)+(t_s-t_y)+(t_p-t_s).
$$

The first delay concerns outcome availability. The second includes waiting for a batch, preparing data and fitting or maintaining an index. The third includes verification, release and switchover. If the first dominates, faster fitting cannot make the outcome available earlier.

| What changes | First approach | What could change the decision |
|---|---|---|
| Fresh inputs with stable semantics and relationships | Supply the latest eligible inputs to the existing fit. | Consider faster retraining if errors still grow systematically with model age. |
| Newly observed similar outcomes are valuable | Update the reference set on label arrival and review parameters less often. | Index lag, poor coverage or the serving cost of updates offsets the gain. |
| Many examples indicate changing coefficients or prevalence | Compare incremental linear updates, periodic batch fitting and recalibration where appropriate. | Loss of discrimination differs from a shifted probability level. Probability correction alone may leave ranking impaired. |
| Relations, category codes or representations change | Rebuild dependent state. Check indices, calibrators and output rules. | Incompatible vectors or obsolete corrections can invalidate independent updates. |

Replay the state available under each schedule at identical historical prediction times. Compare quality by model age. Separate the benefit of new labels from the cost of more computation. A faster candidate still cannot use pending labels. See [Google's Rules of Machine Learning, rules 8, 29 and 37](https://developers.google.com/machine-learning/guides/rules-of-ml) on freshness and consistency between training and serving.

### 6.2 Estimate scale, then measure the limiting stage

For a single query, let $p$ denote input dimension, $s$ the nonzero count, $C$ the number of linear scores, $B$ the trees actually traversed, $d_b$ the tests in tree $b$ and $N$ the candidate reference vectors. These estimates exclude shared feature extraction, queuing and transfer.

| Procedure | Main work per query | Additional measurements |
|---|---|---|
| Sparse linear model | $O(Cs)$ for sparse dot products | Memory for vocabulary, encoding, coefficients, training state and copies during conversion |
| Constant-leaf tree ensemble | $\sum_{b=1}^{B}d_b$ tests in ordinary traversal plus leaf aggregation | Nodes, training bins and buffers. Check physical tree count and leaf width for multiple classes. |
| Exact neighbors on dense vectors | $O(Np)$ for exhaustive distances plus selection of the nearest $k$ | Vectors, labels, temporary distance storage, updates and filters |
| Indexed neighbors | Depends on index, search parameters, distribution and filters | Build and rebuild times, delay until updates are visible, resident and switchover memory and fallback at low coverage |

A binary symmetric tree of depth $d$ uses one test per level. Its $d$ test results form a leaf index without following a separate child pointer at each level. The regular access pattern can help vectorization, but a complete leaf table has $2^d$ positions. Depth, output width and category tables all affect the data accessed. Measure cache effects and latency at the intended batch size.

Actual latency depends on cache, batching, threads, device and implementation. For approximate retrieval, fix the distance and prediction rule first. Measure neighbor recall, final quality and serving costs separately. Changes in neighbor identity need not translate proportionally into task errors.

Measure at least four stages.

| Stage | Measurement boundary |
|---|---|
| Candidate development | Feature generation, tuning, validation, failed trials and timeouts. Separate resource consumption from elapsed time. |
| Scheduled update | Refitting, calibration, index construction, verification and release. Check peak memory while versions coexist. |
| Normal operation | On target hardware with fixed traffic, concurrency and batch size, measure end-to-end latency quantiles, throughput at the latency limit and peak memory. |
| Low coverage and failures | Frequency, quality and latency for missing inputs, empty retrievals, timeouts, cache misses and fallback requests |

Express expenses over the same horizon $H$ in a common unit.

$$
C_H=C_{\mathrm{setup}}+\sum_{j=1}^{U_H}C_{\mathrm{update},j}
+C_{\mathrm{serve},H}+C_{\mathrm{storage},H}.
$$

Use disjoint accounting boundaries for setup, $U_H$ updates and ongoing costs. For replacement, identify remaining migration and parallel operation costs separately. Exclude unrecoverable past development expenses from prospective decisions. Check peak memory, deadlines and tail latency against their individual limits.

[MLPerf Inference](https://doi.org/10.1109/ISCA45697.2020.00045) distinguishes offline throughput from server workloads. The [scikit-learn performance guide](https://scikit-learn.org/stable/computing/computational_performance.html) treats batch, single prediction and feature extraction costs separately. Batch time divided by batch size measures amortized time. Measure individual requests under concurrency to estimate latency. Summing stage-specific 95th percentiles generally gives the wrong end-to-end percentile.

In a serial procedure, suppose the predictor accounts for fraction $a$ of mean time. Accelerating it by a factor $r$ with all other durations unchanged gives an overall speedup of

$$
S=\frac{1}{(1-a)+a/r}.
$$

For $0\le a<1$, this cannot exceed $1/(1-a)$. If insufficient, investigate larger costs in extraction, encoding or retrieval. The calculation does not predict queuing, overlapping parallel work or tail latency.

[Hu et al. (2022, §6.5)](https://arxiv.org/abs/2206.02127) report a median of 3.25 milliseconds and a 95th percentile of 4 milliseconds for Uber's arrival time **prediction postprocessing service**. These figures exclude portions of the end-to-end procedure from route calculation to response.

## 7. Use the comparison to decide whether to switch

### 7.1 Identify the strongest feasible alternative

Keep the current predictor as a reference if it still meets requirements. If that predictor is old and the proposed replacement uses fresh data, distinguish two comparisons.

- **Value of deployment.** How would the proposed release change final quality and cost relative to the running system?
- **Value of changing models.** Could a sensibly configured version of the existing family, updated at the same information cutoff, achieve similar results?

The first informs deployment. The second tests whether a smaller change would suffice. If a refit of the existing family improves on production and can ship on time, use that refit when assessing a change of family.

**Identify the evidence that separates the candidates.** For each feasible alternative, ask where it could improve on the leading candidate. Choose the strongest challenger under the project's objective and operating limits. A property that favors both methods can justify considering them together. It cannot establish their order. Use the following sequence when several methods fit the observed relationships.

1. **Use comparable project results first.** Check which procedures actually faced the same prediction requests, information limits and operating budget (§7.3). Compare the delivered metric, required subgroups and measured cost. A win over a common baseline on different cohorts leaves the relative performance of the two challengers unresolved. Reuse a comparison that already meets the decision criteria in §7.4.
2. **Locate the cases where the methods should differ.** Identify a prediction error that one method could correct and explain why the alternative might leave it in place. Check the frequency and consequence of those cases in the target population, the independent training evidence for the proposed correction and its effect elsewhere. For an additive loss, weight each group's loss difference by its target share. For a metric defined over a list or population, recompute the metric on the complete evaluation units. Give priority to a difference large enough to affect the decision, including a mandatory subgroup limit.
3. **Make a provisional choice when direct evidence is incomplete.** State which observed pattern favors the leading candidate, what must still be true for it to win and which observation would favor the alternative. If the available evidence fits both explanations equally well, identify the unresolved comparison. When a forecast is required, give the expected winner under an explicit assumption, with the reason for that assumption and the condition that would reverse the forecast. Use §7.2 for evidence from comparable tasks.

For example, curvature alone can justify both a regression with nonlinear terms and a tree ensemble. First inspect held-out errors after fitting the regression with the relevant single-feature terms. If the error associated with one field still changes direction across values of another field, check that pattern across independent sources. Where the design permits interactions, a few repeatable combinations favor testing explicit terms. Many well-supported conditional boundaries that the chosen terms miss favor testing an ensemble that satisfies the same constraints. If the residual pattern disappears with the single-feature terms, the original curvature gives little reason to pay for the more complex procedure.

The following comparisons start from evidence available before a direct trial.

| Evidence | Provisional preference | Strong comparator and rationale | Most informative next check |
|---|---|---|---|
| Multiple conditional boundaries in mixed fields, repeated category combinations across sources | CatBoost with limited category combinations | Existing regularized regression with selected bases may achieve similar quality at lower cost if univariate curvature dominates. | Match entities and periods. Check rare combinations and new levels separately. |
| Features capture major trends justified beyond observed boundaries | Ridge with the known trend | Boosted corrections can retain the trend while correcting local bias within support. | Test interior and boundary regions separately for tradeoffs. |
| Useful local partitions but unstable single-tree predictions | Random forest | Boosting may correct persistent conditional bias more effectively than further averaging. | Resample independent sources. Check stability and signed errors in the same subgroups. |
| Reliable neighborhoods in a fixed representation and fast access to new results | Neighbor prediction with an explicit fallback | An incremental regularized linear model avoids index maintenance if global separation suffices. | Replay both schedules at the same times. Check empty retrievals, label delays and index costs. |

If only one candidate meets the constraints, document the exclusion. Otherwise distinguish **the model expected to perform best** from **the comparison worth running first**. Test the uncertain premise most likely to reverse the decision at the lowest practical cost. A representative memory test can rule out a design before full tuning. An inexpensive feasibility check gives no estimate of relative prediction quality. Retain a feasible incumbent until the proposed switch meets §7.4.

### 7.2 Assess the scope of external evidence

Use relevant public results to prioritize candidates when the project lacks local comparisons. Check representations, populations, splits, metrics and how many models entered tuning and prediction.

| Study | Implication | Limits |
|---|---|---|
| [Grinsztajn et al. (2022, §§3.1–3.3, Figures 1 and 5)](https://papers.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf) | Consider tree ensembles early on medium-sized tables with meaningful coordinates. Rotation experiments in numerical classification show that orientation can affect relative performance. | The study excluded some tasks with competitive simple models and restricted dimensionality, cardinality and missingness. Transfer to sparse text or arbitrary embeddings is uncertain. |
| [McElfresh et al. (2023, Table 1)](https://papers.neurips.cc/paper_files/paper/2023/file/f06d5ebd4ff40b40dd97e30cee632123-Paper-Datasets_and_Benchmarks.pdf) | On the 104 classification datasets summarized in the conference paper, average ranks were 5.06 for CatBoost, 11.31 for linear models and 12.96 for neighbors. Both latter methods ranked first on some tasks and eighteenth on others. | Accuracy was primary. The table excluded tasks with many timeouts or memory failures. Average rank cannot estimate a project's error difference. |
| [Erickson et al. (2025, TabArena v0.1, §§2–3)](https://papers.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf) | CatBoost ranked near the top under conventional tuning on 51 tasks with independent, identically distributed samples. Allowing ensembles across configurations changed some rankings. | Ordinary models still averaged fold predictions after selecting one configuration. One default and 200 random configurations per conventional method could take different times. Single-fit quality and single-model serving latency remain open. |
| [Rubachev et al. (2025, TabReD, Table 4)](https://proceedings.iclr.cc/paper_files/paper/2025/file/571799482291411607c54984153190b0-Paper-Conference.pdf) | Across eight tasks, the authors' mean relative improvement for XGBoost over a multilayer perceptron was 2.02% under random splits and 0.91% under temporal splits. | These cross-task estimates are relative changes. They are neither percentage points of area under the curve nor a forecast of what temporal splitting will do in every project. |

Absent stronger evidence, these results support a suitable gradient boosting implementation as a leading candidate for small to medium heterogeneous tables. For new entities, future periods or classification on fixed representations, first consider evidence matched to those groups, periods or representations. Dependable project results under target conditions take precedence over average benchmark ranks.

### 7.3 Match the comparison to the question

| Question | Hold fixed | Allow to change |
|---|---|---|
| Which procedure should run? | Available information, target requests, output requirements, evaluation, constraints and budget definition | Suitable encoding, model, fitting, stopping, updates and fallback for each |
| What does the downstream predictor contribute? | Actual features, history and evaluation cases | Predictor and necessary settings. Identify any representation change that broadens the comparison. |
| Does a relationship help? | Implementation, inputs, objective and roles of data as far as possible | Permit or restrict the relationship. Reselect relevant penalties and fitting duration. |
| Does an update or index change help? | Historical request stream, actual label arrival times and output rules | One schedule, retrieval implementation or serving setting under investigation |

Use suitable transformations for each complete procedure. Sharing an input matrix designed for one interface can make lost information look like a model weakness. A direct comparison can justify choosing one complete procedure. If the proposed intervention depends on a particular explanation, identify the competing explanation and vary the component that makes their predictions differ. State what result would favor each. To order several candidates, report only the comparisons supported under common conditions. A comparison that settles the next experiment can leave the remaining candidates unordered.

1. **Give each candidate a credible starting point.** Couple feature scales and penalties for linear models, leaf support, rate and stopping for boosting, tree complexity and randomization for forests, and distance, neighborhood size and weights for neighbors.
2. **Use actual budgets.** At fixed hardware and time limits, record the best feasible configuration and validation result reached at each budget point. Equal trial counts can give unequal opportunities when trial costs differ. Include failed attempts in the cost of reaching a given quality.
3. **Keep failures visible.** Record timeouts, memory failures, missing predictions and fallbacks. Include all required cases. Where a comparison is restricted to tasks completed by all candidates, identify exclusions and their causes.
4. **Separate selection from final evaluation.** Preprocessing, tuning, stopping, calibration and data-dependent thresholds can all exploit labels. Evaluate frozen results on an independent holdout or repeat selection inside each outer split. Repeated revision against final results weakens their independence.

An independent comparison of two frozen versions estimates differences on new requests. Future refits and reselection introduce additional variation. For ongoing updates, replay each procedure's fitting, release and prediction at matched historical times and aggregate under the evaluation plan.

[Cawley and Talbot (2010)](https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf) examine overfitting of finite-sample selection criteria. [Varma and Simon (2006)](https://doi.org/10.1186/1471-2105-7-91) show the bias that can arise when cross-validation serves both tuning and performance reporting. Even accurate estimates for fixed configurations can yield an optimistic best score after selection.

### 7.4 Decide from practical differences and uncertainty

For current design $A$ and proposed replacement $B$, define improvement in a loss by

$$
\Delta=R_A-R_B.
$$

Then $\Delta>0$ favors $B$. For a metric to maximize, use $M_B-M_A$ to preserve the direction. For a decomposable loss, pairing the same evaluation units preserves the correspondence in case difficulty.

$$
\widehat\Delta=
\frac{\sum_i w_i\{\ell(y_i,\hat y_{Ai})-\ell(y_i,\hat y_{Bi})\}}
{\sum_i w_i}.
$$

Use the agreed units $i$ and weights $w_i$. For equal entity weights aggregate within entities first. For metrics involving entire candidate sets, class denominators or sample order, recompute paired differences under the original rule. Account for group and time dependence. Scores from folds with overlapping training sets cannot generally serve as independent replicates. See [Bengio and Grandvalet (2004)](https://www.jmlr.org/papers/v5/grandvalet04a.html).

**Preserve pairing and dependence.** Use the independent units and uncertainty procedure established by the validation plan. If they are unresolved, use `ml-design-validation` to choose them. For bootstrap intervals, preserve the specified resampling unit. Recompute the metric difference for each replicate.

- For approximately independent, identically distributed entities with dependent observations inside each, use a [cluster bootstrap](https://doi.org/10.1111/j.1467-9868.2007.00593.x). Draw $G$ entities with replacement from $G$ entities. Keep all records and multiplicities of selected entities. Use the same draw for both procedures and retain the original entity or record weighting.
- For an approximately stationary loss difference series with decaying dependence, consider a [block bootstrap](https://doi.org/10.1214/aos/1176347265). Resample paired contiguous blocks in order within each block. Check sensitivity to block length. For substantial structural change, replay chronologically and report periods before and after separately.

More resamples cannot add independent entities or effective time blocks. Reconsider the resampling unit and metric under shared time shocks or strong clustering of rare events. Resampling fixed predictions quantifies evaluation sample variation only. Evaluate refitting separately.

Before inspection, specify the minimum improvement $\delta$ worth switching for, tolerable quality difference $\varepsilon$ and subgroup deterioration limits. Derive them from the metric and costs. No universal percentage applies. If the evaluation yields a valid interval $[L,U]$ for the difference, consider these conservative criteria. Otherwise apply the project's other accepted evidence standards. A point estimate cannot stand in for an interval.

Exclude confirmed violations of hard requirements or subgroup minima. For unresolved feasibility, defer switching under §1.2. Apply the row matching the prespecified objective to candidates that pass.

| Purpose | Evidence for switching | Other results |
|---|---|---|
| Improve quality by more than $\delta$ | $L>\delta$. Once the complete procedure has demonstrated the gain, attribution can be studied separately. | $U\le\delta$ does not justify switching for gain. $L\le\delta<U$ remains inconclusive. |
| Simplify at practically equivalent quality | The entire interval lies inside the equivalence region and migration reduces maintenance, update or serving costs. | Crossing either boundary leaves equivalence unestablished. For a clear difference use the prespecified quality objective. |
| Reduce costs while losing less than $\varepsilon$ in quality | $L>-\varepsilon$ and demonstrated net savings. Noninferiority suffices. | $U\le-\varepsilon$ fails the requirement. $L\le-\varepsilon<U$ leaves unacceptable deterioration possible. |

For $-\varepsilon<L\le U<0$, quality is lower but within tolerance. This can justify cost savings without a quality claim. Two-sided equivalence within $(-\varepsilon,\varepsilon)$ requires both $L>-\varepsilon$ and $U<\varepsilon$. Failure to detect a significant difference is insufficient.

Use `ml-design-validation` to account for selection and multiple comparisons when several candidates or subgroups affect adoption. Apply the agreed criteria here. See [Benavoli et al. (2017)](https://www.jmlr.org/papers/volume18/16-305/16-305.pdf) on regions of practical equivalence. The table proposes engineering decision criteria. Use inference appropriate to the project's evaluation design.

### 7.5 Apply the criteria to two selection problems

The metrics, schedules and groups below are specific to the stated requirements.

> **Authorship attribution across prompts**
>
> Predict which known author wrote a text on a new prompt. Hold out prompts, evaluate [macro recall](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html) and limit total offline processing time. Prompt identity determines the split and need not be available at prediction time.
>
> With sparse character $n$-grams, start with a linear support vector machine that combines evidence from recurring local patterns. Compare regularized logistic regression on the same features. Fit vocabulary and corpus weights on the appropriate training partition. Tune regularization and class weights for both.
>
> Average author recalls equally over the included authors. Give true counts by author, the rule for zero denominators and total processing, vectorization and prediction time. If frozen embeddings are available, compare linear and neighbor prediction on identical vectors as in §4.4. Switch for quality only if total time is within budget and independent improvement exceeds the prespecified margin.

The [PAN 2019 cross-domain authorship evaluation](https://ceur-ws.org/Vol-2380/paper_264.pdf) used character trigrams with a linear support vector machine and rejection. It allowed unknown authors. Representation effects also vary across text tasks. [Wang and Manning (2012, Tables 3 and 4)](https://aclanthology.org/P12-2018.pdf) reported that adding word bigrams to a linear support vector classifier raised IMDB accuracy from 86.95% to 89.16% but reduced BbCrypt accuracy from 98.3% to 97.7%. Neither result estimates macro recall across prompts.

> **Batch duration with a reference estimate**
>
> Predict batch duration before work begins. The scheduler supplies a reference duration $b$ at prediction time. Update the model weekly and evaluate mean absolute error across eligible batches starting in the next calendar month. A variant is a combination of product specification and process route. Classify it as unseen if absent from that prediction's training window.
>
> If $b$ captures the main trend, prioritize additive correction. Retain the unchanged estimate and compare direct prediction with the same information. Target the conditional median with [linear quantile regression at 0.5](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html) or boosting with absolute loss. For a forest, estimate the median from the conditional response distribution ([Chapter VI §6](../forests/quantiles.md#6-estimate-conditional-response-quantiles-with-forests)). Averaging the medians of individual leaves can give a different value ([Chapter VI §4.4](../forests/output.md#44-separate-the-split-criterion-leaf-estimate-and-forest-output-in-regression)). At each historical update, use only final durations available then. Recent completed batches can overrepresent short durations. Check the unfinished fraction by start cohort and compare with cohorts that have complete follow-up.
>
> Reconstruct weekly fitted states and scheduler versions. Add corrections back to $b$ and compare errors on matched batches in the original time units. Report unseen variant counts and errors, weekly update time and prediction latency. Include fallbacks for unavailable references. If the system withdraws $b$, use an independent design under §5.1.

## 8. Record the choice and the conditions for review

Stop when the evidence supports the next decision. Preserve unresolved conditions and identify which choices depend on them.

| Evidence | Decision | Reconsider when |
|---|---|---|
| Current predictor feasible, replacement has only a potential structural advantage or uncertain independent gain | Retain the predictor. Compare only if resolving the uncertainty has practical value. | Comparable independent evidence arrives or quality, latency or update requirements change. |
| Errors concentrated in a few identifiable inputs or settings | Correct fields, bases, fitting or output processing and preserve verified components. | The same error persists after correction. Compare other families then. |
| Alternative meets the switching criterion in the target population at full cost | Replace the predictor and review calibration, thresholds and downstream components that use old scores. | Refitting, load changes or a shift in critical groups occurs. |
| Explicit need for group sharing, restricted interactions, a specialized similarity or executable rules | Take the strongest ordinary comparator to [Chapter VIII §1.2](../specialized/selection.md#12-hold-simpler-methods-to-the-same-requirements). | Evidence fails to support the special assumption or gains fall short of costs. |
| Representation removes necessary distinctions, or new categories require distinctions unsupported by attributes, history or a population fallback | Return to feature design. Specify what to restore and how to test it. | Repeat affected comparisons on the same target cases when revised features become available. |
| Critical input unavailable, essential region unsupported or costs dominated by another component | Revisit information sources, prediction scope, representation learning or division of work. | Inputs, outputs or resource limits change. Recheck feasibility. |

Keep enough information for another engineer to verify the decision and resume when assumptions change.

| Record | Include |
|---|---|
| Task and scope | Subject, timing, available information, output, population, evaluation unit and important subgroups |
| Feasibility | Verified hard constraints, exclusions with reasons and outstanding interface or resource checks |
| Leading candidate | Family, implementation and version, representation, fitting and updates, final prediction and fallback. Identify the project observation that favors this choice, the assumption behind the expected advantage and the affected requests. |
| Strongest feasible alternative | Viability of the current model, conditions favoring the alternative and the most discriminating observation |
| Evidence and uncertainty | Data and evaluation versions, paired results, differences and uncertainty, hardware, workload and total cost. Distinguish measurements, estimates and literature-based hypotheses. |
| Current decision | Retain, revise locally, replace, provisionally select or redesign. State the supporting evidence. |
| Next check | Most informative comparison, criteria for switching and retention, affected fitted state and downstream results |

Use the selected method to specify the fit, operating limits and conditions for revision. If a comparison gives an unexpected result, locate the first discrepancy with [Chapter XII §1.3](../diagnosis/triage.md#13-find-the-first-comparison-by-symptom) before revising the recommendation.
