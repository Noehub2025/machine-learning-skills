# Separate explanations and locate a failing stage

Chapter XII · [§1–2](triage.md) · [§3–4](discrepancy.md) · [§5–6](fit.md) · **§7–8** · [§9–10](change.md) · [§11–12](resources.md)

Choose a comparison that can distinguish the explanations. For a list, multiple outputs, a retrieval system or a stack, locate the first loss of information in §8.

[7. Design comparisons that rule out competing explanations](#7-design-comparisons-that-rule-out-competing-explanations) · [8. Diagnose ranking, multi-output, retrieval and multistage prediction systems](#8-diagnose-ranking-multi-output-retrieval-and-multistage-prediction-systems)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0.

## 7. Design comparisons that rule out competing explanations

### 7.1 Which decision could the comparison change?

An incumbent linear model underestimates duration for a new order type. Engineers find concentrated residuals on large batches of hard material and propose boosted trees. Consider three possible explanations and choose a low-cost observation that could change the decision.

| Explanation | What to hold fixed and vary | Expected if correct | Evidence against |
|---|---|---|---|
| The hardness field changed from a raw value to a grade. | Freeze the original model, reconstruct hardness under the former definition for the same orders and replay through original-unit output. | Differences concentrate on recoded orders. Correct reconstruction sharply reduces underestimation. | Old and new encodings and actual model readings agree on affected requests. |
| The objective favors typical duration while scheduling depends on total duration. | Fix sample, representation and feasible model class. Estimate median and mean separately. | Using the mean reduces aggregate bias in high-dispersion groups. Absolute error may persist. | Both fits deliver nearly identical quantities with a gap far smaller than the original discrepancy. |
| Main effects miss an interaction. | Fix target and information. Add one prespecified, permitted interaction to the linear model. Compare a tree that respects the same restrictions. | A simple extension using existing inputs reduces subgroup error, with gains persisting on new batches. | On adequately supported fresh batches the interaction misses its planned gain. Errors concentrate on an unrecorded process step. |

The last column addresses only the stated explanation. One unsuccessful product feature cannot rule out all nonlinearities. For an unrecorded process, compare on independent records where it can be verified. If known only after the event, the process helps locate an information gap but cannot serve as a live input. Seek a proxy available at the time or reconsider the promised precision.

**Prioritize comparisons with consequences.** If raw records allow lossless recovery of the old definition and the original model remains reliable on similar unchanged requests, repair the mapping first. If that explains little of the total error, keep the repair and investigate the remainder. When every feasible outcome implies the same action, distinguishing the causes need not delay recovery. Investigate separately later if needed to prevent recurrence.

### 7.2 How can a failure requiring two simultaneous changes be tested?

Let $L_{ab}$ be mean loss on the same requests using input procedure $a$ and prediction procedure $b$, where 0 denotes old and 1 new. If all four combinations are valid, compute

$$
I=(L_{11}-L_{01})-(L_{10}-L_{00}).
$$

This measures how the effect of switching inputs differs between prediction procedures on the prespecified loss scale. Relative error or a different operating cost changes the interaction. The [National Institute of Standards and Technology engineering statistics handbook, §5.2.1.2](https://www.itl.nist.gov/div898/handbook/pri/section2/pri212.htm) explains why changing one factor at a time can miss interactions.

**Arithmetic check.** Sensor smoothing and alert threshold can change independently. Both smoothers retain the same units, raw data permit recalculation and alerts leave true outcomes unchanged.

| Mean cost per batch | Old threshold | New threshold |
|---|---:|---:|
| Old smoothing | 0.10 | 0.09 |
| New smoothing | 0.08 | 0.17 |

From the old configuration, changing smoothing alone saves 0.02 and changing threshold alone saves 0.01. Switching both costs an extra 0.07. Here $I=(0.17-0.09)-(0.08-0.10)=0.10$. From the failing combination, reverting only the threshold saves 0.09 and reverting only smoothing saves 0.08. Find requests that new smoothing puts just on the wrong side of the new threshold. Use safety constraints, reversibility and independent evaluation to decide which change to keep. Four means alone cannot locate an error in a smoothing formula.

If an encoder and index must match and the same vocabulary positions denote different categories, hybrid configurations yield meaningless numbers. Check the interface with a semantically verifiable input and choose between compatible complete procedures. Further isolation may require rebuilding both indexes in shared coordinates or introducing a common interface. Redefine the comparison accordingly. Missing cells are unknown, never zero loss by default.

### 7.3 What uncertainty can the same requests quantify?

Specify the intended generalization. Sharing all evaluation records removes some variation from request difficulty. Use genuinely independent units. For two fixed fits, compute $D_i=\ell_i^{\rm new}-\ell_i^{\rm old}$ over $n$ independent, identically distributed, equally weighted evaluation units with finite second moments. For $n>1$, estimate the mean difference and standard error by

$$
\bar D=\frac1n\sum_iD_i,\qquad
\widehat{\operatorname{se}}(\bar D)=
\sqrt{\frac{\sum_i(D_i-\bar D)^2}{n(n-1)}}.
$$

Taking differences before estimating variation preserves the covariance of the two results on each request. Even at equal total loss, report directions, affected counts, worst changes and cost contributions. A few high-loss requests can make a normal approximation poor. Verify them individually and examine sensitivity to removing one independent source.

| Question | Vary | Variation still unmeasured |
|---|---|---|
| Which of two files in hand performs better? | Fix files and policies and pair on new eligible requests. | Different training samples, randomization or selection procedures |
| How much would another fit on the same data change? | Fix data and pair reruns of both algorithms using the same seed list. | Changes after obtaining new training data |
| Should the next release use this training procedure? | Move the cutoff successively. Repeat sample generation, selection, refitting, calibration and evaluation in the next window. | Unseen environments and policies. Overlapping windows also induce dependence. |
| Which policy costs less under shared resource allocation? | Replay complete shifts, preserving competitors, order and remaining capacity. | Potential outcomes under unobserved actions and cross-shift backlogs |
| Is a service migration worthwhile? | Alternate complete procedures under the same arrival sequence and resource allocation. | Untested hardware, cold starts, concurrency levels and failure paths |

Use the resampling unit in the validation plan. If independence across units or the choice of time blocks is unresolved, consult `ml-design-validation`. When factories are independent sampling units and requests within them are dependent, resample whole factories. Retain every request and both procedures’ results for each request in a selected factory. For a per-order mean, divide resampled total loss by total orders each time. Give factory means equal weight only for a per-factory mean. For time-dependent data, use the agreed temporal design. Where block resampling is justified, check sensitivity to block length. Examine nonoverlapping future windows separately. With two factories, extensive resampling cannot create independent factories. Restrict conclusions to those observed and report each separately.

[Bengio and Grandvalet (2004)](https://www.jmlr.org/papers/v5/grandvalet04a.html) show that no variance estimator of $K$-fold cross-validation is unbiased for every distribution in general. Folds share training data, making the standard deviation across folds divided by $\sqrt K$ potentially unreliable. [Bates, Hastie and Tibshirani (2024)](https://doi.org/10.1080/01621459.2023.2197686) analyze differences between what cross-validation estimates and the error of a particular fit in settings including ordinary least squares. For a decision to release a specific file, retain direct evidence on independent requests.

### 7.4 Why keep two budget comparisons?

**To isolate a mechanism, fix unrelated work.** When testing the value of an interaction, preserve data, loss and evaluation unit. For variables on different scales, first align what the penalty constrains. Adjust coupled settings together and explain why. Otherwise an apparently isolated parameter change can simultaneously alter regularization, effective sample support and attainable numerical precision.

**For adoption, restore actual limits.** Give the incumbent and strongest feasible alternative comparable opportunities to tune. Under equal total budgets compare trials completed, performance achieved and compliance with hard limits. For an explicit quality floor, also compare fitting, query, update and manual handling costs required to stay above it consistently. Section 8.6 contrasts equal capacity per output with equal budgets across all outputs. Section 11 applies the same distinction to training parallelism.

**Separate discovery, selection and acceptance.** Search development data for weak groups and settings. Retain screened configurations, failures and selection criteria. Freeze the procedure and evaluate on new data excluded from discovery. Repeatedly consulting the same data to retain changes can overstate final gains even with paired errors each time. See [Cawley and Talbot (2010)](https://www.jmlr.org/papers/v11/cawley10a.html) on overfitting a selection criterion and [Bouthillier et al. (2021, Figure 2)](https://arxiv.org/abs/2103.03098v1) on sources of variation including sampling and initialization. If a particular sample draw drives variation, changing only the seed for fitting leaves that source unexplored.

Beyond mean performance, test operationally relevant conditions such as new factories, interrupted history, minority classes, high load and inputs requiring fallback. [D'Amour et al. (2022)](https://www.jmlr.org/papers/v23/20-1335.html) show how predictors with similar routine holdout performance can behave differently elsewhere. As an example outside conventional modeling, [Koh et al. (2021, supplementary Table 5)](https://proceedings.mlr.press/v139/koh21a/koh21a-supp.pdf#page=17) report that in image classification split by hospital, accuracy of the empirical risk minimization baseline on the held-out test hospital had a standard deviation of 6.4 percentage points across ten random repetitions. This number applies only to that baseline and hospital. The transferable design varies the source as well as repeating the fit.

### 7.5 Is a causal explanation still necessary when evidence supports action?

If adding an interaction lowers training loss alone, run an independent equal-budget comparison next. If the alternative delivers its prespecified gain on independent cohorts within all hard constraints and at acceptable operating cost, the evidence can justify replacement. If model family, representation and tuning budget changed together, attribute the gain to the entire procedure. Further isolation matters when future reuse, audit requirements or incident prevention depend on a specific mechanism.

Conversely, identifying a unit conversion as the reason for low scores still leaves recovery to verify separately. Capacity, data coverage or write state may also be impaired. Section 12 shows how to record both judgments.

## 8. Diagnose ranking, multi-output, retrieval and multistage prediction systems

A request often involves several models. Upstream procedures determine which candidates, scores and histories reach later stages. Comparing only the records retained by each release can omit difficult cases filtered out by the new one. Fix incoming requests. Track identifiers before and after every filter, then pass different versions of intermediate results downstream. Specify which substitutions restored each result and which combinations the actual system cannot run.

### 8.1 Why can more candidates lower the top-one hit rate?

Consider compound identification by molecule. If several spectra for one molecule produce a single candidate list deduplicated by compound identity, count the molecule once. Combine evidence across spectra under the agreed rule, then check whether the correct identity entered the list, survived filtering and where it ranked. Include empty lists and missing correct identities for every eligible molecule. Record unknown ground truth separately as indeterminate, since it cannot establish a miss.

Suppose each request has one correct identity. Let $C$ denote its presence in the list delivered to the reranker and $H$ denote a correct first result. If subsequent stages add no candidates and $P(C)>0$, then $H$ implies $C$, giving

$$
P(H)=P(C)P(H\mid C).
$$

Candidate coverage bounds the top-one hit rate from above. Conditional hit rate is undefined at zero coverage. When rules guarantee coverage, expanding the list cannot by itself fix ordering errors. Conversely, a stronger reranker trained only on covered molecules cannot recover absent identities. [Covington et al. (2016)](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/) describe YouTube's separate candidate generation and ranking stages. For diagnosis, retain the ability to trace both from each incoming request.

**Arithmetic check. Separate new opportunities from lost hits.** Among 100 molecules, the original list covers 80 and ranks 60 correctly first. Expand it while retaining all original candidates. Ten more molecules gain coverage and three become top hits. If nine former hits lose first place and none of the 20 previously covered misses move to first, coverage rises to 90 while hits fall to 54. Conditional hit rates are 75% and 60%, with different denominators. Locate the nine lost hits to distinguish displacement by stronger newcomers from changes in order among original candidates.

| Replay in sequence on the same query | Explanations to distinguish | Result that changes the next step |
|---|---|---|
| Use original candidates, feature statistics and scorer. | Reproduction failure or a genuine version difference | Restore original state first if replay fails. Preserve cutoffs, tie rules and deduplication. |
| Add new candidates with old statistics wherever defined. | Displacement by newcomers or score changes among retained items | If retained items reorder, check list interactions, truncation order and ties. Record handling of new out-of-range values. |
| Fix the expanded candidates and recompute statistics over the whole list. | Competition or reversals caused by changed statistics | Compare pairwise order of retained items. Restore normalization, aggregate features and caches one by one. |
| Fix new requests and scores. Apply old then new selection rules. | Inaccurate scores or changes in feasibility, quotas and combination rules | For each newly selected item record what it displaced, both values and applicable constraints. |

When old statistics are undefined for new candidates, restrict the comparison to shared definitions. With no relevance judgments for new items, displacement and reordering remain verifiable but actual benefit is unknown. For click labels, check which positions could be viewed. Inverse propensity weighting in [Joachims, Swaminathan and Schnabel (2017, equation 4)](https://doi.org/10.1145/3018661.3018699) requires positive observation probabilities for relevant outcomes. Reweighting observed clicks cannot supply evidence for candidate types the historical policy never showed.

Rule out changes in evaluation too. [Krichene and Rendle (2021, Tables 1–2)](https://doi.org/10.24963/ijcai.2021/651) construct five requests and 10,000 items. Ranking each relevant item against only 99 randomly sampled irrelevant items and averaging over 1,000 draws moves the method with the highest original average precision to last among three. Hold the evaluation universe, relevance judgments, cutoff and ideal-ranking denominator fixed when checking expansion. If only sampled comparisons are feasible, state precisely what they evaluate.

If missing candidates limit attainable quality, use [Chapter IX §1.3](../ranking/objective.md#13-separate-missing-candidates-from-recoverable-ranking-loss) to assess the cost and benefit of changing retrieval. If the same candidates reach the ranker but its tree updates give too little weight to decisive pairs, use [Chapter IX §4.4](../ranking/fit.md#44-which-parameter-should-change-first-when-training-diverges-from-expectations).

### 8.2 Why can unchanged ranks lead to a different combined selection?

For each query, independently test adding a constant to scores and multiplying scores by a positive factor. Shifts and factors may differ by query. Select two items from different queries competing for one slot and retain the top two items from each query. Locate the first changed result within queries, across queries or when converting scores to monetary units and adding other contributions. [Yan et al. (2022)](https://research.google/pubs/scale-calibration-of-deep-ranking-models/) discuss how order-preserving transformations relate to the score scale required in ad auctions.

**Check the comparison set.** Identical final lists can conceal different sets of candidates used for scaling. Repeat the check in [Chapter X §10.5](../fitting/release.md#105-which-cached-scores-survive-changes-to-the-candidate-set) with the cache disabled. If the discrepancy persists, compare the members entering each statistic before and after filtering. If only the cached path fails, inspect the keys and invalidation rule. Recompute eligibility, cutoff and position even when the raw scores remain valid. If membership changes the features, fix [the reference set](../ranking/fit.md#54-change-the-reference-set-for-within-group-features-while-holding-candidates-fixed). If the problem is comparing scores across queries, check [which score differences the objective identifies](../ranking/objective.md#26-which-scores-support-comparisons-across-queries).

**Check the conversion to value.** Two items have expected net contributions $(7.60,7.92)$ and ranking scores $(1,0)$. Provisionally add 0.2 units of value per score point. The second item wins. Doubling scores gives the first a lead of 0.08. Adding the same constant shifts both values equally and leaves the winner unchanged but can cross a fixed threshold. The factor 0.2 is a diagnostic assumption. To retain it, validate the conversion for the same event, units and observation window. Restrict uses of scores promised only to order items within queries. If common-scale outcome labels later become available for the same population, fit a probability or net contribution mapping on independent examples. On another query cohort check risk at equal scores, a common threshold and actual costs under limited capacity.

**Industry comparison.** [Gu and Sheng (2022, preprint, equation 4 and Tables 3–4)](https://arxiv.org/abs/2205.01289v5) examine the fraction of ads that survive preliminary ranking among those a final ranker would select from a larger set. Switching from a log-loss model to their ranking model lowered agreement between model scores alone and the final ranker's predicted click rates from 87.3% to 85.4%. When both models’ preliminary scores were multiplied by the same initial bids, switching to the ranking model increased agreement with the final combined ranking from 64.1% to 77.2%. The ranking target already incorporates the ratio of optimized to initial bids, so the output has no direct interpretation as a click probability and the comparison cannot isolate the loss function. In separate comparisons with the original procedure, substituting only the final ranker’s click-rate model raised combined agreement to 95.6%. Substituting only its optimized bids raised agreement to 85.9%. These comparisons suggest an order of investigation. The final ranker may itself be biased. Check actual outcomes and costs separately at equal capacity.

### 8.3 When a new record has no effect, check eligibility, visibility and distance

For a query expected to be affected, disable caching first. Reconstruct the eligible reference set $E$ at query time and retrieve the set $V$ readable by the serving replica. Keep both $E\setminus V$ and $V\setminus E$ in the reconciliation. The latter may include withdrawn records. Exclude them before using their contents. Without historical snapshots, limit claims to differences the available evidence supports.

| Hold query, encoder, distance and ties fixed | First suspected mechanism | Decisive check |
|---|---|---|
| Search $E$ and $E\cap V$ exhaustively. | Delayed visibility | Does adding missing records change selection, weights or fallback? If the full set still excludes the record from selection, delay alone cannot explain this prediction. |
| On $E\cap V$, compare selection by final weight with truncation by distance before weighting. | Initial screening misses important records. | If exhaustive distance ranking also loses them, revise candidate selection first. |
| On the same visible snapshot, substitute the deployed index for exhaustive screening. | Too few partitions visited, late filtering or compression altering neighbors | Restore original vectors, filter order and search budget separately. Track eligible support remaining at each step. |
| Restore caching and live replica selection. | Stale responses | For one request compare a cache hit, a bypass and a refreshed result. Verify the versions the cache actually depends on. |

For delayed visibility, revise [the update sequence](../neighbors/refresh.md#101-when-does-an-arriving-outcome-actually-change-a-prediction). If filtering leaves too few eligible results, adjust [the search budget under filtering](../neighbors/search.md#75-set-budgets-under-filtering-and-updates).

A record becomes eligible at time 2 and enters the index at time 4. At time 3 the two exhaustive searches can differ. If withdrawn at time 5 and physically removed at time 7, verify at time 6 that the primary index, incremental layer and old cache all block its delivery. [Microsoft Research's FreshDiskANN report (2021)](https://www.microsoft.com/en-us/research/publication/freshdiskann-a-fast-and-accurate-graph-based-ann-index-for-streaming-similarity-search/) examines streaming insertion, deletion, search and neighbor recall together. High aggregate recall cannot replace individual checks on specified withdrawals.

**Perfect distance recall can still miss the most important record.** In [Chapter VII §4.1](../neighbors/estimate.md#41-specify-where-each-weight-enters), screening two records by distance gives zero even with exact retrieval. Expanding initial screening from two to three while retaining two final neighbors recovers the prediction of $16/19$. If only the third record is relevant, the attainable top-one hit rate for this query also rises from 0 to 1. Increasing search accuracy and expanding the screening budget address different problems here.

### 8.4 How many actions change because of membership or weighting?

Three neighbors have unnormalized weights $(8,2,1)$ and responses $(1,0,0)$, yielding $8/11$. Replace the first or third with a neighbor of weight $1/2$ and response zero. Recall is $2/3$ either way, but predictions become 0 and $16/21$. Only the first substitution crosses the action threshold of $1/2$. For quantile decisions inspect cumulative weight on both sides of the threshold. Near zero distance, separately check exact coincidence and separation by one representable step.

Align normalized weights $u_i,w_i$ by identifier over the union of the two sets. Assign zero to absent records. Weight lost from the old set is $M=\sum_{i\notin S_1}u_i$, where $S_1$ is the new set. Total variation distance $D=\tfrac12\sum_i\lvert u_i-w_i\rvert$ also captures weight reductions among retained records. A class probability sums the weights assigned to the class, so its absolute change with fixed labels is at most $D$. Even with $M=0$, recalculated distances can change relative weights and give positive $D$. For maximum inner product search, [Guo et al. (2020)](https://proceedings.mlr.press/v119/guo20h.html) emphasize quantization errors affecting high-scoring items. For probabilities weighted by Euclidean distance, verify actions under the actual prediction rule separately.

**Measured check. Substitute selection and distance computation independently.** Use the handwritten digit queries in [Chapter XI §9.6](../predictions/replay.md#96-measure-probability-changes-with-the-same-five-neighbors). Store 1,077 visible records in ascending original row order. Apply eight-bit scalar quantization per dimension to reference vectors and decode them, leaving queries untouched. Search original and decoded reference sets exhaustively for five neighbors each. Apply both distance calculations to each set and normalize reciprocal Euclidean distances. Disable fallback initially. Provisionally refer maximum class probabilities below 0.90 and classify automatically at equality. All action differences are relative to the first row.

| Select neighbors with | Compute weights with | Probability changes among 445 unchanged sets | Referral changes among all 450 | Maximum probability on original row 1412 |
|---|---|---:|---:|---:|
| Original | Original | 0 | 0 | 1 |
| Original | Decoded | 32 | 0 | 1 |
| Decoded | Original | 0 | 1 | 0.808146 |
| Decoded | Decoded | 32 | 1 | 0.807908 |

For the 445 unchanged sets, every $M$ is zero and mean $D$ between the original and fully quantized procedures is 0.000339. On 32 requests at least one class probability changes by more than $10^{-12}$. Restoring original distances with the quantized selection removes all 32 differences but leaves the only referral change. For query 1412 the fifth neighbor switches from row 901 to row 776, changing its label from 9 to 0. The first four remain 9. Check the selection boundary first.

**Restoring the actual fallback rule changes the conclusion.** Suppose the same backup model handles any fifth squared distance strictly above 715. Both versions route the same 68 requests to it. Row 1412 has distances of 814 and approximately 815.486, triggering fallback both times. With unchanged backup inputs and state, this local substitution cannot explain a live referral change. Row 599 calls for a numerical check. Its original squared distance is 715. Taking the square root and squaring again gives slightly more than 715, triggering one additional fallback on its own.

The check uses squared distances in double precision and breaks ties by ascending zero-based original row number. It builds the full query-by-reference matrix to verify weights. At larger scales, restrict this calculation to an audit sample.

### 8.5 Can a wider neighborhood help when exhaustive retrieval still fails?

**If local correction deteriorated after a change of base model, check the residuals first.** [Uber's DeepETA (2022, Figure 1)](https://www.uber.com/us/en/blog/deepeta-how-uber-predicts-arrival-times/) uses a downstream model to correct travel times from a routing engine. For a correction based on neighbors, fix the new baseline, neighbors, weights and response scale. Compare no correction, old residuals and residuals rebuilt under the new rule. For eligible residuals and the conditions for reuse, see [Chapter VII §§6.3–6.5](../neighbors/local.md#63-trace-every-residual-to-a-verifiable-prediction). Every historical prediction must still respect its timestamp and exclusion requirements. Storing the new model's training residuals can mistake overfitting for disappearance of bias.

For response 12, old baseline 10 and new baseline 13, residuals are 2 and $-1$. If this difference holds throughout the neighborhood, keeping old residuals raises the new baseline by another 2. Check on independent queries whether the local conditional mean of new residuals predicts the new errors. If it fails, retain the uncorrected control. If only the old store induces bias, repair residual sources and versions before reconsidering the neighborhood.

**If exhaustive retrieval still fails with the correct inputs, check whether proximity helps.** Stop tuning index accuracy. Compare nearby, more distant and random references for the same requests ([Chapter VII §2.5](../neighbors/reference.md#25-is-local-information-worth-retaining)). Check whether distance distinguishes outcomes beyond differences in noise or class frequencies. Where independent support is adequate and local prediction offers no gain over the global alternative, revisit the distance or representation. Where support may limit the benefit, continue below.

1. **How many independent sources contribute?** Sum normalized weights by entity as $v_g$. Report records, entities and $1/\sum_g v_g^2$. Among 100 equally weighted records, 90 from one entity and ten from distinct others give only $1/0.811\approx1.23$. This measures concentration without directly counting independent samples. Hold candidates fixed, remove the largest source and renormalize. Then permit replacements and recompute. These tests assess dependence on a source and actual replacement capacity, respectively.
2. **What do additional neighbors supply?** Under the same eligibility rule, compare the original neighborhood, a wider one and a local constant prediction. If local linear predictions swing sharply, inspect weighted design rank, estimability in the query direction and large positive or negative equivalent prediction weights. For a tail quantile, count independent sources above it. [Anava and Levy (2016, §§2–3)](https://proceedings.neurips.cc/paper_files/paper/2016/file/2c6ae45a3e88aee548c0714fad7f8269-Paper.pdf) analyze distance bias and variability from concentrated weights under assumptions including a Lipschitz conditional mean and bounded, conditionally independent noise. Concentrated repeat records call that independence into question.
3. **Should the system fall back?** Obtain local and backup predictions on the same requests wherever possible. Compare loss differences by source, distance and support. If a wider neighborhood merely reduces fallback, separate previously covered requests from new coverage. For requests without local outputs, use actual fallback or failure cost in assessing the full procedure. Use [Chapter VII §§3.2–3.5](../neighbors/estimate.md#32-fixed-counts-fixed-radii-and-adaptive-bandwidths) for neighborhood size and fallback, or [§5.4](../neighbors/local.md#54-set-the-penalty-and-fallback-conditions) for an unstable local linear fit.

### 8.6 Why can average loss fall while a required output deteriorates?

[Zhao et al. (2019)](https://research.google/pubs/recommending-what-video-to-watch-next-a-multitask-ranking-system/) address competing objectives and feedback selection bias in video recommendation. Separate these mechanisms for shared trees as well. Fix final labels, training rows, missingness mask, evaluation denominator and fallback for the affected column. Then inspect the objective and shared structure. If only delivered predictions deteriorate, go directly to adjustments in §8.8.

[Scikit-learn multi-output trees](https://scikit-learn.org/1.7/modules/tree.html#multi-output-problems) choose splits by average impurity decrease across columns. With shared row weights under the [1.7.1 squared error implementation](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_criterion.pyx#L1067-L1087), multiplying an output by $c$ multiplies its split contribution by $c^2$. Converting predictions back to original units cannot restore a changed partition.

**Measured check. Restore column weights, then match per-output capacity and total budget separately.** For four equally weighted inputs $(x_1,x_2)\in\{0,1\}^2$, responses in original units are $(2x_1,x_2)$. Fit the second column as $cx_2$ and multiply its training loss by $w$. Implement both by scaling the column by $c\sqrt{w}$ and dividing predictions back. There is no extra regularization or positive gain threshold. Let $L_1,L_2$ be mean squared errors in original units. Evaluate $(L_1+8L_2)/9$ subject to a hard requirement that the first column's error cannot exceed the incumbent's.

| Model | $c$ | $w$ | Total splits | Root feature | $L_1$ | $L_2$ | Metric |
|---|---:|---:|---:|---|---:|---:|---:|
| Shared stump | 1 | 1 | 1 | $x_1$ | 0 | $1/4$ | $2/9$ |
| Shared stump | 3 | 1 | 1 | $x_2$ | 1 | 0 | $1/9$ |
| Shared stump | 3 | $1/9$ | 1 | $x_1$ | 0 | $1/4$ | $2/9$ |
| Shared three-leaf tree | 3 | 1 | 2 | $x_2$ | $1/2$ | 0 | $1/18$ |
| Shared four-leaf tree | 3 | 1 | 3 | $x_2$ | 0 | 0 | 0 |
| One stump per output | 3 | 1 | 2 | $x_1,x_2$ respectively | 0 | 0 | 0 |

Reject the second row despite its better weighted result. The third restores the first column, showing that changing relative weights alone fixes this regression. If both outputs must be exact, separate stumps with one split per output can each select their best feature. A shared stump cannot. At the same budget of two total splits, after splitting on $x_2$ at the root, the shared tree can split on $x_1$ on only one side. A third split corrects the other side.

This example exhaustively checks fitted results on four inputs. It measures no generalization gain. Equal split counts need not imply equal memory or latency. For operational time or space limits, compare measured budgets in §11. On real data, compare independent held-out results column by column before extending gains from a particular partition to other tasks. When output units explain the imbalance, adjust [split weights](../outputs/sharing.md#83-output-units-determine-split-weights-in-shared-partitions). If the loss persists at appropriate weights, use [Chapter IX §8.5](../outputs/sharing.md#85-locate-the-step-to-separate-when-transfer-hurts-an-output) to decide which outputs to separate.

### 8.7 How can held-out labels reach a later stage despite out-of-fold predictions at every stage?

Distinguish two failures. During training, an operation producing an upstream prediction for a row may read labels it must exclude. During use, a downstream model trained on clean inputs may receive erroneous or incomplete predictions.

**Check training isolation.** Change only the labels excluded from one upstream fit. Keep row order, weights, partitions, seed and all permitted inputs fixed. Trace the first changed feature on its path to the downstream fit. In the chain in [Chapter IX §9.3](../outputs/dependence.md#93-why-out-of-fold-predictions-at-each-step-can-still-use-held-out-information), fold one's first prediction stays at $1/2$, yet the second prediction changes because the training inputs in the other folds change. Rebuild the prefix using [Chapter X §3.2](../fitting/nested.md#32-preserve-both-label-isolation-and-weights-in-out-of-fold-features) and repeat the perturbation.

**Keep weights attached to the same observations.** In a separate reconstruction with constant inputs, a weighted mean and a depth-one classification tree (seed 7), the first labels in folds two and three were $(1,0,0,0)$ and $(1,1,1,0)$. This reverses the within-fold order in Chapter X. With equal weights and one possible split the results agree, including the lower branch at equality. Assigning weights 1 through 12 by position gives $35/68$ for the first prediction on fold one instead of $41/68$. Preserve the original label–weight pairs when testing isolation.

Trace feature selection, encoding, weighting, tuning and early stopping for additional reads of fold one. A reproducible change caused by excluded labels disproves isolation. Unchanged predictions alone cannot establish it. Trace effects on a separately isolated outer test set independently.

**Check propagation during use.** On identical independent requests with eligible true values, freeze the downstream fit. Supply delivered upstream predictions, allowed fallback values and upstream ground truth in turn. Track final loss after each substitution. Ground truth tests sensitivity only. If downstream inputs should be probabilities, substituting binary outcomes also changes their distribution. A loss reduction cannot promise the same gain after repairing the upstream model. Next refit the downstream model on earlier-stage predictions matching delivery conditions and compare against a model omitting the column.

[Spyromitros-Xioufis et al. (2016, §5.3, Figures 6–7)](https://doi.org/10.1007/s10994-016-5546-z) compare stacking and ensembles of regressor chains on 18 multi-target regression datasets. Using true targets as extra inputs during downstream training ranked worst on average. Predicted values helped, but the ranking of in-sample versus out-of-fold predictions varied with method and aggregation unit. Check training eligibility, consistency of input meaning between fitting and use, and final quality separately.

### 8.8 How can reconciliation be wrong when outputs satisfy the constraints?

Recover the base vector $b$ for the same request. Save outputs after continuous reconciliation, nonnegativity constraints, integer allocation and fallback separately. Verify the objective, weight matrix, original units and actual feasible region at each step. [Minimum trace reconciliation](https://doi.org/10.1080/01621459.2018.1448825) involves base forecast error covariance and unbiasedness conditions. [Nonnegative reconciliation](https://doi.org/10.1007/s11222-020-09930-0) can use constrained quadratic programming. If deterioration starts after changing covariance estimates, fix base forecasts and replay with original, identity and new weights. Compare errors per column and overall.

**A direct diagnostic bound.** Suppose the allowed set $K$ is nonempty, closed and convex, the true vector $y\in K$ and $z$ the Euclidean nearest point in $K$ to $b$. No small step from $z$ toward $y$ can reduce squared distance to $b$, so $(b-z)^\top(y-z)\le0$. Expanding gives

$$
\lVert z-y\rVert^2\le \lVert b-y\rVert^2-\lVert b-z\rVert^2.
$$

This necessary condition can be checked record by record. Compare the geometric interpretation of linear constraints in [Panagiotelis et al. (2021)](https://doi.org/10.1016/j.ijforecast.2020.06.004). If squared Euclidean loss increases on the same record, check whether the truth satisfies the same relation, the algorithm found the nearest point, weights changed or rounding followed. The bound gives no guarantee for a single column or action cost.

For example, take $b=(0,9,3)$ with the first two entries required to sum to the third. The equality alone gives $(-2,7,5)$, and clipping the negative entry to zero breaks it. Imposing nonnegativity jointly gives $z=(0,6,6)$. For every feasible $y=(u,v,u+v)$, the inner product $(b-z)^\top(y-z)=-3u\le0$ verifies the projection. With truth $(0,9,9)$, total squared loss falls from 36 to 18 while second-column loss rises from 0 to 9. If that column must be protected, compare feasible alternatives again. The original violating vector is ineligible for delivery.

Integer constraints break convexity. Rounding $(0.6,0.6,1.2)$ column by column gives $(1,1,1)$ with an inconsistent total. Under equally weighted squared changes and nonnegative integer allocation, $(1,0,1)$ and $(0,1,1)$ each cost 0.56. A zero total costs 2.16. For totals of at least two, the third entry alone costs at least 0.64. Thus the two allocations tie for optimum. If the prespecified tie rule favors the first entry, deliver $(1,0,1)$. When replays attain equal objective values but allocate slots to different recipients, check tie rules, identities and sort stability first.

Use [Chapter IX §§11.5–11.6](../outputs/constraints.md#115-satisfy-multiple-relationships-simultaneously) to revise joint constraints or reconciliation weights.
