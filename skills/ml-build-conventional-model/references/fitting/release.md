# Check dependencies, migration and rollback

Chapter X · [§1–2](selection.md) · [§3](stages.md) · [§4](penalties.md) · [§5–6](stopping.md) · [§7](refit.md) · [§8–9](update.md) · **§10–12**

Start at the first changed input or state. Trace affected models, caches and corrections. Test read and update paths separately.

[10. Which parts of the state can you update independently?](#10-which-parts-of-the-state-can-you-update-independently) · [11. How to determine the scope of a change and verify rollback](#11-how-to-determine-the-scope-of-a-change-and-verify-rollback) · [12. How to verify a fitting and update decision](#12-how-to-verify-a-fitting-and-update-decision)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. The LightGBM and CatBoost comparisons use source or documentation.

## 10. Which parts of the state can you update independently?

### 10.1 Distinguish the historical request, corrected data, and current reads

A reference record can contribute to a neighbor prediction only if it qualifies at decision time and the request’s read path can retrieve that version. For query $q$, let $E_q$ denote the eligible reference set under time, eligibility, and version rules, and $R_q$ the record versions the actual path can access. The searchable eligible set is $V_q=E_q\cap R_q$. Match on both stable identity and version. Publication delays can leave records in $E_q$ unavailable. Withdrawal delays can leave ineligible records in $R_q$.

| Result to replay | Inputs to freeze | What the result establishes |
|---|---|---|
| Actual historical delivery | Original request and time, replica and snapshot, filters and cache hits, versions retrieved, scores, and fallback | What the service read and which step produced the prediction. Identify requests affected by unauthorized or stale records separately. |
| Delivery permitted by the rules then | Eligible records at the same cutoff, searched exactly under the same encoding and distance rules | Compare exact results on $E_q$ and $V_q$ to isolate visibility differences. Compare with actual search to isolate retrieval differences. |
| Recalculation with later corrections | Explicit revisions, effective-time rules, and recalculation time | Effect of historical corrections. Information acquired later cannot establish performance attainable at the original time. |

For approximate searches that cannot be reproduced exactly, retain permissible candidate identities and versions, distances and units, reasons for filtering, tie rules at the cutoff, final weights, fallback reasons, and response version. When only summaries may be stored, state how far the audit can go. Final neighbors and weights allow verification of aggregation arithmetic. Without the original candidates or snapshot, it is generally impossible to distinguish a record absent from the index from one filtered out or missed by search. Report only the scope verifiable under access and retention rules.

**Timing check.** A record becomes eligible at time 2 but enters the serving index only at time 4. At time 3 it belongs to $E_q$ and is absent from $V_q$. Wider search cannot recover it. If withdrawn at time 5 and physically removed at time 7, verify at time 6 that direct index reads, incremental layers, and old cache hits all exclude it. [Lucene 9.12.1 `DirectoryReader`](https://lucene.apache.org/core/9_12_1/core/org/apache/lucene/index/DirectoryReader.html) allows near-real-time readers to defer buffered deletions with `applyAllDeletes=false`. Verify both issuance of the deletion and disappearance from query results.

**Before correcting a response, check whether it helped learn the representation.** If vectors and eligibility are independent of labels and the response is read separately by stable identifier, replace the response version and invalidate associated caches. Trace further dependencies if the response determines neighbor eligibility, a supervised metric, downstream calibration, or historical features in the index. In residual stores, retain each historical prediction’s base model version and exclusion evidence. A response of 12 and eligible old and new baseline predictions of 9 and 11 give residuals 3 and 1. For a new request with baseline 11 and one reference weighted 1, the two corrections give 14 and 12. This establishes version sensitivity alone. If the new base model trained on that historical response, regenerate eligible predictions or independently verify transfer of the old correction. If neither is possible, use a verified uncorrected path or fallback.

### 10.2 After reloading, check everything from search settings to final actions

Check the query transformation together with stored vectors, distance function, graph or partitions, external identifiers, response table, and search settings. Apply normalization in the same order used to build the index. Verify whether a radius is compared with distance or squared distance, where time decay starts, candidate count, support needed to avoid fallback, and tie rules. Equal dimensionality cannot establish coordinate compatibility. If standardization changed on only one side, locate the resulting geometric change first. Read back the effective runtime parameters even for identical index files.

**Measured check. One graph and three batches of queries.** Use the 64 raw pixel dimensions from [`load_digits`](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_digits.html), the stratified split from §7.3, the splitter’s insertion order, and zero-based original row numbers as external identifiers. The reference set has 1,347 rows and the query set 450. The check used the single-threaded Python interface to hnswlib 0.8.0 (Apple Clang 17.0.0, C++17, `-O2 -DNDEBUG`, pybind11 3.0.1), single-precision squared Euclidean distance, and 20 neighbors per query. Aggregate class counts equally, breaking vote ties in favor of the smaller digit. Compare approximate search before saving, after loading, and after explicitly restoring settings following loading. Ten-class Brier loss averages the squared distance between each query’s class probability vector and its true class indicator vector.

| Path | `ef` read back | Queries with changed neighbor sets versus original | Queries with changed class counts | Ten-class Brier loss | Errors |
|---|---:|---:|---:|---:|---:|
| Original graph | 100 | 0 | 0 | 0.060967 | 16 |
| Set to 100 only before loading | 10 | 54 | 18 | 0.060944 | 17 |
| Set to 100 again after loading | 100 | 0 | 0 | 0.060967 | 16 |

[Loading sets `ef` to 10](https://github.com/nmslib/hnswlib/blob/v0.8.0/hnswlib/hnswalg.h#L789-L797). The [underlying search width is $\max(\texttt{ef},k)$](https://github.com/nmslib/hnswlib/blob/v0.8.0/hnswlib/hnswalg.h#L1306-L1314), where $k$ counts requested neighbors per query, independently of query batch size. The middle row therefore used width 20. Only one action changed. Original row 1412 has label 9. Votes for digits 0, 5, and 9 changed from $(8,2,10)$ to $(9,2,9)$, so the tie rule selected 0. The small improvement in mean probability loss concealed this change. The last row restored identifier order and squared distances element by element. If a product deliberately reduces search width to save computation, evaluate accuracy, latency, and fallback separately for that configuration.

### 10.3 When to patch an index and when to rebuild

**First check whether the transformation permits exact migration.** Given $x'=Ax+b$ for old and new encodings, transforming both stored vectors and queries changes squared Euclidean distance to $(x-q)^\top A^\top A(x-q)$. If $A$ preserves inner products on the span of all allowed differences, distances remain unchanged. If it scales inner products uniformly by $a^2$, $a>0$, distances scale by $a$. Exact arithmetic preserves the entire neighbor order, but radii and bandwidths must scale accordingly. Common factors in inverse-distance weights can cancel during normalization. Scale any fixed prior weight in the same denominator as well. Even preserved geometry can invalidate axis-aligned splits, quantization ranges, or block layouts. To map new queries back to old index coordinates instead, verify that the inverse exists, is numerically stable, and applies to newly arriving queries.

**Check routing and approximate representations separately.** In an index that assigns vectors to inverted lists by coarse centroids and then encodes residuals, let $j$ denote the list, $b_i$ a compressed code, and $c_j,Q$ the coarse centroid and residual decoder used at encoding. The original reconstruction is $\hat x_i=c_j+Q(b_i)$. Replacing only the centroid and decoder while retaining list assignments and codes moves it by

$$
\hat x_i'-\hat x_i=(c_j'-c_j)+Q'(b_i)-Q(b_i).
$$

Distances can therefore change with identical list sizes and code lengths. To recover old vectors at the original reconstruction precision, retain the corresponding decoder and centroids or prove that conversion preserves the required meaning. Treat intentional changes to reconstructed locations as a new approximation to evaluate. For scalar quantization, bind codes to the actual clipping interval, step size, zero point, and other parameters used.

| Comparison for the same request and reference snapshot | Report by ingestion period and source | First change to try |
|---|---|---|
| Run exact search on original vectors across the whole index and within the lists actually probed. | List occupancy, records scanned per search, fraction of true neighbors in unprobed lists | Adjust the probe budget or reestimate centroids and reassign records. |
| Fix the probed lists and compare original and reconstructed vectors. | Residual norms relative to centroids, reconstruction errors, fraction of the true top $k$ lost to compressed ranking | Increase the reranking pool. Compare retaining the codebook, replacing it, and changing code length. |
| Fix candidate identities and aggregate once with each distance calculation. | Weights, effective support, fallback rate, actions, and final loss | Rerank candidates using original vectors or restrict where approximate distances are used. |

When only compressed codes remain, reliable error bounds may sometimes avoid a replay on original vectors. Assume an uncompressed query, Euclidean distance, and a known bound $\lVert x_i-\hat x_i\rVert\le e_i$ for every original reference record. Write $\hat d_i=\lVert q-\hat x_i\rVert$. If $S$ contains $k$ candidates and

$$
\max_{i\in S}(\hat d_i+e_i)
<\min_{j\notin S}\max(0,\hat d_j-e_j),
$$

then the triangle inequality guarantees that the original vectors’ top $k$ form exactly $S$. For reconstructed distances $(1,1.2,1.6)$ with errors at most 0.1, the first two are at most 1.3 away and the third at least 1.5 away. The condition guarantees membership alone. Internal order and distance weights can differ. Bounds only on visited records, without an independent lower bound for unvisited ones, establish the result only within the compared set. A high sample quantile of reconstruction error cannot replace deterministic bounds for each record. Without original vectors, decoding and recompressing old codes carries forward existing error. Retain a traceable verification set of original vectors or state what cannot be verified.

**Scope of the evidence.** [Baranchuk et al. (2023, §6.3, Table 4)](https://openaccess.thecvf.com/content/ICCV2023/papers/Baranchuk_DEDRIFT_Robust_Similarity_Search_under_Content_Drift_ICCV_2023_paper.pdf) tested residual encoding with `IVF16384,OPQ32` on VideoAds for June 2022. At a budget of 6,000 distance computations, recall of the true top ten within the returned ten was 0.522 without updates, 0.559 with DeDRIFT-Lazy, and 0.587 with a full rebuild. At 60,000 computations, the corresponding values were 0.608, 0.619, and 0.635. Whether a local change can replace rebuilding depends on the available retrieval budget and remaining loss. These values describe retrieval quality on this vector collection and do not translate directly into prediction error or online latency.

### 10.4 Prevent missed updates and ineffective withdrawals while indexes coexist

When changes keep arriving during a full rebuild, establish verifiable source versions before switching queries. The procedure below assumes an authoritative change log, ordered versions for each stable identifier, and recognizable duplicate writes. Where partitions advance independently, retain positions per partition. The maximum sequence number in one partition cannot represent global progress.

1. **Fix the starting point.** Build the new index from a source snapshot consistent with log position $s_0$. Save source record versions, effective eligibility, encoder, codebook, identifier mapping, and build settings. Define the snapshot to include the record at $s_0$.
2. **Catch up on changes.** Apply additions, corrections, and withdrawals in $(s_0,s_1]$ in version order. Check duplicate versions for identical contents and reject stale overwrites. Retain withdrawal version information to block reinsertion by old messages until no old message, replica, or recoverable snapshot can bypass the rule.
3. **Verify the switchover.** At common boundary $s_1$, compare active identifiers, record versions, and critical filtered subsets individually. Equal counts can hide one extra and one missing item. Replay retained queries on both paths. With continuous writes, assign changes after $s_1$ to an incremental layer or catch up before an atomic switch. Specify which generation completes requests in flight.
4. **Preserve fallback.** Before reopening the old read path during a model and index rollback, apply corrections and withdrawals that must remain effective. If the old encoder cannot handle new records, specify tolerable missing coverage and a fallback. Disable affected indexes and caches if withdrawn records cannot be excluded reliably. If vector access itself is prohibited, isolate data before access. Filtering returned lists afterward cannot satisfy that requirement.

**Capacity and progress.** Suppose changes arrive at $\lambda$ per second and the new index processes none during a build lasting $T$ seconds. The initial backlog is about $\lambda T$. At post-build throughput $\mu$ changes per second with no other source of backlog, a steady-rate approximation gives

$$
T_{\rm catch}=\frac{\lambda T}{\mu-\lambda},\qquad \mu>\lambda.
$$

If $\mu\le\lambda$, longer coexistence alone cannot clear the backlog. Include reencoding and write acknowledgments in the throughput actually available to the new index. Use equivalent units of work when change costs differ widely. With $T=3\,600$ seconds, $\lambda=200$ per second, and $\mu=500$ per second, catching up takes about 2,400 seconds after the build. The versions must coexist for at least about 100 minutes, plus verification and the rollback window.

Calculate concurrent memory and disk needs separately for both index generations, incremental data and logs, original vectors, encoding buffers, and temporary build space. Count only the portions present at each time, counting shared pages once. At one million records per generation, a 32-byte code and an 8-byte identifier per record give a two-generation payload of 80 million bytes, about 76.29 mebibytes (MiB), before list structures or other overheads. The new index’s steady-state size understates the transition peak in this example.

[FreshDiskANN by Singh et al. (2021, §5)](https://arxiv.org/abs/2105.09613v1) keeps writable and read-only temporary indexes and deletion records alongside a long-lived index, separating foreground updates from background merging. [Uber’s delivery search report by Nagar et al. (2026)](https://www.uber.com/us/en/blog/evolution-and-scale-of-ubers-delivery-search-platform/) describes two embedding columns in the same index snapshot, with the active model mapped to a column by configuration. Rebuilding also rewrites the previously active column. Before release, the team checks document completeness, unintended changes to that column, and retrieval quality for the new one. For either design, verify actual read paths during transition and measure build costs and available rollback windows separately.

### 10.5 Which cached scores survive changes to the candidate set?

Suppose candidate $i$ has score $s_i=f(x_i,T(S))$, where $x_i$ is the item input for this request and $T(S)$ derives from a specified set $S$. Determine whether $S$ comprises the full group before filtering, the leading items after initial ranking, or the candidates in the final comparison. Use the same definition in training, batch replay, and live scoring. If only the display cutoff changes and the statistics still use the same set, all old item scores may remain valid. If the cutoff also changes $S$, check every result that depends on $T(S)$.

**Arithmetic check.** Only $A=(1,0)$ and $B=(0,1)$ enter the final comparison. In each column subtract the minimum over $S$ and divide by its range. Score with $2x'_1+x'_2$. Including $C=(4,0)$ when computing ranges gives scores $(0.5,1)$. Using only $A,B$ gives $(2,1)$. The winner reverses although $C$ never enters the final list. Scoring raw inputs directly with $2x_1+x_2$ gives $(2,1)$ for $A,B$ under either scope and 8 for $C$ if scored. In that case, reuse cached scores keyed by request inputs, item version, and scoring model. Select the final list again using the actual candidates.

Some changes affect only absolute scores. For fixed linear scoring $s_i=w^\top(x_i-\bar x_S)$, changing $\bar x_S$ adds the same constant to retained items, preserving pairwise differences. Keep their relative order and merge new items on a common scale. Recover correct scores if downstream steps use fixed thresholds, cross-query quotas, or different business multipliers for each item. With nonlinear models, establish order preservation separately or recompute the entire affected group.

### 10.6 Determine the scope of refitting when one label column is backfilled

For output $j$, let $M_{ij}$ indicate whether the output applies to record $i$ and has been observed by the current cutoff. With a weighted mean loss per column, let $W_j=\sum_i M_{ij}w_{ij}$. An empirical column mean exists only for $W_j>0$. Suppose one newly labeled cell contributes loss $\ell$ and positive weight $w$ to a column with old mean loss $L_j$. At a fixed predictor,

$$
L_j^{\rm new}-L_j=\frac{w}{W_j+w}(\ell-L_j).
$$

Even if no existing responses change, column normalization changes the loss coefficient of every existing record in that column. With total observed cell weight as denominator, also recompute each column’s share of the overall objective and the relative penalty scale. Retain the original cutoff mask and create a separate backfilled version. The following cases assume input definitions remain unchanged.

| Dependency | What can remain | Minimum work to repeat |
|---|---|---|
| Independent columns with separate fitting rows, mappings, and hyperparameter selection | Parameters and raw predictions for unchanged columns | Update eligibility, denominator, fitting, and downstream checks for the affected column. Recheck any shared hyperparameter selected by validation. |
| Shared tree partitions, low-rank factors, or joint penalties | Verified data processing and independent components | Compare objectives from the first shared optimization and refit shared parts if necessary. Check predictions and minimum quality by column. |
| Prediction chain | Preceding stages independent of changed labels and unaffected in tuning | Recompute affected eligible preceding predictions. Check downstream training features and their row sets. Even a serving-only input change can alter the whole chain’s result. |
| Shared neighbors filtered by column | Candidate sequence if eligibility and distances remain unchanged | Recompute effective neighbors, weights, and fallback for the column. If one missing label triggers wider search for the whole group, check whether other columns also use the expanded results. |
| Joint constraints or forecast reconciliation | Unchanged independent base models | Rebuild eligible joint error records matched on horizon and forecast origin. Recheck reconciliation weights and all affected outputs together. |

**Measured check. Overall loss falls while the first column fails its requirement.** Use the shared split from [Chapter IX §8.3](../outputs/sharing.md#83-output-units-determine-split-weights-in-shared-partitions), changing only the training units of column two. Take all four equally weighted binary combinations $(x_1,x_2)$ and responses $(2x_1,cx_2)$. Fit both columns with scikit-learn 1.7.1 `DecisionTreeRegressor(max_depth=1, random_state=0)`, which selects one shared split by [squared-error impurity averaged across outputs](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_criterion.pyx#L1073-L1119). Divide second-column predictions by $c$ to restore original units and compute errors on the same four points. For a per-column comparison, wrap the same stump in `MultiOutputRegressor`. Prespecify evaluation loss $(L_1+8L_2)/9$ and require no increase in first-column loss to test both overall and column-specific criteria.

| Fit | Selected feature | Original-unit mean squared errors $(L_1,L_2)$ | Evaluation loss |
|---|---|---|---:|
| Shared tree, $c=1$ | $x_1$ | $(0,1/4)$ | $2/9$ |
| Shared tree, $c=3$ | $x_2$ | $(1,0)$ | $1/9$ |
| One tree per column, $c=1$ or $3$ | $x_1,x_2$ respectively | $(0,0)$ | 0 |

At $c=3$, the second column contributes nine times as much squared error to split scoring. Multiplying its training loss by $1/9$ restores the original split. With this interface, divide the column by 3 before fitting. With evaluation weights fixed, the first column’s quality remains an adoption condition. The drop from $2/9$ to $1/9$ alone cannot justify switching. The separate trees used two splits, so control capacity when comparing sharing mechanisms. This check concerns objective and update dependencies only. It estimates no out-of-sample gain.

After defining the update scope, record each downstream component’s upstream versions, availability cutoff, and requests to replay. Retain components shown to be unaffected. For affected components with an exact conversion, convert first and compare. If conversion lacks supporting evidence or a refit changes the samples entering calibration, threshold selection, or fallback, include those results in reevaluation.

## 11. How to determine the scope of a change and verify rollback

### 11.1 Start at the first dependency that changes

Map training and serving dependencies separately. Training covers sample eligibility, upstream inputs, the training objective, selection, and refitting. Serving covers request interpretation, state actually read, scoring, calibration, and actions. At each dependency, ask whether the upstream change can alter the quantity consumed downstream. If the inputs are demonstrably equivalent for that use, stop tracing that branch. If they match only on sampled requests, report evidence from that limited replay. Unresolved dependencies cannot be presumed reusable.

| Changed premise | Check first | Conditions for reuse and next steps |
|---|---|---|
| Only a new batch arrives | Label availability, active window, order, and duplicate writes | Append when §8 permits. If old history must expire, verify deletion or recompute from the window. |
| Vocabulary, missing-value handling, scaling, or embeddings change | Old coordinate meanings, dimensions, precision, missing states, and inverse transformation | With an exact mapping, verify parameters, penalties, constraints, and optimization state separately. Irreversible merging usually requires rebuilding from raw inputs. |
| Constraints are added or relaxed, or the domain expands | Whether the old function and all transformations meet requirements throughout the new domain | Retain the function if feasible. Relaxation may permit a better solution. Seek evidence of gains before deciding to refit. |
| Target class order changes or a class is added | Class identities, parameter rows, output columns, cost matrix, and old calibrator | Apply pure permutations consistently by identity. A new class needs supervision, output capacity, and fresh checks of probability normalization. |
| An upstream baseline changes, arrives late, or goes missing | Version at the time, exclusions during training, and all ratios and residuals | Recompute correction targets only when eligible history under the new baseline can be recovered. Verify the path without a baseline and retain timed-out requests. |
| Index insertions, withdrawals, or candidate filters change | Eligibility, visibility, relative features, and caches under §10 | Keep updates local only where dependencies go no further. Update exposure, support, and evaluation scope. |
| Some outputs receive labels or maturity windows change | Applicability masks, joint support, denominators, and first shared step | Determine reuse per column. Check downstream chains, shared tuning, and error covariance. |
| Rounds are reselected, the final fit is repeated, or the model changes | Prefix and state actually used for scoring and differences between old and new scores | Reevaluate calibration, thresholds, combiners, and fallback rules fitted to the old scores. |
| Training sampling rates, class weights, or normalization change | Training design and weights actually received by each model | Future sampling leaves existing fitted models unchanged. For incremental models spanning multiple sampling regimes, verify whether a common correction is possible. |
| Only evaluation sampling or the deployment population changes | Which population changed and whether history still covers it | If only evaluation sampling changes, first revise how you estimate performance and quantify uncertainty. For deployment changes, also check support, conditional relationships, and probability validity. |
| Error costs or allowed actions change | Whether costs entered fitting and whether current outputs determine the new actions | With eligible probabilities and costs confined to decision making, retain the probability model initially and recompute and verify actions separately. |
| Exposure definition, response units, or pricing units change | Numerator, denominator, offset, column weights, penalties, and threshold units | Convert if equivalence holds. Otherwise reconstruct rate or total targets. Check zero exposure and exposure unknown at prediction time. |
| Required statistic, prediction horizon, or aggregation unit changes | Whether existing outputs and joint observations determine the new quantity | Add compatible means for additive quantities. Marginal quantiles by period usually cannot determine a total quantile. Obtain joint information or direct supervision. |
| Persistence, prediction interface, precision, or device changes | First divergence for a fixed fit on the same raw requests | Check processing order, input types, actual tree count, and external state. Repair scoring before considering refitting. |
| Training library, device, or solver changes | Objective, feasible set, defaults, sampling, and budget for the new fit | Repeat paired fits. Measure variation within each environment and differences across environments separately. Verify hard constraints and training and delivery costs. |

**A common version mismatch.** Suppose version $v$ samples and weights observations with positive effective contribution factors $a_{1v},a_{0v}$ that depend only on binary class. At the unconstrained population optimum of a strictly proper loss, training probability $q_v$ and source probability $p$ satisfy, for interior probabilities,

$$
\operatorname{logit}p=\operatorname{logit}q_v-\log(a_{1v}/a_{0v}).
$$

This follows from the ratio of weighted positive to negative mass. For an old factor ratio of 4 and score $q=0.5$, the theoretical correction gives $1/5$. Applying the next planned ratio of 9 prematurely to old scores would report $1/10$. During a phased release, the correction must follow **the model that produced the score**. Process requests by actual production version before combining them. Today’s training configuration cannot stand in for historical versions.

Suppose records from two periods are pooled and both have the same conditional target probability $p(x)$ given $x$. Let $\pi_v(x)$ be the conditional share of period $v$ in the source population. The pooled multiplier on the ratio of positive to negative mass is

$$
\frac{\sum_v\pi_v(x)a_{1v}}{\sum_v\pi_v(x)a_{0v}}.
$$

Even when each period’s ratio is constant, the pooled multiplier can vary with $x$. If conditional probabilities differ by period, the common $p(x)$ premise fails. Limited model capacity, penalization, arrival-order updates, and subsequent calibration can all break the exact optimum relationship. Treat source probability recovery as a hypothesis to test on eligible target-population observations. Avoid subtracting a shift already absorbed by calibration to that population.

### 11.2 Distinguish scoring migration from training migration

**First, freeze the fit and change only scoring.** Use the same requests and fitted state across the original interface, converter, and target runtime. Fix initialization, column meanings and order, class vocabulary, missingness patterns, effective rounds, threads, and external versions read. Record encodings, leaf or neighbor identities, raw scores, restored outputs, and final actions in sequence. Prespecify absolute and relative score tolerances. Check actions, hard constraints, and mandatory audit paths separately. When an intermediate layer is invisible, locate the discrepancy within the interval between two observable interfaces.

**Measured check. Two errors at one threshold.** Extend the single-precision boundary test in [Chapter VI §5.1](../forests/output.md#51-check-both-sides-of-a-threshold-missing-value-routing-and-sparse-storage) by checking the comparison operator independently. Fit a classification stump on one column with values 0 and 1 and corresponding class labels 0 and 1. Its root threshold is 0.5. The scikit-learn 1.7.1 [decision tree interface](https://scikit-learn.org/1.7/modules/generated/sklearn.tree.DecisionTreeClassifier.html) converts inputs to single precision on this path. Hold the threshold fixed and change either precision or the operator. The last two columns are manual comparisons with no external scoring engine.

| Input | Original interface and local reload, left if $\le$ | Double precision retained, left if $\le$ | Single precision, left if $<$ |
|---|---:|---:|---:|
| Single-precision predecessor of 0.5 | 0 | 0 | 0 |
| 0.5 | 0 | 0 | 1 |
| $0.5+2^{-26}$ | 0 | 1 | 1 |
| Single-precision successor of 0.5 | 1 | 1 | 1 |

Single-precision spacing immediately above $0.5$ is $2^{-24}$. The third input rounds to 0.5 first. Testing exact equality alone detects the changed operator but misses the double-precision discrepancy. Also replay true missing values, explicit zeros, unstored sparse entries, unseen categories, and extreme offsets. If the converter lacks a required branch, retain the source runtime or choose another supported delivery method.

**Second, change training separately.** Use identical data roles and budgets. Initially fix candidate split points, sampling, and starting scores. Recompute the first gradients, curvatures, child support, and leaf values. Then allow implementation-specific binning and sampling. If common cut points are impossible, record the candidate ranges available on each side. Compare prediction and cost distributions across several seeds. Equal integer seeds cannot guarantee identical underlying draws. If a training device change also restricts categorical features, constraints, or objectives, document the feasible-set differences and reconsider adoption.

**Verify resources and results together for parallel training.** Suppose training receives $C$ logical processors and runs $J$ simultaneous outer fits, each using up to $T$ threads in the same computational stage. If all enter that stage together, estimate demand at $JT$ threads. With $C=8$ and $J=T=8$, up to 64 compute threads compete for eight processors. First compare eight outer fits with one thread each against one outer fit with eight threads. Adjust concurrency for memory per fit. For nested tree and linear algebra libraries, account for the actual stages that overlap. Report time to finish the same job list, peak memory, and failures. With a search time limit, concurrency can also change which trials qualify for selection in §2.7.

`GridSearchCV(n_jobs=...)` controls outer jobs. Check inner Open Multi-Processing (OpenMP) and Basic Linear Algebra Subprograms (BLAS) thread limits separately. For `loky` workers, [joblib 1.5.3](https://github.com/joblib/joblib/blob/1.5.3/joblib/_parallel_backends.py#L221-L248) prioritizes explicit `inner_max_num_threads`. Without it, managed environment variables inherit existing values or typically default to `max(cpu_count() // n_jobs, 1)`. Check the tree library’s `nthread` or `num_threads` as well. [The threading backend lacks the same process-level safeguards](https://scikit-learn.org/1.7/computing/parallelism.html#oversubscription-spawning-too-many-threads). [threadpoolctl 3.6.0](https://pypi.org/project/threadpoolctl/3.6.0/) can inspect or temporarily limit supported loaded pools in the actual fitting process. Avoid independent changes to shared pool limits by concurrent tasks in one process.

**Measured check. Did the settings reach the workers?** With `OMP_NUM_THREADS=1` set in the parent environment, two inspection tasks ran in different processes in this check. Set the `loky` backend to `n_jobs=2` and `inner_max_num_threads=2`. Inside each worker, temporarily apply `threadpool_limits(limits=1, user_api="openmp")`. Each read `libomp` limits of $2\to1\to2$. This verifies setting and restoring the limit alone. Scheduling does not guarantee two separate workers, and an unlisted BLAS library cannot be assumed single-threaded.

**Measured check. Does thread count change selection?** Reuse the first fold from [§7.3](refit.md#73-measured-check-separating-round-count-from-training-data) with 1,077 training and 270 validation rows. Set `nthread` in every `DMatrix` and in the training parameters to either 1 or 2. Fit independently twice per setting for 240 rounds and choose the prefix ending at the first global minimum of validation log loss. All four fits selected round 113. Relative to the first single-threaded run, the maximum absolute differences were zero for both per-round validation losses and all 4,500 class probability components on 450 fixed requests. No highest-probability class changed. This comparison used `predict` probabilities directly without renormalization. It tests repeatability only for this configuration.

[Floating-point summation order and distributed data partitioning](https://xgboost.readthedocs.io/en/release_3.2.0/faq.html) can change training results. Locate the first divergent decision when split gains nearly tie or improvement is close to the stopping threshold. For distributed replay, record process counts, shard-to-worker assignments, row order, reduction method, and failure retries. Define acceptable differences before evaluation.

- For bitwise reproduction, fix runtime, parallel execution, and partitioning and compare the specified arrays and states. If the path fails this requirement, restore verified deterministic settings or stop migration.
- For statistical tolerances, repeat fits within each configuration before pairing by seed and request across configurations. Prespecify separate bounds for differences in loss and predictions and for action reversal rates in critical groups. Quantify uncertainty at the independent sampling unit. Hard constraint violations and prohibited action changes must both be zero on the acceptance set. Finite checks cannot substitute for a required proof over the full domain.

Even zero observed action changes require a sample size check. For two fixed models and $n$ independent, identically distributed requests with reversal probability $p$, the probability of zero reversals is $(1-p)^n$. With none observed, the exact one-sided 95% upper confidence bound is $1-0.05^{1/n}$. At $n=450$ it is about 0.664%, insufficient to establish a rate below 0.1%. Reusing the same requests in four fits cannot multiply the denominator by four. This calculation illustrates precision under independent sampling. It gives no direct production guarantee for the fixed stratified sample above.

**Third, verify the scope of the storage format.** [scikit-learn’s persistence guidance](https://scikit-learn.org/1.7/model_persistence.html) does not support restoring fitted objects across different scikit-learn versions. Loading `pickle`-based formats can execute code. Use them only with verified provenance and integrity and a trusted dependency environment. Retain training code, references to data snapshots, exact dependencies, and fixed requests to verify recovery. For XGBoost, distinguish the [model format from version-dependent memory snapshots](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/saving_model.html). Save custom objectives, necessary transformations, evaluation rules, and state separately. If safe restoration is impossible, rebuild from verified inputs and finish migration checks in isolation before replacing the existing version.

### 11.3 Which versions must switch together?

A request may retrieve its encoder, index, model, and calibrator from separate services. Enumerate reachable combinations before release, including lingering old processes, retries on another machine, unexpired caches, and partial service rollbacks. Record compatibility by component version and content identity. Resolve the combination at request start. Repeatedly looking up mutable aliases can mix versions within a single request.

**Measured check. Two linear models that are each correct.** Fitting `StandardScaler` separately to single columns $(0,2)$ and $(2,6)$ gave mean and scale pairs $(1,1)$ and $(4,2)$. Let $z_0=x-1$ and $z_1=(x-4)/2$ be the old and new transformations. By §4.4, old score $2z_0-1$ becomes $4z_1+5$. Both equal $2x-3$. Crossing transformations and coefficients at $x=2$ gives

| Input transformation | Old coefficients $2z-1$ | New coefficients $4z+5$ |
|---|---:|---:|
| Old $z_0$ | 1 | 9 |
| New $z_1$ | $-3$ | 1 |

The matched versions agree on the entire real line. Rolling back only coefficients while keeping the new transformation can reverse the sign. When an atomic switch is impossible, first deploy an adapter accepting both versioned inputs, verify scores after conversion, and then switch producers. Retire compatibility paths only after all old requests, caches, and retries have cleared. If a mixed combination lacks a verified interpretation, reject it and use an available complete version.

**Query encoder and index.** Validation of $(E_0,I_0)$ and $(E_1,I_1)$ for old and new encoders and indexes gives no approval for $(E_0,I_1)$ or $(E_1,I_0)$. If rolling back the query encoder, also restore the old index and matching decoder settings or establish a usable mapping $T$. For instance, if all reference and query vectors satisfy $E_1=R E_0+b$ with a common orthogonal transformation $R$ and translation $b$, then $T(z)=Rz+b$ preserves exact Euclidean distances. This result does not cover translations under cosine distance, quantization error, approximate search misses, record eligibility, index coverage, or tie order. Check actual identifiers, distances, weights, fallback, and final actions. Keep current withdrawals effective when restoring the old version.

### 11.4 Checks from saving through deployment

| Stage | Action | If a problem arises |
|---|---|---|
| Save and archive | Save model, immutable version, parent state, input definitions, dependencies, monitoring history, and representative requests. Resolve mutable aliases to specific versions. | Stop loading if provenance, access authorization, or integrity cannot be verified. |
| Load independently | Start a fresh process with target dependencies and device. Check the first cold-start request and later batches. Read back actual parameters and exercise required paths. | Keep the current version if loading fails. Fix the loading procedure first for mismatched settings. |
| Compare on mirrored requests | Give both versions identical requests. Let the candidate log results only. Isolate writes, billing, notifications, model updates, and other side effects. | Locate the first divergence in path, input, score, or action. This comparison alone cannot estimate benefits caused by new actions. |
| Expand traffic in stages | Prespecify assignment unit, observation period, capacity, and rollback criteria. Monitor errors, tail latency, resources, missingness, fallback, hard constraints, and action distributions. | Block or revert on a hard limit. Until labels mature, draw conclusions only about observed quantities. |
| Recheck quality independently | With equal follow-up, recheck primary metrics, critical outputs, and action costs. Identify requests that switched paths. | Report uncovered strata separately. Retain the reference or extend observation when adoption criteria remain unmet. |
| Roll back and restart | Restore compatible versions for traffic and writers. Align processing positions, idempotency keys, and withdrawals. Check the first request and then the next update. | If recovery of update state remains uncertain, freeze updates and continue on an eligible path or approved fallback. |

The [MLflow model registry](https://mlflow.org/docs/latest/ml/model-registry/workflow/) supports reassignable aliases for specific versions, useful for pointing to the current candidate. Historical records still need the resolved version and actual loaded object. In TensorFlow Extended (TFX), [Evaluator](https://www.tensorflow.org/tfx/guide/evaluator) can compare prediction quality with a baseline, [InfraValidator](https://www.tensorflow.org/tfx/guide/infra_validator) tests loading in an isolated model service and can issue requests, and [Pusher](https://www.tensorflow.org/tfx/guide/pusher) can use validation results to decide whether to deploy. These actions answer different questions. Sending only inputs that parse successfully leaves output meaning unverified.

[Amazon SageMaker’s canary deployment guidance](https://docs.aws.amazon.com/sagemaker/latest/dg/deployment-guardrails-blue-green-canary.html) illustrates coexistence of old and new instances, monitoring alarms, and an automatic switch back. Alarms cannot observe outcomes that have yet to arrive. When the observation period is shorter than the label window, retain quality review and recovery plans after availability checks pass. The checks above are engineering proposals informed by these mechanisms. Set traffic fractions, observation periods, and thresholds according to project risk, mature request counts, and available capacity.

### 11.5 Rollback during updates must account for completed writes

Suppose the old training state has consumed events through 100 and the new state through 106 during rollout. Restoring the old state with the new processing position loses events 101–106 from subsequent updates. Restoring the state at 106 and resuming from 101 counts them twice. Resume only with a matched state and position or a verifiable deduplication and replay procedure. For partitioned streams, keep progress per partition. If order affects updates, also retain a deterministic merge order or equivalent log.

Corrections and withdrawals after a state was saved often complicate rollback. Use the following sequence to restore an old version.

1. Pause conflicting writes. Identify the target version and its complete progress record. Preserve a record of unfinished operations.
2. Restore dependent parameters, feature state, index, cache versions, and processing positions from the same point. Apply current mandatory withdrawals and eligibility restrictions first.
3. Replay still-eligible changes in original order on an isolated path. If the old format cannot interpret new events, use an approved conversion or rebuild. Never skip unknown events and commit progress past them.
4. Check duplicate events, withdrawals, missing dependencies, the first responses, and the next update. Resume writes only after verifying compatibility.

**Verifying that deletion survives rollback.** Distinguish suppressing a record in responses, removing it from searchable state, and removing its influence on the learned model. The first two can take effect before the third. Each requires different evidence. When equivalence to retraining after deletion is required, fix the deletion scope and reference training procedure. Specify whether comparison concerns results at a given random state or the distribution of models from randomized training.

| Affected state | Direct action | What remains to verify or repeat |
|---|---|---|
| Neighbor index in §10.4 | Block the identifier in both generations, remove records from caches and replicas, and check returned sets. | Graph edges, centroids, or quantization codebooks may still depend on the record. For equivalence to indexing after deletion, validate the repair algorithm or rebuild affected structures. |
| Ridge regression in §8.4 | With fixed representation and current effective weight $w$, subtract $(wxx^\top,wxy,w)$ from $(A,g,W)$. | Recompute the penalty under the original rule, solve again, and check rank and numerical error. Recompute scaling, imputation, or tuning first if they depended on the deleted row. |
| Gaussian linear mixed model in §9.4 | With fixed designs, subtract the row’s contribution from group cross-products, update counts, and remove empty groups. | With fixed population parameters, recompute within-group conditional distributions. If these groups also estimated population parameters, reoptimize and update all affected group predictions. |
| Ordinary greedy trees and sequential boosting | Retain independent submodels directly only if sampling, inputs, fitting, and selection are demonstrably unchanged after deletion. | Deletion can change early splits and later gradients. Without a verifiable local removal procedure, retrain from the first affected step. Exact deletion in [Brophy and Lowd (2021)](https://proceedings.mlr.press/v139/brophy21a.html) relies on specific forest structure and information retained during training. It cannot be applied directly to ordinary forests. |

When comparing with retraining after deletion, follow dependencies through out-of-fold features, residual tables, calibrators, and thresholds. In isolation, build a pre-withdrawal checkpoint using data permitted for the exercise. Apply current withdrawals during restoration, replay changes, then check queries and the next write. Any recovery path that could reintroduce withdrawn material disqualifies that checkpoint from direct rollback.

## 12. How to verify a fitting and update decision

### 12.1 Replay the actual release cycle

> **Review example. Weekly updates for production batch duration prediction**
>
> Each week, identify the historical records eligible for fitting. As in [Chapter I §7.5](../selection/comparison.md#75-apply-the-criteria-to-two-selection-problems), predict batch duration before work begins. Evaluate mean absolute error across eligible batches starting in the next calendar month. The start time determines the evaluation cohort. The request time determines which inputs and model version are available. If a deployment issues the request at the start of work, reproduce that cutoff separately. A variant is a combination of product specification and process route. Final duration becomes available only after completion and record verification.
>
> Each week, use an independent list of batch starts to check expected records and time units by production line. By start week and variant, distinguish completed but unreported batches, work still in progress, and unknown status. If an entire line stops reporting, suspend automatic updates on that batch of data even if mean absolute error falls on the remaining records. Handle work proceeding normally under the separate censoring rule.
>
> Replay each week using prespecified cutoffs and the release procedure. On data eligible at the time, compare direct conditional median prediction with an additive correction to a reference available at the same time. Under absolute loss, with request conditions fixed and the reference known, adding the reference back to the residual median recovers the duration median. Restricted models may still differ in function class, penalty center, and input availability. If a fitted model supplies the reference, generate training references under the upstream isolation rules in §3 and save the version actually used in production.
>
> For batches still running at cutoff, only a lower bound on duration is known. Keeping only recent completed batches systematically favors short durations. Use cohorts with adequate follow-up and inspect the unfinished fraction and remaining selection bias. To include right-censored observations, choose an objective that handles this observation process. Elapsed time is not completed duration.
>
> Count each evaluation request once, using the version active at its arrival. For weekly updates within a month, combine weekly responses at actual activation times. Avoid counting batches repeatedly in overlapping next-month windows. Whether outcomes maturing midmonth can feed later automatic updates depends on the prespecified dynamic procedure. Reserve separate evaluation for any manual retuning or reselection. To evaluate one model frozen for a month, complete selection at the start of the month and suspend updates throughout it.
>
> If a reference arrives late, follow the verified path without a reference under the timeout in force for that request. Record latency, coverage, and prediction error on both paths and calculate overall mean absolute error on the same request population. Report previously unseen variants and missing-reference cases separately. If removing the reference, eliminate its dependencies from inputs, ratios, correction targets, caches, and fallback together, then compare feasible alternatives again.

### 12.2 Release and recovery checklist

| Check | Acceptable evidence | If unconfirmed |
|---|---|---|
| Eligibility | Reconstruct training rows, label versions, weights, transformations, and group boundaries for any fold. Explain each exclusion. | Limit affected search and evaluation claims. Repeat under correct boundaries. |
| Refit inputs | Partitions and primary keys are complete. Units and label revisions are traceable. Support can be recomputed by season and observation length. | Quarantine suspect snapshots, retain the last verified processing position, and check whether current service can continue. |
| Search and elimination | Replay proposals and promotions in actual receipt order. Sample early eliminations to assess their cost. | Restore logs or repeat the search and evaluate independently again. |
| Upstream dependencies | Trace each preceding prediction to all fits that generated it. Exclusions match actual use. | Regenerate eligible upstream scores or remove the dependency. |
| Objective conversion | The choice between fixed parameters and fixed penalties is explicit. Weights, column units, and constraints agree. | Revisit objective definition and candidate search. |
| Selected state | Independently recompute key round metrics and explain the stopping point and function actually delivered. | Recover checkpoints or repeat selection. Limit claims that cannot be verified. |
| Final refit | Eligible samples, budget, transformations, version, and independent evaluation plan have their own record. | Retain the previously supported option. |
| Prediction reproduction | Replay representative and boundary requests after loading. Actual routes, outputs, and actions meet requirements. | Block incompatible combinations and repair interfaces or runtime state first. |
| Parallel training | Verify threads, partitions, and peak resources. Repeated fits and paired comparisons meet tolerances with no observed hard constraint violations. | Limit parallelism, locate the first discrepancy, and restore a verifiable environment. |
| Diagnostic reproduction | Recover historical sampling, exclusions, evaluation, and correction evidence. | Suspend affected diagnostics and dependent decisions while retaining valid scoring capability. |
| Training continuation | Resume at matching progress and compare parameters, scores, schedule, and subsequent state on the same update. | Freeze updates or refit from trusted data. Avoid claims of trajectory continuity. |
| Update scope | Identify state to retain, convert, recompute, refit, or disable individually. | Address the earliest invalid dependency first and recheck direct and indirect users. |
| Deletion and removal | Distinguish suppression in responses from removing training influence. Check post-deletion state and indirect dependencies as agreed. | Block affected read and recovery paths and recompute or retrain. |
| Rollback | Test the restored combination, withdrawal list, first predictions, and first write after recovery. | Narrow or defer release when recovery cannot be assured. |

One-time offline prediction needs no full optimizer state for training that will never resume. Calibration or residual construction based on historical exclusions requires recoverable exclusion evidence in addition to the scoring file. Verify each actual commitment and limit the corresponding capability precisely when state is missing.

### 12.3 Direct remaining questions to the relevant analysis

For prediction and calibration in [Chapter XI §10.1](../predictions/replay.md#101-identify-what-changed), provide the active model identity, raw scores and units, class and output order, transformations already reversed, eligible calibration requests, unavailable paths, and paired results for the old and new models. Identify scores from submodels, out-of-fold predictions, or earlier fits and requests that switched to fallback after the change.

If results still fall short, provide **the first point of divergence** for diagnosis in [Chapter XII §1.3](../diagnosis/triage.md#13-find-the-first-comparison-by-symptom). Under the same request and information conditions, specify the last matching step, which substitution changed the result, and which factors remain entangled. If an incorrect input version, prediction range, or restored state already explains the discrepancy, correct that issue before deciding whether refitting or replacing the model is worthwhile.
