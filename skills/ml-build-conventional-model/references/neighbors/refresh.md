# Isolate retrieval losses and manage updates

Chapter VII · [§1–2](reference.md) · [§3–4](estimate.md) · [§5–6](local.md) · [§7–8](search.md) · **§9–10**

Compare full, visible and retrieved sets on the same requests. Use §10 for a changed encoder, late label, index replacement or rollback.

[9. Separate visibility, retrieval misses, and fallback on the same requests](#9-separate-visibility-retrieval-misses-and-fallback-on-the-same-requests) · [10. Incremental updates, rollback, and release checks](#10-incremental-updates-rollback-and-release-checks)

Reported checks used scikit-learn 1.7.1. The search checks used Faiss 1.10.0 and hnswlib 0.8.0.

Inverted file (IVF).

## 9. Separate visibility, retrieval misses, and fallback on the same requests

### 9.1 Use exact results to choose which changes to investigate

**Reported check of ten-class probabilities.** The [`load_digits` dataset](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_digits.html) contains 1,797 handwritten digit images, each represented by 64 pixels with values from 0 to 16. This is the test portion of the [University of California, Irvine (UCI) optical handwritten digits dataset](https://doi.org/10.24432/C50P49). The example makes a new stratified split within that portion, assigning 1,347 images to the reference set and 450 to queries. The split is by image without writer isolation, so the results cannot estimate performance on new writers. All parameter comparisons reuse the 450 queries to locate changes. There was no independent confirmation after selection.

Use Euclidean distances on raw pixels. Compare squared distances first, breaking ties by increasing original row index. With all references, 10 of 450 queries tied at the fifth and sixth distances. With the visible set in §9.2, four queries had this boundary tie. No query had zero distance to a reference. Normalize $d_i^{-\gamma}$ over the selected $k$ records and sum by class to obtain probabilities. Choose the most probable class, favoring the smaller digit in ties. The metric is the arithmetic mean of per-row multiclass Brier losses $\sum_{c=0}^{9}(\widehat p_c-\mathbf 1\{Y=c\})^2$, without dividing by the number of classes. Report misclassifications separately.

| $k$ | Median $k$th distance | Uniform Brier | Inverse-distance Brier | Inverse-squared-distance Brier | Inverse-distance errors |
|---:|---:|---:|---:|---:|---:|
| 1 | 16.64 | 0.03111 | 0.03111 | 0.03111 | 7 |
| 3 | 19.72 | 0.03111 | 0.03074 | 0.03044 | 7 |
| 5 | 21.28 | 0.03040 | 0.02957 | 0.02888 | 7 |
| 9 | 23.47 | 0.03506 | 0.03349 | 0.03207 | 10 |
| 17 | 26.48 | 0.05232 | 0.04766 | 0.04335 | 12 |
| 33 | 29.69 | 0.08918 | 0.07825 | 0.06749 | 20 |
| 65 | 33.87 | 0.14340 | 0.12584 | 0.10673 | 29 |

Multinomial logistic regression with a squared penalty on coefficients, fitted after dividing all pixels by 16, gave Brier loss 0.06537 and 17 errors. [Chapter VI §§8.3–8.4](../forests/stability.md#83-recompute-predictions-on-public-data-using-the-first-b-trees-of-each-forest) use the same stratified split (seed 42) and multiclass Brier definition. A 256-tree extremely randomized ensemble using all rows, 16 candidate features per node, and a minimum of one row per leaf had mean loss 0.09020 across six seeds. Here exact inverse-distance prediction with five neighbors gave 0.02957 and seven errors. Shared queries permit comparison of these configurations on this split. They establish no general ranking of model families. In particular, distinguish averaging losses across seeds from pooling the six probability sets before scoring.

Inverse-distance predictions at $k=1,3,5$ had equal error counts but different probability losses. Expanding from 5 to 65 neighbors, putting more weight on nearby points mitigated some loss without recovering the small-neighborhood results. The rest of this section fixes $k=5,\gamma=1$ to separate neighborhood choices from retrieval changes.

### 9.2 Construct a reproducible visible set and partitioned search

This example simulates **missing index entries only**. The global model and radius rule can use the full reference set $A$. The neighbor index sees only $V$, a random subset of 1,077 records. Sort the reference identifiers, draw without replacement with `default_rng(0)` and sort the selected identifiers again. Neither labels nor distances determine the 270 omissions. This does not simulate actual write-delay distributions or imply that the global model may use immature labels. If production omissions cluster among newly introduced entities or recently completed events, replay the actual records.

The fallback rule uses the empirical lower 0.9 quantile of the squared distance to the fifth neighbor within the full reference set after self-exclusion. The result was 715. Switch to logistic regression if the query’s fifth squared distance strictly exceeds 715. The logistic predictor used `C=1`, `solver="lbfgs"`, `tol=1e-8` and `max_iter=2000`. Fit 32 centroids on $V$ with `KMeans(n_clusters=32, init="k-means++", n_init=1, algorithm="lloyd", random_state=0)`. Generate candidates from lists corresponding to the closest $P$ centroids, and retrieve the original vectors for exact ranking. No vector compression occurs. All approximation comes from unvisited partitions. Lists have 13 to 61 rows, so even probing one returns five records.

Keep one stable identifier per reference. Rank first by distance and then by identifier. For inverse-distance weights take the square root of the squared distance first and handle exact matches separately. Compare the full and visible sets with exhaustive search, then compare exhaustive and approximate search on the same visible set. Vary the number of partitions visited. When all partitions are included, the neighbor lists must agree under the same distance and tie rules.

### 9.3 Why do changes with similar recall have different consequences?

The table averages the fraction of exact top-five neighbors retrieved per query. Missed mass uses the exact weights in §8.3. A probability change means at least one class probability changed by more than $10^{-12}$ in absolute value. Class changes refer to the baseline in the same row. Errors refer to true labels. Fallback is disabled here.

| Path on the right | Exact baseline | Mean recall | Mean missed mass | Probabilities changed | Classes changed | Brier | Errors |
|---|---|---:|---:|---:|---:|---:|---:|
| Full exact | Full | 1.00000 | 0 | 0 | 0 | 0.02957 | 7 |
| Visible exact | Full | 0.79733 | 0.20143 | 27 | 2 | 0.03091 | 7 |
| Probe 1 list | Visible | 0.79156 | 0.20482 | 41 | 12 | 0.06725 | 19 |
| Probe 2 lists | Visible | 0.95111 | 0.04739 | 26 | 6 | 0.04186 | 11 |
| Probe 4 lists | Visible | 0.99289 | 0.00706 | 9 | 0 | 0.03461 | 7 |
| Probe 8 lists | Visible | 0.99956 | 0.00039 | 1 | 0 | 0.03064 | 7 |
| Probe 16 lists | Visible | 1.00000 | 0 | 0 | 0 | 0.03091 | 7 |
| Probe 32 lists | Visible | 1.00000 | 0 | 0 | 0 | 0.03091 | 7 |

Moving from the full to the visible set changed neighbors for 303 queries. For 276, all neighbors before and after replacement belonged to the same class, leaving probabilities unchanged. The remaining 27 changed probabilities and two changed class. Total errors stayed at seven. Moving from exact visible search to one probed list changed neighbors for only 222 queries. For 181 of these, all old and new neighbors shared one class. Probabilities changed for 41, and 12 switched from correct to incorrect. Both comparisons missed about 0.20 of the weight on average, yet loss rose by 0.00134 and 0.03634, respectively. **Similar missed mass can produce very different numbers of changed decisions.** Probability changes depend on old and new classes and their weights. Decision changes also depend on the original margin. Loss changes depend on the true labels as well.

**Record-level check for original row 1242.** With eight lists probed, the only query with changed probabilities had true class 1. Exact visible search returned original indices $(1298,1178,1556,244,1582)$, squared distances $(364,524,615,758,822)$, and classes $(1,1,1,2,9)$. Row 244 was missed and replaced by row 1546 at squared distance 846 with class 1. The missing exact weight was 0.17494. Class 1 probability rose from 0.65707 to 0.83042 and this query’s Brier loss fell from 0.17643 to 0.05751. Dividing the reduction by 450 accounts for the roughly 0.00026 lower mean loss with eight lists than with exact search. One favorable replacement cannot establish a stable regularization benefit from approximate retrieval.

Rebuilding lists from scratch with only the `KMeans` seed varying from 0 through 5 kept inputs, split, and other parameters fixed. Probing four lists yielded mean recall from 0.98756 to 0.99289, Brier loss from 0.02932 to 0.03641, and zero to two class changes. Even 16 lists missed full recall once. These ranges describe sensitivity to random index construction on the same requests. They provide no confidence interval for risk on new data.

### 9.4 Fallback changes the value of additional search

| Path with construction seed 0 | Fallback count | Local Brier on those requests | Global Brier on the same requests | Overall Brier with fallback | Total errors |
|---|---:|---:|---:|---:|---:|
| Full exact | 50 | 0.15476 | 0.23878 | 0.03891 | 9 |
| Visible exact | 68 | 0.11732 | 0.20931 | 0.04481 | 12 |
| Probe 1 list | 99 | 0.27902 | 0.19204 | 0.04811 | 14 |
| Probe 2 lists | 73 | 0.16288 | 0.19689 | 0.04738 | 13 |
| Probe 4 lists | 68 | 0.14184 | 0.20931 | 0.04481 | 12 |
| Probe 8 lists | 68 | 0.11557 | 0.20931 | 0.04481 | 12 |

For exact visible search, fallback increased overall loss by about $(68/450)(0.20931-0.11732)=0.01390$. With one probed list, the same rule reduced overall loss. One reason is that missing nearby records artificially inflates the fifth distance. This sent 31 additional requests to the global model. A large observed radius can reflect genuine sparsity or insufficient search. Consider one more search for queries about to fall back before deciding whether to switch. Account for tail latency on those requests.

With four and eight lists, every query whose probabilities differed from exact visible search fell within the same 68 fallback requests, including row 1242. Both paths therefore delivered exactly the same outputs as exact visible search with this fallback. Keep a radius limit mandated by comparability. If the threshold serves only to improve quality, these exact visible results do not support retaining it.

**Reported branch change with identical neighbors.** Replacing search on $V$ with `NearestNeighbors(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=1)` gave identical sets of five identifiers on every row in this check. For original row 599 the fifth squared distance was 715 by direct calculation. Squaring the interface’s returned Euclidean distance gave `715.0000000000001`. A strict test above 715 increased fallback count from 68 to 69. If the rule operates on squared distances, compare consistently on that scale and save boundary check results. If it operates on Euclidean distances, store and compare thresholds on that scale to avoid repeated conversion.

**Reported weight changes with unchanged neighbor sets.** Reuse the 1,077 visible records and 450 original queries from §9.2. Apply `sa_encode` and `sa_decode` from Faiss 1.10.0 `IndexScalarQuantizer` only to the reference matrix. Fit SQ8 exclusively on that visible matrix. Use decoded references and original queries in an exhaustive double-precision `cdist` search with the same ties and inverse-distance weighting. This isolates representation error from partition misses and differences in search routines. Use the original exact visible top five as targets and disable fallback first.

| Reference vectors | Hits out of 2,250 | Queries with changed sets | Mean missed mass $M$ | Mean total variation $D_{\mathrm{TV}}$ | Multiclass Brier |
|---|---:|---:|---:|---:|---:|
| Original pixels | 2,250 | 0 | 0 | 0 | 0.030909 |
| FP16 round trip | 2,250 | 0 | 0 | 0 | 0.030909 |
| SQ8 round trip | 2,245 | 5 | 0.002020 | 0.002357 | 0.031076 |

FP16 represents all integer pixels from 0 to 16 exactly. Under SQ8, 445 queries retained identical neighbor sets. Each had $M=0$, yet mean $D_{\mathrm{TV}}$ was 0.000339. Every one of the 445 had total variation greater than $10^{-12}$. Predicted classes stayed fixed across the batch, while probability loss increased. The equality $M=D_{\mathrm{TV}}$ in §9.2 assumes unchanged distances and relative weights on the common records. Quantization can violate this assumption. Use §8.3 to measure redistribution and [Chapter XI §9.6](../predictions/replay.md#96-measure-probability-changes-with-the-same-five-neighbors) to trace it to class probabilities and actions.

### 9.5 When does less computation reduce latency?

The table times only search calls returning indices and distances for the same batch of 450 rows. Each single-threaded measurement used two warm-ups followed by 21 consecutive timings with `time.perf_counter_ns` and reports the median. It excludes index construction, weighting, fallback, queueing under concurrency, and network costs. `exact(V)` includes a stable full sort per row. `search(P)` includes centroid selection, candidate concatenation per request, distance recomputation, and sorting by two keys. The final row uses `kneighbors(X[Q])` on the object fitted in the preceding section, including array row selection. The three implementations differ in computational routines and selection algorithms.

| Implementation | Mean reference vectors visited per query | Milliseconds per batch |
|---|---:|---:|
| `exact(V)` | 1,077 | 26.02 |
| `search(1)` | 37.33 | 3.23 |
| `search(2)` | 73.09 | 4.50 |
| `search(4)` | 138.84 | 7.38 |
| `search(8)` | 278.14 | 13.77 |
| `search(16)` | 557.55 | 26.69 |
| `search(32)` | 1,077 | 54.72 |
| scikit-learn exhaustive | 1,077 | 1.28 |

Every partitioned search also compares 32 centroids. The visible reference matrix holds $1077\times64\times8=551\,424$ bytes of data. The centroid matrix and 64-bit row indices in the lists add $16\,384+8\,616=25\,000$ bytes, excluding object overhead, training state, and temporary arrays. The double-precision distance matrix in `exact(V)` alone takes $450\times1077\times8$ bytes, about 3.70 MiB. Stable sorting needs additional indices and workspace.

**Reported check with candidates fixed and execution changed.** A separate timing comparison investigated per-request scheduling and array concatenation. For one list, it first replaced `np.concatenate([lists[h] for h in cells])` with `lists[cells[0]]`, still processing one query at a time. A second implementation grouped requests hitting the same lists by `tuple(sorted(cells))`, concatenated once per group, called `cdist` in batches, sorted each row by squared distance and original row index, and restored request order. Both variants reproduced every neighbor index, squared distance, and candidate count of the original implementation at matching $P$.

The next table times the same 450 queries, including list selection, grouped or row-wise processing, and restoration of results to request order. Each method had two warm-ups. Calls alternated in fixed order for 21 rounds. Times are median milliseconds per batch. The scikit-learn exhaustive baseline measured in the same run was 1.448 milliseconds. Each independent timing comparison uses its own baseline measured during the same run.

| Lists probed $P$ | Query–candidate pairs | Groups | Original row-wise | Skip single-list concatenation only | Group by list set |
|---:|---:|---:|---:|---:|---:|
| 1 | 16,800 | 32 | 3.390 | 2.946 | 1.657 |
| 4 | 62,478 | 185 | 7.308 | Inapplicable | 6.984 |

Skipping concatenation alone helped for one list. Grouping also reduced within-list distance calls from 450 to 32 and reorganized row selection, memory allocation, and sorting. Concatenation alone cannot explain the entire gain. Four lists yielded 185 groups, fewer chances to combine requests, and smaller savings. For individual arrivals without batching, these grouping gains do not apply directly.

The measurements reflect the cost of a Python prototype and optimized exhaustive search at this batch size. To decide when a compiled IVF or graph index pays off, increase collection size in stages on target hardware. Test single requests and target concurrency separately with fixed filters, minimum delivered quality, and fallback policy. Include original-vector retrieval and reranking. Latency improves only when time saved on distance calculations outweighs list selection or graph traversal, random memory accesses, and scheduling under the relevant load. The table implies no universal threshold for record count.

## 10. Incremental updates, rollback, and release checks

### 10.1 When does an arriving outcome actually change a prediction?

Record when the event occurred, the label qualified for use, a searchable version was published, the target replica could read it, and the prediction cache was invalidated. For a given request path, let $t_e$ be the earliest time the record becomes eligible, $t_v$ the earliest time both a compatible vector and the corresponding label are readable, and $t_c$ the earliest time the path stops serving stale cache entries that mask the change. If each condition persists once met and there are no other dependencies,

$$
t_{\mathrm{ready}}=\max(t_e,t_v,t_c),\qquad
\Delta_{\mathrm{serve}}=t_{\mathrm{ready}}-t_e.
$$

The four $t$ values are timestamps. $\Delta_{\mathrm{serve}}$ is an elapsed time. Some operations overlap, so summing all durations reported by adjacent systems can overcount. Measure replicas separately. With revocations or rollbacks, intersect validity intervals and reassess each request. Readiness only gives the record a chance to enter. A prediction may stay unchanged if the record falls outside the neighborhood, receives zero weight, or replaces an equal response at equal weight while other weights stay fixed.

**Check an end-to-end update with one insertion.** Fix the original weighting rule. Let $S$ be the original raw weight sum and $\mu$ the original mean. Insert a record with weight $v$ and response $y$, displacing one with weight $u$ and response $z$. If other raw weights stay fixed and the new denominator is positive,

$$
\mu'-\mu=\frac{v(y-\mu)-u(z-\mu)}{S+v-u}.
$$

Set $u=0$ when all records in a radius enter and none is displaced. For a response correction alone with unchanged distance, weight, and eligibility, the prediction should change by $w_i(Y_i'-Y_i)$. These identities can reveal cached stale labels, double counting at insertion, or a missing denominator. Recompute the entire procedure for adaptive bandwidth changes, group weight redistribution, slope refitting, or a switch across a fallback threshold.

**Arithmetic check.** Query 0 using the two nearest records weighted by inverse Euclidean distance. Initial coordinates 1 and 2 have responses 0 and 1, giving $1/3$. Inserting coordinate $1/2$ with response 1 displaces coordinate 2 and raises the mean to $2/3$. Correcting the new response to 0 lowers the mean to 0. Revoking the record and restoring coordinate 2 returns the prediction to $1/3$. Also replay duplicate delivery of the insertion, a correction arriving after revocation, and index deletion while a prediction remains cached. Duplicate messages must never create a second contribution. An expired version must never reactivate a revoked record.

### 10.2 Which layer should change, and when is rebuilding necessary?

| Change | Conditions for a local update | Signals to rebuild or suspend service |
|---|---|---|
| Response correction only | Vectors, eligibility, sampling, and distance are independent of the corrected label. Stable identifiers retrieve the new version. | The label entered supervised metric learning, historical features, the base model, or residual fitting, or affected caches cannot be located. |
| Additional references | Encoder, scales, codebooks, and identifier mappings remain compatible, and the index accepts updates. | New records concentrate in a few long lists, graph search costs rise, or recall for new sources consistently falls short. |
| Deletion, expiration, or revocation | Queries can immediately identify invalid records and search for replacements as needed. | Invalid records can still contribute, caches cannot be isolated, valid entries are too few, or deletion markers push search over budget. |
| Index structure or compression ratio | Original representations and stable identifiers remain available for a parallel build on the same snapshot. | Only irreversible approximate codes remain, making the required geometric relationships unverifiable. |
| Representation, scales, or supervised distance | Compatibility of the transformation is established over the required range, and mixed versions have been checked. | Ranking, radii, weights, zero distances, or training-time information boundaries change. |
| Base model, label definition, or forecast horizon | Historical baselines and responses can still be reconstructed on a common scale under the same information restrictions. | Reference residuals lack isolation, some new labels are immature, or historical errors no longer represent the new model. |

**Check quantization drift even with stable list lengths.** For an inverted file with product quantization (IVFPQ) of residuals, let $x_i$ be an incoming vector, $c_i$ its assigned coarse centroid, $r_i=x_i-c_i$ its residual, and $\hat r_i$ the residual decoded from the product codebooks. When new records reuse existing centroids and codebooks, their residuals may lie far from the old codewords even if list sizes stay balanced. Track medians and high quantiles of both $\|r_i\|$ and $\|r_i-\hat r_i\|$ by ingestion period and source. The former measures distance to the centroid, the latter reconstruction error. Compute both on samples with retained original vectors.

| Comparison on the same snapshot | Primary check | Next step |
|---|---|---|
| Exhaustive original-vector search over the visible set versus selected lists only | Are recent records in unprobed lists? | Expand probing and compare with refitting coarse centroids. |
| Fixed selected lists, original-vector top $k$ versus compressed top $L$ | Are intended neighbors lost before reranking? | Increase $L$ and compare with updating codebooks or increasing code length. |
| Fixed candidates, selection and weighting by compressed versus original distances | Neighbor replacements, shared weight shifts, zero distances, and fallback changes | Recheck total variation in §8 and actual loss to decide whether to retain originals. |

[Baranchuk et al. (2023, §6.3, Table 4)](https://openaccess.thecvf.com/content/ICCV2023/papers/Baranchuk_DEDRIFT_Robust_Similarity_Search_under_Content_Drift_ICCV_2023_paper.pdf) fixed the budget at 6,000 distance computations in a June 2022 VideoAds comparison with `IVF16384,OPQ32`. With direct encoding, the difference in top-ten neighbor recall (10-recall@10) between a full rebuild and no update was $0.548-0.501=0.047$. With residual encoding, it was $0.587-0.522=0.065$. This supports examining drift by encoding method. The full difference cannot be attributed to codebooks alone. After changing centroids or codebooks, interpret old residual codes with the centroids and codebooks used at encoding time. Maintain a decoder for each generation or reencode the original vectors and verify them before switchover.

With a read-only main index and a writable incremental index, determine the currently authorized version for each stable identifier first. Suppress older versions even when they are closer. If the layers partition valid records without overlap and each returns its exact top $k$, merge by the same total order. If older entries are invalidated only after merging, fetch additional main-index records as needed. Verify candidate recall independently for approximate graphs or compressed layers. During a merge, specify which layer accepts new writes and at which version reads switch.

[Singh et al. (2021, FreshDiskANN)](https://arxiv.org/abs/2105.09613v1) combine a long-lived index on a solid-state drive, temporary in-memory indexes, and deletion records through background merges. [Figures 7 and 8](https://arxiv.org/pdf/2105.09613v1#page=12) compare merge progress and query cost. Figure 8 shows smoothed mean search latency, from which tail percentiles cannot be inferred. Suppose records enter the merge backlog at long-run rate $\lambda$ and processing sustains rate $\mu$ in the same units, with no other departures. For $\lambda>\mu$, the backlog grows at about $\lambda-\mu$ per unit time. Even with spare average capacity, merges competing for read bandwidth can push tail requests beyond limits. Load tests should cover write bursts, background merges, cleanup of old versions, and replicas catching up.

Derive update frequency from operating requirements. Suppose eligibility may precede availability by at most $D$, a record that becomes eligible enters a snapshot within $T$, and $B$ bounds the time from snapshot capture through refresh of all target replicas and invalidation of affected caches. With no backlog or missed batch, $T+B\le D$ suffices. If only percentiles are available, measure the end-to-end delay distribution directly. For revocations and access restrictions that tolerate no delay, enforce them immediately on reads and block affected outputs until verification.

### 10.3 Equal dimensions do not establish compatibility

Let old references $a=(1,0),b=(0,1)$ have responses 0 and 1, and let the old query be $(1,0)$. A new encoder swaps the two coordinates of every vector. Transforming query and references together preserves all Euclidean distances. Updating just one side switches the nearest neighbor from $a$ to $b$.

| Query encoding | Reference encoding | Distances to $a,b$ | One-neighbor prediction |
|---|---|---|---:|
| Old | Old | $(0,\sqrt 2)$ | 0 |
| New | New | $(0,\sqrt 2)$ | 0 |
| New | Old | $(\sqrt 2,0)$ | 1 |
| Old | New | $(\sqrt 2,0)$ | 1 |

Before release, enumerate combinations that can actually coexist. Include query-only rollback, an old cache with a new index, staged shard migration, and an incremental layer upgraded first. For dimensionality reduction in §2.4, bind the centering vector, projection matrix, retained dimension, normalization order, and index to one version. Switch the query cache with them. If the new coordinates are a known common orthogonal transformation of the old ones, transform queries back to reuse the old Euclidean index. If only $d'=c d$ with $c>0$ is known, convert radii, bandwidths, and stabilizing constants as well. A monotone transformation preserving ranks need not preserve weights or justify pruning in the original index.

[Shen et al. (2020, equations 1 and 2)](https://openaccess.thecvf.com/content_CVPR_2020/papers/Shen_Towards_Backward-Compatible_Representation_Learning_CVPR_2020_paper.pdf) distinguish compatibility conditions between vectors from empirical compatibility assessed on fixed queries and a fixed gallery. For a predictor mixing versions, also verify distance units, response associations, final loss, and constraints. Separate tests of old and new indexes cover only the first two rows.

**Matching predictions may be insufficient for rollback.** Recovering a past output requires at least the versions and inputs used then. Explaining why a reference was excluded also requires the visible records, candidates, filtering, and search state at that time. Maintaining the old index may additionally require codebooks, external identifier mappings, deletion markers, incremental logs, and merge progress. If retained information supports only the first task, state that the other two cannot be reproduced. When rolling back a model or index, filter again using revocations currently in force so that an old snapshot cannot restore invalid records.

**Constraints on original inputs must hold through neighbor changes.** Suppose predictions must be nondecreasing in a scalar input. A one-neighbor predictor has references 0 and 2 with responses 1 and 0. Both regions have constant predictions, yet moving the query from 0.99 to 1.01 drops the prediction from 1 to 0. A sufficient case for monotonicity has strictly increasing reference inputs, nondecreasing responses, fixed eligibility, and nearest-point selection by one-dimensional absolute distance. Queries then cross adjacent midpoints in order. Resolve ties with an allowed adjacent value. Recheck if eligibility, embeddings, neighbor count, or fallback change with input. Local residual corrections can also break baseline monotonicity. For ordered queries $x\preceq x'$, an additive correction must satisfy $c(x')-c(x)\ge-[b(x')-b(x)]$. Finite spot checks cannot replace a required guarantee across the domain.

### 10.4 Use monitoring signals to find the first discrepancy

| Observation | First comparison | When to stop the current adjustment |
|---|---|---|
| New labels are available but predictions do not move | Choose a request whose result should change under §10.1. Check eligibility, visible version, returned identifiers, contributions, and cache in order. | Stop investigating write delays when the record is active and the formula implies no change. |
| Local coverage drops sharply | On one snapshot, compare all eligible records, visible records, and actual candidates. Check distance units, filters, search depth, and invalidation markers. | More search cannot supply support absent even from exact visible search. |
| Recent records are consistently missed | Check visibility and recency ranking first. Fix selected lists, compare original and quantized vectors, and inspect out-of-range rates and reconstruction errors by ingestion time. | If exhaustive distance truncation already misses high recency-adjusted scores, change candidate rules first. For discrepancies arising only after quantization, check codebooks as in §10.2. |
| Recall stays high while probabilities or quantiles deteriorate | Compare missed mass, recompute weights at fixed identifiers, and inspect cumulative mass near the quantile and switches between prediction paths. | If exact results are equally poor, examine representation, sample support, and target. |
| Predictions fluctuate despite many neighbors | Aggregate weights by group, remove major sources, and check local linear estimability, negative weights, and tail sources. | Stop simply increasing $k$ if additional neighbors supply no new directions or independent sources. |
| Corrections deteriorate after a base-model upgrade | Fix the new baseline, requests, and references. Compare disabling correction, retaining old residuals, and a valid rebuild. Inspect $2ec$ and $c^2$. | If disabling wins without stable conditional benefits from correction, disable it and retain independent errors for the new version. |
| Offline batches and individual online requests disagree | Replay the same request, successively fixing scale estimates, precision, search parameters, ties, label versions, and cache. | Once the first step changing the result is known, repair it before evaluating the model again. |
| Tail latency rises | Separate centroid selection, traversal, transfer, reranking, estimation, and fallback by shard and filter fraction. Include background merge periods. | If retrieval is already a small share of latency, stop sacrificing neighbor quality for faster search. |

[Rule 29 in Google’s Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml/) recommends retaining features actually used at serving time to check for training–serving discrepancies. Within retention limits, neighbor systems should also save record identities and versions, snapshots, distance units, search settings, filtering reasons, weights, prediction paths, and intermediate outputs for an auditable sample of requests. If raw inputs cannot be stored, specify at least which states can be recovered and which historical questions will remain unanswered. Aggregate metrics cannot replace per-request replay.

### 10.5 Five decisions before release

1. **Is the information eligible?** Test labels still pending, labels available but absent from the index, version corrections, same-source duplicates, and revocations separately. Close prohibited information paths first.
2. **Does local estimation help?** Exact search over all eligible records should offer enough value over a feasible baseline on independent requests. Stratify by radius, source, and time to establish where local estimation should operate. Verify actual fallback if benefits are confined to some regions.
3. **Can the delivered quantity be reproduced?** Calculate one prediction by hand from stable identifiers, distances, and responses. Also test conflicting zero distances, last-place ties, empty neighborhoods, tiny total weights, quantile jumps, and local rank deficiency. Check any monotonicity, range, or proportionality requirements across changes in neighborhood membership. A nonnegative weighted average stays within its current response range but offers no automatic monotonicity across queries.
4. **Are retrieval error and cost acceptable?** Hold the estimator fixed and compare full exact, visible exact, and actual search on the same requests. Judge final loss differences against the degradation permitted by the task. Check critical groups, hard constraints, memory, concurrent latency, and performance during updates separately. When requests share entities or periods, pair or block by the corresponding units to estimate uncertainty. For new loss minus old loss, an interval whose upper endpoint fails to fall below the prespecified degradation margin does not establish noninferiority. Equivalence requires both endpoints inside prespecified equivalence bounds.
5. **Can updates and fallback run as intended?** Verify outputs during mixed-version operation and rollback. Read back search parameters after reloading and check neighbors, distances, weights, and final actions for fixed requests. Specify permitted actions separately for no eligible neighbors, an unreadable index, incompatible baseline versions, and insufficient historical residuals. If only near-exhaustive search meets requirements, compare a simpler exact implementation first. If exact predictions themselves show no stable gain, stop optimizing the index.

For further decisions, see [Chapter I](../selection/feasibility.md) for overall selection, [Chapter II](../targets/estimand.md) for targets, [Chapter III](../inputs/availability.md) for input constraints, and [Chapter IV](../linear/fit.md) for linear estimation and numerical solvers. For a tree-based comparator, use [Chapter V](../boosting/updates.md) for boosting or [Chapter VI §7](../forests/stability.md#7-what-can-out-of-bag-predictions-evaluate) for the conditions on out-of-bag evidence in forests. [Chapter VIII](../specialized/selection.md) covers partial pooling and kernel methods. [Chapter IX](../ranking/objective.md) addresses candidate ranking and multi-output supervision. Consult [Chapter X](../fitting/selection.md) for refitting and state recovery, [Chapter XI](../predictions/recover.md) for final outputs and calibration, and [Chapter XII](../diagnosis/triage.md) for diagnosing failures with uncertain causes.
