# Choose a reference set and distance

Chapter VII · **§1–2** · [§3–4](estimate.md) · [§5–6](local.md) · [§7–8](search.md) · [§9–10](refresh.md)

Use §1.1 for a first predictor and comparator. Apply the known time and entity rules. Check §1.3 for delayed labels and §1.4 for exclusions. Choose the distance in §2 only after establishing which records may contribute.

[1. Establish which history is available before designing the neighborhood](#1-establish-which-history-is-available-before-designing-the-neighborhood) · [2. Make distance reflect similarity for the task](#2-make-distance-reflect-similarity-for-the-task)

Reported checks used scikit-learn 1.7.1. The search checks used Faiss 1.10.0 and hnswlib 0.8.0.

Principal component analysis (PCA).

**When can a new record change a prediction? Even after the index admits it and it ranks in the top five, the answer depends on which record it displaces, how much weight it receives, and whether the change triggers a fallback.**

Across the 450 handwritten-digit queries in §9, temporarily hiding some reference records gave a mean recall of 79.73% for the five nearest neighbors. The class selected from local probabilities changed twice. Restricting the search within the visible records gave 79.16% recall, yet the class changed 12 times. Both comparisons disabled fallback. The first used exact search over all eligible records as its baseline, the second exact search over visible eligible records. Recall alone gives little guidance on whether to speed up index updates or search more partitions.

Even an exact search algorithm can return the wrong neighbor. Take reference points $0,4,8,32$ and query 7. Replacing Euclidean distance with its square still selects 8 in an exhaustive search. The ball tree in §7.2 returned 4 with this custom function. Squaring preserved the ordering but violated a distance property that the pruning rule assumed.

Neighbor-based prediction raises three separate questions. **Which records are eligible? How should they estimate the target quantity? Can the online system reproduce the rule within budget?** If exact search already finds appropriate neighbors and predictions remain poor, there is little reason to search more extensively.

## 1. Establish which history is available before designing the neighborhood

### 1.1 What should the first comparison establish?

Let $x$ denote the query input and $Y$ the response to predict. Each reference record contains an input $x_i$ for comparison, an observed response $Y_i$, identifying information, and availability times. A neighbor method stores these records and chooses the contributors and their weights at query time. This chapter covers predictors that use neighbors directly to estimate means, probabilities, quantiles, or local corrections. If the required output is a list of candidates ordered by relevance, define candidate coverage and the ranking objective separately. If neighbor statistics feed another model, apply the timing and isolation checks here and validate the downstream fit independently.

Hold out queries that match deployment conditions and freeze a reproducible reference set. Let $k$ denote the requested number of neighbors and $n$ the number of records under consideration. With a limited budget, reduce the number of test queries and stratify by new and returning entities, time period, and important subgroups. Retain all eligible references for each test query whenever possible. Randomly thinning the reference set as well changes neighborhood radii and the probability of finding no neighbors. That comparison answers a different question.

| Known conditions | Practical starting point | What to vary next |
|---|---|---|
| Numerical coordinates have comparable units and the target is a mean or class probability | Search the eligible set exactly for the five nearest records by Euclidean distance. Give them equal weight. Fit a regularized linear or generalized linear model on the same information for comparison. | Test feasible values of $k=1,3,5,9,17,33$. Establish the effect of expanding the neighborhood before comparing weights. |
| Fixed sparse vectors or dense embeddings with a reason to ignore magnitude | Exclude vectors without a valid direction, normalize both sides to unit length, and select neighbors by inner product. Fit a linear predictor on the same representation. | Hold the neighbors fixed and compare uniform and temperature-based weights. Test separately whether magnitude still carries predictive information. |
| Domain rules impose a maximum difference, or the mechanism changes across a boundary | Enforce hard limits first. Take up to $k$ records within the permitted region or all records within a radius. Specify a fallback for insufficient support. | Change the count and minimum support within the permitted region. Keep exclusions in force even if the count falls short. |
| A high quantile, rare-event probability, or costly action is at stake | Establish tail support requirements and an error budget before choosing the neighborhood. Retain a global alternative that estimates the same quantity. | Examine results by number and weight of tail sources. Compare wider neighborhoods, partial shrinkage, and fallback. |
| A global model is already fit for use | Check whether nearby errors tend to have the same sign on independent historical predictions. Use the uncorrected model as the baseline. | Fix the base model and evaluation requests. Change one aspect of the residual source or local rule at a time. |

Five neighbors make a convenient first trial because each contribution is easy to inspect. Roughly doubling the count reveals the effect of changing the range. The sequence has no claim to optimality across sample sizes. At fixed $k$, start without complex thresholds and report requests with too few neighbors separately. Then apply the thresholds in §3 and compare complete procedures including fallback. Choose the distance, count, and thresholds on development data. Reserve independent data for final confirmation.

### 1.2 Keep separate records of four sets

Write a request as $q=(x,t)$, where $t$ is the input cutoff. Identify a reference by its stable record identifier and version number. Four different processes determine membership in the following sets.

| Set | Definition | Minimum information needed for reconstruction |
|---|---|---|
| $E_q$, eligible records | Versions permitted by the request time, entity, access rights, and target definition | Event time, when the label matured and became readable, corrections in force, and reasons for exclusion |
| $V_q$, visible records | Versions available from the indexes and incremental updates the request could actually access | Shards and replicas reached, progress of publication, vector and label versions, and deletion status |
| $C_q$, retrieved candidates | Records the search layer actually passed to the estimator under the search and filtering budget | Retrieval scores, units, ordering, filtering stage, and reasons for truncation |
| $U_q$, contributors | Records that entered the estimate after eligibility checks, deduplication, reranking, and weighting | Original distances, observation weights, final contributions, and reason for local fitting or fallback |

The index may lack newly eligible records and still retain expired versions. In general, neither $E_q\subseteq V_q$ nor $V_q\subseteq E_q$ is safe to assume. Include any separate real-time source of candidates in $V_q$. For a prediction based entirely on retrieval, verify $U_q\subseteq C_q\cap E_q\cap V_q$. Compare versions for the fields that enter the calculation. If vectors stay fixed and labels are read separately, the visible state pairs the vector version used with the label version read.

**Timing check.** A record meets label requirements at time 2 and enters the index at time 4. An offline exact search of all eligible records at time 3 should consider it. A replay of the online prediction at that time should establish that the record was still invisible. If eligibility ends at time 5 and physical deletion completes at time 7, the old entry must receive no weight at time 6 even if search finds it. Apply the same invalidation checks to cached aggregates. For simultaneous timestamps, use an agreed order, transaction sequence, or snapshot. Timestamps recorded to the same second cannot establish visibility on their own.

[Point-in-time joins in Feast 0.69.0](https://github.com/feast-dev/feast/blob/v0.69.0/docs/getting-started/concepts/point-in-time-joins.md#L56-L85) search backward from each request time and measure time to live relative to that time. By default, only feature event time constrains the join. If the offline store supports `filter_by_created_timestamp=True`, the join can also require a creation time no later than the request time and exclude rows with null creation times. This rules out later backfills only if the field actually records availability to the service. Check label maturity and index visibility separately.

### 1.3 Label availability can change the population being estimated

Let $M_i(t)$ indicate whether the label qualifies for use by $t$. Without further selection or reweighting, a local average over mature records targets $\mathbb E[Y\mid X=x,M(t)=1]$. If maturity still depends on the outcome conditional on $X$, this can differ from the required $\mathbb E[Y\mid X=x]$. Widening the neighborhood can reduce sampling variability and change local bias. It does not in itself correct selection bias due to maturity.

**Arithmetic check.** Suppose $Y$ takes values 1 and 9 with equal probability for identical inputs. By the cutoff, the store contains all short durations and only a quarter of long durations. Long durations account for $1/5$ of the mature sample. Its conditional mean is $13/5$, compared with a population mean of 5. All distances are zero. Changing the search algorithm cannot recover the missing outcomes.

For binary events in a fixed observation window, distinguish reported events, confirmed nonoccurrences after the window closes, and observations still pending. An unfinished duration is known only to exceed the elapsed wait. See [Chapelle (2014)](https://doi.org/10.1145/2623330.2623634) on the timing of delayed feedback. Compare label distributions across ingestion cohorts at equal follow-up times, then repeat the calculation for the same records after maturation. A common maturity window costs recent records. If predictions must cover a population with incomplete observations, justify assumptions about the observation process, whether the target is identifiable, and how to correct the estimates. Keep unknown labels distinct from zeros. The first outcomes to enter an index may be a highly selected sample.

### 1.4 Excluding the query, removing duplicates, and isolating entities solve different problems

For repeated transmissions of one event, keep the single version in force at query time. Distinct events with identical inputs may reflect real conditional variation. Preserve their contributions according to the sampling unit. If entities should receive equal weight, specify whether that means equal weight across all entities, equal weight across selected entities, or at most one record per entity. Duplicates can fill candidate slots before truncation. Dividing their weights by their multiplicity afterward cannot recover displaced entities.

When predicting the next outcome for a known entity, its earlier mature records may be eligible. To evaluate first appearances, exclude all records for that entity and check other entities’ history against deployment time. For records involving multiple parties, exclude related records along connections that can transmit label information. Within each development fold, refit scaling, imputation, supervised encoding, learned distances, and feature selection that uses labels. Removing only the row with the query’s identifier leaves these other paths open.

**Reported check with an explicit training matrix.** In scikit-learn 1.7.1, fitting `NearestNeighbors(n_neighbors=1, algorithm="brute")` to a single column $(0,2,5)$ and calling `kneighbors()` gave zero-based neighbor indices $(1,0,1)$ and distances $(2,2,3)$. Passing `kneighbors(X)` explicitly gave $(0,1,2)$ with all distances zero. When the query matrix is omitted, this version [requests one extra neighbor](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_base.py#L828-L858) and [excludes the query by training row index](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_base.py#L937-L963). With inputs $(0,0,1)$, the no-argument call still returned each of the first two rows as the other’s zero-distance neighbor. Apply event and entity exclusions separately. With $n$ training rows, the no-argument self-query allows at most $n-1$ neighbors and an external query at most $n$.

### 1.5 What does a single record after filtering tell us?

Sort all visible records by true distance and stable identifier. Suppose only the first of the top three is ineligible. For $k=2$, the eligible answer consists of the second and third records. Taking two first and filtering afterward leaves only one. If the algorithm can continue reading in **exact total order**, stop at the second eligible record. To include all ties at the boundary, read through the entire tied group. With approximate candidates, finding enough records establishes the count alone. Closer eligible records may still be missing.

Suppose eligibility is independent across ranks with common probability $s$. After reading only $L$ records, the probability of finding fewer than $k$ eligible records is

$$
\Pr(N_L<k)=\sum_{j=0}^{k-1}\binom Lj s^j(1-s)^{L-j},\qquad L\ge k.
$$

For $s=1/2,k=2,L=4$, the expected eligible count is exactly two, yet $5/16$ of requests fall short. Real filters often depend on distance, entity, and shard. Even a random permutation of a fixed collection samples without replacement and violates independence. Measure the depth needed to reach the $k$th eligible record for each query. Report requests that exhausted the budget before reaching it separately. Depth quantiles from successful requests alone are incomplete.

[Filtering and iterative scans in pgvector 0.8.0](https://github.com/pgvector/pgvector/blob/v0.8.0/README.md#iterative-index-scans) describe how filtering follows approximate index scans. Scanning can continue until enough results arrive or a scan limit intervenes. Compare three feasible paths first. Search the eligible subset exactly, restrict the search as it runs, or expand the candidate set before filtering. Isolate data before access if even candidate retrieval is prohibited. At the search limit, return verified usable results or fall back. Record separately whether the eligible set was too small, eligible versions were missing from the index, search missed records, or support fell short after weighting.

## 2. Make distance reflect similarity for the task

### 2.1 Which differences should push records apart?

Use permitted information to determine eligibility first. Filter out records that cross a forbidden boundary. A large finite distance penalty can still admit them when eligible records are scarce. For comparable records, decide how much differences matter and which can offset one another.

Let $x$ and $x_i$ be the query and reference inputs with $p$ coordinates, and let $d_i=d(x,x_i)$. For numerical columns, choose scales $s_j>0$ and write $\Delta_{ij}=(x_j-x_{ij})/s_j$. Start with the amount of variation the domain allows. In the absence of such guidance, try the standard deviation within each training fold and compare the interquartile range for columns sensitive to extremes. Investigate zero scales. A column may be constant, change very rarely, or have too short a reference window. Adding an arbitrary small constant to a zero denominator can let the next change outweigh all other coordinates.

| Intended meaning of similarity | Initial calculation | Evidence for a change |
|---|---|---|
| Continuous deviations accumulate, with extra emphasis on a large deviation along one axis | Euclidean distance $\sqrt{\sum_j\Delta_{ij}^2}$ | If occasional large measurement errors in one column determine the neighbors, check units first, then compare robust scaling or Manhattan distance. |
| Deviations add in absolute units | Manhattan distance $\sum_j\lvert\Delta_{ij}\rvert$ | If many small irrelevant differences outweigh important fields, inspect field groups and dimensionality reduction first. |
| Relative composition matters more than overall size | Rank nonzero vectors by decreasing cosine similarity | Stratify by vector norm. If differences in magnitude along the same direction still predict the response, retain the norm separately or use a distance that preserves magnitude. |
| Strongly correlated coordinates repeat the same change | Compare diagonal scaling with the regularized Mahalanobis distance in §2.4 | If low-variance noise directions determine the neighborhood, reduce whitening or return to scaling by block. |

Consider scaled deviation vectors $(3,0)$ and $(2,2)$. Manhattan distance favors the first and Euclidean distance the second. If a first-coordinate deviation of 3 rules out a reference, enforce the restriction separately from ranking. Rescaling just one column changes the distance between points that differ there. Halving its scale quadruples the weight on its squared difference in squared Euclidean distance.

**Account for contributions by original field.** For independent draws from the same population, each unit-variance coordinate has expected squared difference 2, since $\mathbb E[(X-X')^2]=2\operatorname{Var}(X)$. A block of $m$ such coordinates contributes $2m$ in expectation even with correlated columns. Dividing the block by $\sqrt m$ gives a starting point for equal expected contributions across blocks. This calculation concerns random pairs. Measure each block’s actual contribution among retrieved neighbors as well. Remove one block at a time, repeat retrieval, and examine loss and coverage on independent requests.

With full one-hot encoding, any two distinct known categories have squared Euclidean distance 2. Dropping a reference column reduces the squared distance from the reference category to any other to 1, leaving it at 2 between two other categories. Dividing each nonconstant indicator by its population standard deviation $\sqrt{p_j(1-p_j)}$ gives the following squared distance between categories with frequencies $p_a,p_b$.

$$
\frac{1}{p_a(1-p_a)}+\frac{1}{p_b(1-p_b)}.
$$

A rare value can then determine the neighborhood on its own. If the task distinguishes only matches from mismatches, charge a single mismatch cost on the original field. When unknown categories map to all zeros, check their distances to every known category and whether distinct unknown values collapse to one point.

### 2.2 Direction, magnitude, and distance units for fixed embeddings

For a frozen encoder, choose the distance and weights here. If relevant distinctions are missing from the vectors, first check the extraction settings in [Chapter III §5.4](../inputs/encoding.md#54-check-embeddings-of-equal-dimension-for-each-downstream-use) and compatibility in §10.3. Use `ml-design-approach` to decide whether to change the representation or training strategy. Once encoder adaptation or joint training is selected, use `ml-build-deep-learning` for that design.

For nonzero vectors, write $u=x/\lVert x\rVert_2$ and $v_i=x_i/\lVert x_i\rVert_2$. Let $c_i=u^\top v_i$ denote similarity and $d_{Ci}=1-c_i$ cosine distance. The Euclidean distance on the unit sphere is

$$
d_{Ei}=\sqrt{2d_{Ci}}.
$$

In exact arithmetic, decreasing $c_i$ gives the same order as increasing either distance. A cosine distance limit $r$ corresponds to a Euclidean limit $\sqrt{2r}$. Without reference normalization, maximum inner product also depends on reference norms. Multiplying only the query by a positive constant preserves inner product order but changes the effect of a fixed score threshold and relative contributions under exponential weighting.

**Reported check with two predictions from the same neighborhood.** For query $(1,0)$, references $(1/2,\sqrt{3}/2)$ and $(-1,0)$ have responses 0 and 1. In scikit-learn 1.7.1, `euclidean_distances` returned $(1,2)$ and `cosine_distances` returned $(1/2,2)$. Normalizing their reciprocals gave predictions of $1/3$ and $1/5$, respectively. To reproduce the first prediction from $1-c_i$, use the square-root conversion above. If a service returns squared Euclidean distance, specify where the square root enters the procedure.

For fixed embeddings, another option on the same candidate set is to weight by $\exp(c_i/T)$ with temperature $T>0$. For numerical stability, subtract the maximum similarity before dividing by $T$ and exponentiating, then normalize. The identity above makes this equivalent after normalization to weighting by $\exp[-d_{Ei}^2/(2T)]$. Switching the distance interface and using a negative exponential of unsquared Euclidean distance with the same temperature changes the relative contributions of near and far records.

**Set the first temperature from the observed similarities.** Within the fitting data, measure the gap from the highest to the median similarity among eligible neighbors for each query, excluding self-matches. For a typical positive gap $\Delta c$, $T=\Delta c/\log r$ gives a proximity weight ratio $r>1$ across that gap. Try a modest ratio such as 2 against equal proximity weights. Increase $T$ if a few sources dominate and predictions become unstable. Decrease it if distant matches add systematic error and the nearer matches have independent support. No temperature can separate equal similarities.

[Caron et al. (2021, Table 2)](https://openaccess.thecvf.com/content/ICCV2021/papers/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.pdf#page=5) reported 78.3% top-1 accuracy for neighbor classification and 79.7% for linear evaluation on the ImageNet validation set with fixed features from a small Vision Transformer (ViT-S/8) trained by self-distillation with no labels (DINO). Their [evaluation code](https://github.com/facebookresearch/dino/blob/7c446df5b9f45747937fb0d72314eb9f7b66930a/eval_knn.py#L158-L174) takes the top $k$ inner products and uses exponentially weighted votes. The feature extraction path [normalizes training and query vectors separately](https://github.com/facebookresearch/dino/blob/7c446df5b9f45747937fb0d72314eb9f7b66930a/eval_knn.py#L77-L83). For a new task, first compare linear and neighbor predictors with the same representation and data restrictions. Feature extraction differed in some details between the paper’s evaluations. The gap cannot be attributed solely to the classifier, nor does it determine the neighbor count, temperature, or probability calibration for another task.

**Handle zero vectors separately.** All terms may be out of vocabulary, all fields missing, or an upstream encoder may fail. Each can yield a zero vector, for which cosine similarity is undefined. In the reported check with `Q=np.zeros((1,2))`, `cosine_distances(Q)` returned 0 and `cosine_distances(Q,Q.copy())` returned 1. This version computes [inner products after normalization](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/metrics/pairwise.py#L1727-L1738) and [zeros the diagonal of the distance matrix](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/metrics/pairwise.py#L1163-L1175) when comparing an array with itself. Check both norms before normalization. Record the frequency and causes of zero vectors. Exclude invalid references or route queries without a valid direction to the agreed fallback. A finite library result alone establishes no basis for comparison.

### 2.3 The denominator for mixed fields and missing values

For a mix of numerical, nominal, and binary fields, start from the similarity coefficient of [Gower (1971, §2.2)](https://doi.org/10.2307/2528823). Let $a_j\ge 0$ denote field weights, $m_{ij}$ indicate whether query and reference are comparable on the field, and $\delta_{ij}\in[0,1]$ measure the field difference. Weighted dissimilarity can take the form

$$
d_i=\frac{\sum_j a_jm_{ij}\delta_{ij}}{\sum_j a_jm_{ij}}.
$$

Use absolute differences divided by the training range for continuous fields and mismatch indicators for categorical fields. For zero training ranges or new values outside the range, specify in advance when to disable the field, use a fixed range, clip, or reject extrapolation. For a binary field where only joint presence supports agreement, set $m_{ij}=0$ for joint absence. Retain the comparison if confirmed joint negatives matter. Encode unmeasured states separately from confirmed negatives.

A zero denominator leaves no basis for comparison. Even a nonzero denominator can let a record that matches on its only comparable field outrank a complete record that matches almost everywhere. Check both the comparable fraction of weight $\sum_j a_jm_{ij}/\sum_j a_j$ and the availability of required fields. Stratify errors by comparability and compare a representation with fixed imputation and missingness indicators. When the operating process determines missingness, rescaling differences on shared dimensions cannot recover information from unobserved ones.

**Reported violation of the triangle inequality.** In scikit-learn 1.7.1, [`nan_euclidean_distances`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/metrics/pairwise.py#L549-L579) sums squared differences on jointly observed coordinates, multiplies by the ratio of total to shared dimensions, and takes the square root. For $A=(0,0)$, $B=(0,\mathrm{NaN})$, and $C=(0,1)$, the check gave $d(A,B)=d(B,C)=0$ and $d(A,C)=1$. Merging records at zero distance loses valid distinctions. Pruning based on the triangle inequality also loses its justification. Start by computing the required dissimilarity for every record. If complete vectors must generate candidates before reranking by the original dissimilarity, compare with exhaustive calculations to detect true neighbors lost at that stage.

### 2.4 Covariance estimation and dimensionality reduction before indexing

Let $S$ be the covariance matrix estimated from reference inputs permitted for fitting. Mahalanobis distance magnifies low-variance directions. If two columns are nearly duplicates, small measurement errors along their low-variance contrast may dominate retrieval. For $n$ centered observations, the rank is at most $\min(p,n-1)$. Linear dependence can cause singularity even when $n>p$. Inspect eigenvalues, effective rank, and condition number before choosing which directions to retain.

One starting point is to harmonize units and then use shrinkage.

$$
S_\alpha=(1-\alpha)S+\alpha\frac{\operatorname{tr}(S)}{p}I,\qquad
d_i^2=(x-x_i)^\top S_\alpha^{-1}(x-x_i).
$$

For positive semidefinite $S$ with positive trace and $0<\alpha\le1$, the smallest eigenvalue of $S_\alpha$ is at least $\alpha\operatorname{tr}(S)/p$. At $\alpha=1$, the distance is proportional to Euclidean distance in the current coordinates, so convert radii accordingly. [Ledoit and Wolf (2004)](https://doi.org/10.1016/S0047-259X(03)00096-4) studied shrinkage intensity under covariance estimation loss. Use their estimate as an initial setting and compare with diagonal scaling on prediction loss and neighborhood stability. If all directions have zero variance, this shrinkage target offers no remedy.

With a Cholesky factorization $S_\alpha=LL^\top$, apply the same triangular solve $L^{-1}x$ on both sides and search by Euclidean distance. This avoids explicit inversion for each pair. A truncated eigendecomposition whitens only retained directions. Differences along discarded directions cease to affect distance. A pseudoinverse likewise ignores the null space and can assign zero distance to distinct inputs. On held-out data, check whether discarded directions explain remaining errors. Version the projection and scales with the index.

**Which neighbors change after dimensionality reduction?** For dense vectors, compare [principal component analysis](https://scikit-learn.org/1.7/modules/generated/sklearn.decomposition.PCA.html) (PCA) with the original representation. For sparse term matrices, [truncated singular value decomposition](https://scikit-learn.org/1.7/modules/generated/sklearn.decomposition.TruncatedSVD.html) (`TruncatedSVD`) avoids explicit centering. The projected output is usually dense, so compare actual storage in bytes. Let $P$ denote orthogonal projection onto the retained subspace and $\Delta_i=x-x_i$. Without whitening or renormalization,

$$
\|P\Delta_i\|^2=\|\Delta_i\|^2-\|(I-P)\Delta_i\|^2 .
$$

The reduction in squared distance can vary by record. **Reported check.** Fitting `PCA(n_components=1, svd_solver="full")` to $(-10,0),(10,0),(-9,1),(9,1)$ gave a first principal component along the first coordinate explaining 99.7245% of the variance. Distances from $(9.9,1)$ to rows four and two were $0.9$ and $\sqrt{1.01}$ before projection and $0.9$ and $0.1$ afterward. With the second coordinate as the response, the one-neighbor prediction changes from 1 to 0. Choosing dimensionality by variance explained alone cannot control local prediction error.

Fit projections within each training fold. If the reduced representation defines prediction distance, reselect $k$, radius, and bandwidth there. If it only generates candidates, measure how many of the original top $k$ appear in the projected top $L$. Fetch the original vectors to rerank and account separately for keeping them in memory or reading them. For cosine search, renormalize after projection and handle zero vectors. Apply the same checks to simply retaining the first few embedding coordinates. [Kusupati et al. (2022)](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c32319f4868da7613d78af9993100e42-Abstract-Conference.html) explicitly trained nested representations of different lengths. Ordinary embeddings provide no such guarantee about coordinate order.

For classification with high within-class dispersion and locally intermingled classes, consider supervised metric learning. [Weinberger and Saul (2009)](https://www.jmlr.org/papers/v10/weinberger09a.html) learn a linear transformation by pulling designated same-class neighbors closer and penalizing other-class points that intrude into the margin. Both target neighbor selection and transformation fitting use labels and must stay within training folds. Adopt the method only with independent evidence of gains over unsupervised scaling and a direct classifier on the same inputs, and only if rebuilding after transformation updates is affordable.

**Reported change of nearest neighbor with the query batch.** In SciPy 1.15.2, the [Mahalanobis parameter check in `cdist`](https://github.com/scipy/scipy/blob/v1.15.2/scipy/spatial/distance.py#L233-L249) combines both input matrices to estimate covariance when the inverse covariance `VI` is omitted. Let `R` contain $(1,0),(0,2),(-2,0),(0,-3)$ and let the first row of query matrix `Q` be $(0,0)$. The following results are for `cdist(Q,R,metric="mahalanobis")[0]` with double-precision inputs.

| Query batch and covariance source | Distances to the four references | Nearest |
|---|---|---|
| First row alone, automatic estimate | 0.91317, 1.11840, 1.82634, 1.67760 | First |
| Added query $(0,12)$, automatic estimate | 1.01969, 0.38329, 2.03938, 0.57493 | Second |
| Both batches with explicit `VI=np.linalg.inv(np.cov(R.T))` | 0.79513, 0.97064, 1.59026, 1.45597 | First in both |

Explicit inversion here serves only to check interface behavior on a small matrix. If predictions must be independent of other requests in a batch, replay the same request alone, in mixed batches, and across shards during acceptance testing. Fit and freeze distance statistics separately in each training fold so that validation inputs cannot change the metric.

### 2.5 Is local information worth retaining?

**Check how well distance separates records.** Fix the reference count. Normalize a positive power of distance by its expectation. Suppose the variance of this ratio tends to zero as dimensionality increases. Under the distributional conditions in [Beyer et al. (1999, Theorem 1)](https://doi.org/10.1007/3-540-49257-7_15), the probability that the farthest distance exceeds the nearest by any fixed relative margin approaches zero. This limit gives no universal dimension at which to stop. For each actual query, use the same eligible references to record the nearest distance, the $k$th distance $r_k$, the median distance, and the gap between ranks $k+1$ and $k$. For a positive median, compute $1-r_k/\operatorname{median}_i d_i$. Values near zero mean the $k$th record is about as far away as a typical record. When adjacent ranks differ little, test how rounding, compression, and measurement error affect membership. Investigate duplicates and collapsed representations separately when zero distances are common.

**Examine how local mass grows with radius.** Write $F_x(r)=\Pr\{d(x,X)\le r\}$ for $X$ drawn from the query’s reference population. If $F_x(r)\approx C_xr^q$ over the range of interest, then $nF_x(r_k)\approx k$ gives

$$
r_k\approx\left(\frac{k}{nC_x}\right)^{1/q}.
$$

At fixed $k$, halving the radius requires roughly $2^q$ times as many references. Here $q$ describes local mass growth and need not equal the input column count. Compare observed counts at several radii. Stop extrapolating at point masses at zero, extensive ties, or unstable growth. [Kpotufe (2011, Theorems 1 and 3)](https://proceedings.neurips.cc/paper/2011/file/05f971b5ec196b8c65b75d2ef8267331-Paper.pdf#page=4) gives local error bounds for neighbor regression under conditions on local probability mass, regression smoothness, noise, and other factors. The order-of-magnitude calculation above offers no direct finite-sample performance guarantee.

Record each reference’s selection count across requests and cumulative prediction weight. [Radovanović et al. (2010)](https://jmlr.org/papers/v11/radovanovic10a.html) studied how a few points can recur in many neighborhoods. Older records often have more opportunities to enter, so also count the requests for which each record was eligible. For influential records, inspect provenance, label quality, and the predictions affected by removing each one.

**Check how distance relates to the target.** Within each held-out query’s eligible pool, compare near, more distant, and randomly chosen references. For regression, summarize squared response differences by distance band. Suppose two independent records come from the same population with conditional mean $m$ and conditional variance $v$, and pairing depends only on inputs. Then

$$
\mathbb E[(Y-Y_i)^2\mid x,x_i]
=[m(x)-m(x_i)]^2+v(x)+v(x_i).
$$

Differences can grow with distance simply because more distant records are noisier. In classification, class prevalence affects the fraction of neighbors matching the query class. Summarize within each query before aggregating by evaluation unit to prevent queries with many candidates from dominating. For local corrections, use base-model residuals that meet timing and isolation rules. Similar raw responses may merely share similar global predictions.

Before retaining neighbors, compare direct local prediction with a feasible global model on the same held-out requests, or compare the same base model with and without correction. Examine loss differences and coverage by radius, comparable field fraction, new versus returning entity, and period. If benefits concentrate at small radii, evaluate a complete procedure with a radius limit and fallback. If even exact search yields no stable gains in well-supported regions, revisit the representation and prediction target before spending any more on retrieval.
