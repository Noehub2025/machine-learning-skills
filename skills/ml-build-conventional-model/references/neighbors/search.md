# Choose and audit a search method

Chapter VII · [§1–2](reference.md) · [§3–4](estimate.md) · [§5–6](local.md) · **§7–8** · [§9–10](refresh.md)

Establish the exact eligible neighbors first. Separate candidate omissions from distance error. Trace transferred weight to changes in predictions and actions.

[7. Choose the retrieval method and search budget](#7-choose-the-retrieval-method-and-search-budget) · [8. Translate retrieval error into prediction and decision error](#8-translate-retrieval-error-into-prediction-and-decision-error)

Reported checks used scikit-learn 1.7.1. The search checks used Faiss 1.10.0 and hnswlib 0.8.0.

Central processing unit (CPU).

## 7. Choose the retrieval method and search budget

**Fix the statistical rule before allocating the search budget.** The predictor needs $k$ eligible neighbors. Retrieval can return $L\ge k$ candidates and visit many more records internally. Increasing $k$ changes the local estimator. Increasing $L$ while retaining the first $k$ eligible neighbors aims to reduce losses from candidate truncation. A longer result list alone may do nothing if search never visits the target record.

| Main conditions | Starting implementation | Deciding check |
|---|---|---|
| Small filtered set, few queries, unusual distance, or record-level audit | Exhaustive search in blocks, ranking eligible records | Can the slowest query group meet budget? Will temporary matrices fit? |
| Dense inputs and valid lower bounds on node distances | Compare a $k$-dimensional tree (KD tree) and a ball tree with exhaustive search on the same queries. | Does pruning save enough computation to offset construction, traversal, and storage? |
| Many dense vectors suited to batch distance calculations | Try a flat scan first, then reduce the scan with an inverted file. | Do misses come from unprobed partitions or compression and truncation within partitions? |
| Frequent individual queries and enough memory for original vectors and a graph | Hierarchical navigable small world (HNSW) graph | Do tail latency and prediction loss remain acceptable after accounting for filtering, updates, and index reloads? |

### 7.1 Establish a reproducible exhaustive baseline

For $n$ dense vectors of dimension $p$, a full Euclidean scan takes $O(np)$ arithmetic operations per query. Keeping the top $k$ in a max-heap adds at most $O(n\log(k+1))$ work. For the distance matrix and selected results, a batch of $B$ queries against a block of $m$ records needs space for $Bm$ distances and the candidates retained per query. Resolve unique records and their valid versions first. Apply the same total order, such as distance followed by stable record identifier, to take the first $k$ eligible rows in each block. Merge and take the first $k$ again. Every discarded row already has at least $k$ globally eligible predecessors within its block. Deduplicating, enforcing entity quotas, or discarding expired entries only after merging invalidates this argument. To retain every boundary tie, first find the $k$th distance and rescan at that limit. Estimate hit counts before radius searches. Capping returns changes the neighborhood.

**Shards and multiple retrieval paths.** The block argument applies to shards that score each record under the same total order. When paths score differently, define the merge, duplicate identifiers, and final ranking function first. [Sarkar et al. (Meta, 2026, “Parallel Retrieval Strategy”)](https://engineering.fb.com/2026/04/21/ml-applications/modernizing-the-facebook-groups-search-to-unlock-the-power-of-community-knowledge/) describe Facebook Groups search running lexical inverted-index retrieval and Faiss semantic retrieval in parallel, merging candidates, and scoring them with a ranking model. Local estimation can reuse the separate retrieval paths, merge, and reranking strategy. Recompute weights on the joint candidate set using the intended distance. Both top-$k$ lists can miss the nearest point under a combined distance. For three records with distance pairs $(0,5)$, $(5,0)$, and $(2,2)$, the third has the smallest sum but ranks first in neither path.

**Working memory.** With $B=256$ and $m=65\,536$, a single-precision distance block takes 64 mebibytes (MiB). A broadcast array of coordinate differences of shape $B\times m\times128$ alone takes 8 gibibytes (GiB). Row-wise accumulation, blocked distance routines, or matrix multiplication can avoid it. Keep sparse vectors sparse, bearing in mind that a frequently active column can make sparse dot products nearly dense. For normalized nonnegative sparse vectors, accumulate dot products from inverted lists for nonzero coordinates. If fewer than $k$ eligible records have positive inner products, handle zero-score ties too. With negative components, records sharing no coordinates score zero and may outrank some overlapping records.

**Check floating-point execution even for exact search.** Faiss 1.10.0 CPU [`IndexFlatL2`](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/IndexFlat.cpp#L23-L44) returns squared Euclidean distances. For $k>1$ without a selector, [default dispatch](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/utils/distances.cpp#L807-L833) uses per-vector calculations below 20 queries and Basic Linear Algebra Subprograms (BLAS) from 20 onward. The [latter path](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/utils/distances.cpp#L318-L337) can evaluate $\|x\|^2+\|x_i\|^2-2x^\top x_i$ and clamp negative rounding artifacts to zero. Cancellation between large, nearly equal vectors can trigger a zero-distance rule. Submit the same query alone and in batches of different sizes. Check borderline cases by subtracting coordinates at original precision. Higher precision during distance calculation cannot undo distinctions already lost in conversion to single precision.

**Reported batch-size check.** A one-dimensional `IndexFlatL2` received 10,000 and 10,016 in order. Each query row was 10,001 and `search` requested both records. Direct coordinate differences gave squared distances $(1,225)$. For comparison, the check varied `faiss::distance_compute_blas_threshold` in the same process and restored its default afterward. All rows within a batch agreed.

| Dispatch threshold | Squared distances for 19 queries | Squared distances for 20 queries |
|---:|---:|---:|
| 20 (default) | $(1,225)$ | $(0,224)$ |
| 21 | $(1,225)$ | $(1,225)$ |
| 19 | $(0,224)$ | $(0,224)$ |

Neighbor order never changed. For responses 0 and 1, equal observation weights, and the exclusive zero-distance rule in §4.1, the inverse-distance mean changes from $1/16$ to 0. The threshold selects the calculation path. Exact cancellation to zero also depends on the inputs and floating-point implementation. Services that switch rules at zero should retain original vectors and recompute coordinate differences for suspicious near-zero cases.

### 7.2 Why tree search can be fast and when pruning can fail

Let $D$ be the distance to the $k$th eligible neighbor found so far, or $+\infty$ until enough qualify. Skip an entire subtree if a lower bound on the distance to every point in the node exceeds $D$. At equality, consider the tie rule. For Euclidean distance, a [KD tree](https://doi.org/10.1145/355744.355745) uses coordinate ranges to form a bounding box. A ball tree uses a center $c$ and covering radius $R$. Write $x^{(j)}$ for query coordinate $j$ and $\prod_j [l_j,u_j]$ for the box. The respective bounds are

$$
D_{\mathrm{box}}=\sqrt{\sum_j\max(l_j-x^{(j)},0,x^{(j)}-u_j)^2},
\qquad
D_{\mathrm{ball}}=\max\{0,d(x,c)-R\}.
$$

The first uses the minimum distance to each coordinate interval. The second relies on the triangle inequality and requires the distance to be defined at the center too. In scikit-learn 1.7.1, a [KD tree](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_kd_tree.pyx.tp#L123-L147) can compare bounds on an equivalent power scale. A [ball tree](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_ball_tree.pyx.tp#L134-L156) first computes distance to the center and subtracts the radius. Squaring a proven nonnegative bound can give a very different result from inserting squared distances directly into the ball-tree formula.

**Why the order alone does not suffice.** For reference points 0, 4, 8 and 32, consider a query at 7. A scikit-learn 1.7.1 check compared automatic and explicit ball-tree search using a custom squared distance with exhaustive search using that distance and ball-tree search using Euclidean distance. Set `n_neighbors=1` and `leaf_size=1` so the tree splits. The returned indices start at zero.

The two custom tree searches used a ball tree and returned coordinate 4 at squared distance 9. The last two returned coordinate 8 with squared distance 1 and Euclidean distance 1, respectively. Under the custom function, the left leaf $\{0,4\}$ has center 2, radius 4, and computed bound $25-4=21$. The right leaf $\{8,32\}$ has center 20, radius 144, and bound $169-144=25$. The implementation [searches the left leaf first and then prunes using the bound](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_binary_tree.pxi.tp#L1621-L1656), skipping the right leaf containing the true nearest neighbor. Squared Euclidean distance violates the triangle inequality. The pruning value 25 exceeds the true minimum 1. If only the output needs squared distances, search by Euclidean distance first and then square, checking rounding boundaries as in §9.4. Use exhaustive checks for other custom dissimilarities until a valid bound is established. The diagnostic attribute `_fit_method` is private to the implementation.

**Reported savings from pruning.** For each $p=2,16,64$, the check regenerated `np.random.default_rng(0).standard_normal((4160,p))`, built `KDTree(leaf_size=32, metric="euclidean")` on the first 4,096 rows, called `reset_n_calls()`, and issued one `query(k=10)` on the last 64 rows. Counts from `get_n_calls()` were 8,256, 260,672, and 262,144, respectively, or 3.15%, 99.44%, and 100% of exhaustive pairs. All neighbor indices matched explicitly computed and sorted pairwise Euclidean distances. Counts omit bounding-box checks and do not measure relative runtime. The example shows pruning degradation only for isotropic standard normal inputs.

In this version, [`algorithm="auto"` dispatch](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_base.py#L596-L655) uses brute force for supported sparse inputs. For ordinary dense inputs, it also uses brute force above 15 columns or when the requested count is at least $\lfloor n/2\rfloor$. These are implementation choices. A balanced binary tree with roughly $h$ records per leaf has $O(n/h)$ nodes. Each box or center needs $O(p)$ coordinates in addition to the original matrix and row indices. If construction scans each node’s data linearly at each level to compute bounds and split, the work is about $O(np\log(n/h))$ for $n\gg h$. With clear low-dimensional structure, fix $k$, start at `leaf_size=32`, and compare 16 and 64 on build time, leaves visited, and query latency. Small leaves increase node checks. Large leaves approach block scans. If search still visits most records, compare optimized exhaustive search first.

### 7.3 Separate two sources of misses in inverted files

An inverted file (IVF) assigns vectors to coarse centroids, each with its own list of records. For Faiss 1.10.0 CPU `IndexIVFFlat`, denote the centroid count `nlist` by $C$ and the number probed per query `nprobe` by $P$. With exhaustive centroid selection, one list per vector, equal list lengths, and complete scans of selected lists, the approximate comparison count is

$$
N_{\mathrm{dist}}=C+Pn/C .
$$

For fixed $P$ this is minimized near $C=\sqrt{Pn}$. [Douze et al. (2025, preprint version 4, §5.1, equation 18)](https://arxiv.org/html/2401.08281v4#S5.SS1) note that maintaining recall often requires changing $P$ with $C$ and that lists vary in length. Fit centroids on permitted training-period records. Use the formula to choose two or three nearby sizes. For each, double $P$ from 1 up to `nlist`, stopping when quality meets requirements or time exceeds budget. Record the actual sum of list lengths per query. Check whether frequent queries consistently reach long lists. In a balanced example with $n=2^{20}$, $P=16$, and $C=4096$, search examines 4,096 centroids and 4,096 records. If each of the 16 selected lists has 2,048 rows, the latter count rises to 32,768.

**Check unvisited partitions first.** Freeze centroids and lists and verify the [probe count and scan limit](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/IndexIVF.cpp#L402-L444). Ensure coarse retrieval actually returns all distinct lists, set `max_codes=0`, disable other early exits, and match eligibility and distance. [`IndexIVFFlat` compares vectors directly within lists](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/IndexIVFFlat.cpp#L155-L178). It should then reproduce an exhaustive search at matching precision, subject to separate checks for boundary ties and floating-point differences. If quality requires a nearly full scan, include a flat scan in the comparison again.

For example, suppose centroids are 0 and 10, with $-1,1$ in the left list and $5.5,14.5$ in the right. Query 4 lies closer to centroid 0. Searching only the left list gives a nearest distance of 3, yet the right list has a point at distance 1.5. Returning more candidates from the left cannot recover it. Expand probing before deciding how many candidates to rerank.

**Then check approximation within lists.** Under memory pressure, fix the scanned records first and vary only vector storage precision. In Faiss 1.10.0 [`IndexScalarQuantizer`](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/IndexScalarQuantizer.cpp#L28-L46), 16-bit floating point (FP16, `QT_fp16`) permits direct conversion. Eight-bit scalar quantization (SQ8, specifically `QT_8bit` here) [defaults](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/impl/ScalarQuantizer.h#L42-L55) to [estimating the minimum and range per dimension](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/impl/ScalarQuantizer.cpp#L1094-L1115) on training data. It fits quantization ranges even though it learns no blockwise vector codebooks. [`IndexIVFScalarQuantizer`](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/IndexScalarQuantizer.h#L60-L75) also requires coarse centroids and by default quantizes residuals relative to assigned centroids.

**Reported collision of out-of-range values.** Immediately after constructing one-dimensional flat indexes, `is_trained` was true for FP16 and false for SQ8. After SQ8 training on 0 and 255, `sa_encode` and `sa_decode` on $(-10,0,2,255,300)$ gave codes $(0,0,2,255,255)$ and reconstructions $(0.5,0.5,2.5,255.5,255.5)$. This version [clips normalized coordinates to the unit interval](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/impl/ScalarQuantizer.cpp#L484-L504) and [adds half a bin to each code](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/impl/ScalarQuantizer.cpp#L79-L91) during reconstruction. Code 255 therefore cannot distinguish the training maximum from an input beyond it. Count out-of-range inputs before encoding. FP16 recovered all five integers exactly here. Other inputs still require checks for rounding, overflow, and neighbor ties.

**Further compression.** Product quantization (PQ), introduced by [Jégou, Douze, and Schmid (2011)](https://doi.org/10.1109/TPAMI.2010.57), divides a vector into blocks and stores a codebook index per block. Faiss [`IndexIVFPQ` encodes residuals by default](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/IndexIVFPQ.cpp#L43-L56). Here a residual is the vector minus its assigned centroid $c$. Let the stored index for block $j$ select vector $v_j$ from that block’s codebook. With the query retained at original precision, asymmetric distance computation estimates squared distance as $\sum_j\|(x-c)_j-v_j\|^2$. All records in the same partition can reuse a query’s table of distances to block codewords. Each record needs only lookups and addition, yet ranks can be wrong even after probing every partition. Fix the visited lists and compare rankings by compressed and original-vector distances. If errors arise here, increase $L$ and fetch original vectors for rescoring or increase the code length. Reranking can recover only candidates already present. Reranking vectors reconstructed from codebooks retains quantization error.

**Production evidence.** [Huang et al. (2020, §4.1)](https://arxiv.org/pdf/2006.11632v2#page=5) found in Facebook search that imbalanced partitions caused different coarse quantizers to scan different document counts even with identical centroid and probe counts. They compared recall at matched scan volume instead. They also observed a model change that improved recall before quantization yet trailed the original after quantization. Remeasure search budgets after replacing embeddings. These results concern document retrieval. Changes in document recall cannot be read directly as changes in response prediction loss.

**Reported range boundary check.** In this version, `IndexIVFFlat` [L2 range search](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/IndexIVFFlat.cpp#L181-L217) uses a [strict comparison](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/utils/ordered_key_value.h#L65-L71) requiring squared distance below the supplied threshold. A one-dimensional `IndexFlatL2` held the sole coarse centroid 0. The `IndexIVFFlat` index used that quantizer with `nlist=nprobe=1` and received $(0,1,2)$ in order. Calling `range_search` at 0 with threshold `1.0f` returned only identifier 0. Using `std::nextafter(1.0f, INFINITY)` (about 1.0000001192) returned 0 and 1. For $d_i\le r$, passing $r^2$ directly loses equality. For a boundary exactly representable on the same floating-point scale, widen retrieval to the next representable value toward positive infinity and recheck closed-interval membership. Different precisions or distance formulas require a separate error margin and recall check. One floating-point step offers no general completeness guarantee.

### 7.4 Control graph construction and query search separately

In the HNSW algorithm of [Malkov and Yashunin (2020, Algorithms 1, 2, and 5)](https://doi.org/10.1109/TPAMI.2018.2889473), search moves greedily through sparse upper layers and broadens the candidate search at the bottom. Stopping depends on discovered nodes and cannot rule out closer neighbors in unvisited parts of the graph. In hnswlib 0.8.0, insertion searches each layer for nodes to connect to the new vector. `M` controls connectivity per layer and `ef_construction` controls candidate search width during insertion. At query time, `ef` controls the size of the neighbor set retained at the bottom layer. Tune query width on the same graph first. Compare rebuilt graphs only when greater width cannot meet quality and latency requirements together.

| Parameter | Starting point and adjustment | Measurement after a change |
|---|---|---|
| `M` | Start from the [Python default](https://github.com/nmslib/hnswlib/blob/v0.8.0/python_bindings/bindings.cpp#L918-L925) of 16. Try 8 under memory pressure or 32 for difficult searches with room to spare. | After rebuilding, compare resident memory, construction cost, and query latency at matched quality. |
| `ef_construction` | Start at 200 and halve or double it at fixed `M`. The implementation [uses at least `M`](https://github.com/nmslib/hnswlib/blob/v0.8.0/hnswlib/hnswalg.h#L106-L126). | Does more search during construction reduce the width required in production? Fix insertion order, threads, and seed first, then retest with a different order. |
| `ef` | To return $L$ candidates, try $L,2L,4L$ and keep doubling within budget. The bottom layer [uses the larger of `ef` and $L$](https://github.com/nmslib/hnswlib/blob/v0.8.0/hnswlib/hnswalg.h#L1306-L1314). | Fix the graph and $L$. Check recall, weights, delivered loss, and tail latency. `ef` does not cap distance computations. |

To separate search width from return count, fix `ef` above the largest $L$ when varying $L$. For each construction setting, replay the same arrival order and concurrent load before changing the query distribution. If one search computes distances to $V$ dense vectors of dimension $p$ and scans $E$ edges, basic work includes $O(Vp)$ vector operations and $O(E)$ adjacency accesses, plus candidate queue operations. Tail requests may incur far more random memory accesses than average. Mean visits cannot predict maximum latency, and the hierarchy alone cannot guarantee logarithmic time.

**Scores and reloads.** Under hnswlib’s [space definitions](https://github.com/nmslib/hnswlib/blob/v0.8.0/README.md#L38-L46), `l2` also returns squared Euclidean distance, while `ip` returns $1-x^\top x_i$ with smaller values closer. Faiss [`IndexFlatIP`](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/IndexFlat.cpp#L26-L44) returns the inner product directly, with larger values closer. Using the hnswlib `ip` score as an inverse-distance denominator can even yield negative weights for unnormalized vectors.

**Reported recall after reloading the same graph.** The check generated `np.random.default_rng(0).standard_normal((1152,32)).astype("float32")` and inserted the first 1,024 rows in order into an `l2` index using row numbers as identifiers and `max_elements=1024, M=16, ef_construction=200, random_seed=0`. Each of the last 128 rows requested 20 neighbors. Insertion and queries used one thread. The baseline fully sorted double-precision squared Euclidean distances from SciPy `cdist`. The check summed intersection sizes between the two top-20 sets for each row.

| Operation | `ef` read back | Effective search width | Hits out of 2,560 |
|---|---:|---:|---:|
| Call `set_ef(100)` after construction | 100 | 100 | 2,558 |
| After `save_index`, set 100 on a new object before `load_index` | 10 | 20 | 2,346 |
| Call `set_ef(100)` after loading | 100 | 100 | 2,558 |

After the [load path reset `ef`](https://github.com/nmslib/hnswlib/blob/v0.8.0/hnswlib/hnswalg.h#L789-L797), neighbor sets changed for 108 queries. Resetting it to 100 restored every identifier and squared distance. The [Python pickle restoration path](https://github.com/nmslib/hnswlib/blob/v0.8.0/python_bindings/bindings.cpp#L539-L549) retained 100 after a protocol 5 round trip. For release, reload using the actual persistence method, explicitly set and read back parameters, and replay fixed queries. The test checks state restoration. Its recall drop cannot predict the impact in other vector collections.

**Capacity estimates.** Take $n=2^{20}$, $p=128$, four bytes per original vector component, and eight bytes per record identifier. The table counts only the structures shown. It excludes responses, eligibility tables, concurrent workspaces, and peaks during construction and switchover.

| Implementation and settings | Bytes per record or slot | Total and additional costs |
|---|---:|---|
| Faiss Flat with implicit sequential identifiers | $4p=512$ | 512 MiB. Add 8 MiB for a separate array of 64-bit external identifiers. |
| Faiss flat FP16 with implicit sequential identifiers | $2p=256$ | 256 MiB |
| Faiss flat SQ8 with implicit sequential identifiers | $p=128$ | 128 MiB plus 1 kibibyte (KiB) for per-dimension minima and ranges |
| Faiss IVFFlat | $4p+8=520$ | 520 MiB plus coarse centroids, list structures, and reserved space |
| Faiss inverted file with product quantization (IVFPQ) with 16 blocks and 8 bits per block | $16+8=24$ | 24 MiB plus centroids, codebooks, and precomputed tables. Add 512 MiB if original vectors remain in memory. |
| hnswlib with `M=16` and capacity $n$ | $4p+4(2M+1)+8=652$ | 652 MiB preallocated at the bottom layer, plus upper-layer edges, pointers, locks, identifier mappings, and visit markers |

The [code length](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/impl/ScalarQuantizer.cpp#L1980-L2000) for flat scalar quantization counts only the vector itself. In an inverted file, identifiers add 8 MiB in this example, plus partition structures. Compression schemes have no fixed ordering by distance accuracy. Use the same snapshot and visited records to compare reconstruction error, top-$k$ changes, and prediction loss. Then compare total memory and latency at matched delivered quality.

[Standard Faiss PQ](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/impl/ProductQuantizer.cpp#L56-L68) requires the dimension to be divisible by the number of blocks $m_{\rm PQ}$. At $b$ bits per block, each code takes $\lceil bm_{\rm PQ}/8\rceil$ bytes. With $C=4096$ in the example, single-precision coarse centroids occupy 2 MiB. A [type 1 precomputed table](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/IndexIVFPQ.cpp#L393-L422) requires another $4Cm_{\rm PQ}2^b$ bytes, or 64 MiB, more than all codes and identifiers combined. hnswlib allocates [bottom-layer slots](https://github.com/nmslib/hnswlib/blob/v0.8.0/hnswlib/hnswalg.h#L112-L141) by `max_elements`. The table assumes four-byte node identifiers and count fields. Doubling reserved capacity doubles this allocation.

### 7.5 Set budgets under filtering and updates

**Verify access permissions first.** The [bottom-layer traversal in hnswlib 0.8.0](https://github.com/nmslib/hnswlib/blob/v0.8.0/hnswlib/hnswalg.h#L387-L414) can queue ineligible nodes for further exploration while excluding them from results. When access to a class of vectors is prohibited, filtering returned identifiers alone is insufficient. Build separate indexes or scan within the authorized set. When traversal is permitted, stricter filtering can require exploring farther to find enough eligible records. [Trent (Elastic, 2025)](https://www.elastic.co/search-labs/blog/filtered-hnsw-knn-search) explains this effect. Switch dynamically based on eligible counts and actual visits. For example, [filtered queries in Lucene 9.12.1](https://github.com/apache/lucene/blob/releases/lucene/9.12.1/lucene/core/src/java/org/apache/lucene/search/AbstractKnnVectorQuery.java#L127-L156) decide per segment. If the number passing the filter is at most the segment’s requested neighbor count, search is exact immediately. Otherwise, a limited search runs first and switches to exact search if it fails to complete because of the visit limit without timing out. Identify partial results due to timeouts separately.

**Bound missed scores when recency affects selection.** If §4.1 selects the top $k$ by $v_i$, score all visible eligible records exhaustively first as a coverage baseline. Suppose the first $L\ge k$ records have been searched in exact distance order. Let $d_*$ bound remaining distances from below, $a_{\max}$ bound observation weights from above, and $K_d$ be nonnegative and nonincreasing. Since decay is at most 1, unvisited scores are at most $a_{\max}K_d(d_*)$. If $K_d$ is unbounded at zero and $d_*=0$, continue until all zero distances are resolved. Stop when the $k$th largest observed score strictly exceeds this bound. Handle ties at equality. For the three records in §4.1, after two observations and even with $d_*=3$ known, the second score of $1/32$ still falls below the bound of $1/3$.

The largest distance returned by approximate search generally cannot serve as this lower bound. Expand $L$ progressively and rerank by original distance and age, or retain candidates per event-time bucket and rank them together. Bucketing protects recent records at the cost of multiple searches and merging. For minimum bucket age $A$, tighten its score bound by multiplying by $2^{-A/H}$. For a Gaussian distance kernel with equal observation weights, the objective is equivalent to minimizing $d_i^2/(2h^2)+(\log 2)\Delta t_i/H$. Appending timestamps as a Euclidean coordinate introduces squared age and changes the ranking.

**Separate missing entries from valid identifiers.** Faiss [`search` pads missing identifiers with `-1`](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/Index.h#L131-L141). Using this directly to index a NumPy response array wrongly reads its last row. hnswlib [`knn_query`](https://github.com/nmslib/hnswlib/blob/v0.8.0/python_bindings/bindings.cpp#L638-L669) can throw an exception when too few neighbors are available. Check eligible counts before expanding search. Native Faiss [Flat storage shifts records forward after deletion](https://github.com/facebookresearch/faiss/blob/v1.10.0/faiss/IndexFlatCodes.cpp#L53-L74). hnswlib supports [deletion markers and conditional slot reuse](https://github.com/nmslib/hnswlib/blob/v0.8.0/README.md#L54-L81), and its Python interface does not support concurrent `add_items` and `knn_query`. After every insertion or deletion, verify response versions by stable external identifier. Test deleted records, adjacent records, and new insertions.

**Compare backends at matched recall.** [Qi et al. (Meta and NVIDIA, 2025, Tables 1 and 2)](https://engineering.fb.com/2025/05/08/data-infrastructure/accelerating-gpu-indexes-in-faiss-with-nvidia-cuvs/) compared classic Faiss graphics processing unit (GPU) indexes with cuVS. On an H100, for top-10 search at 95% recall over 5 million 1,536-dimensional text vectors, IVF PQ single-query latencies were 1.78 and 0.22 milliseconds, respectively. Over 100 million 96-dimensional image vectors, they were 0.49 and 0.17 milliseconds. The comparisons differ in vector distribution, dimensionality, and collection size simultaneously, precluding attribution to one factor. Budget with end-to-end latency for actual requests, including filtering, retrieval, original-vector reads, reranking, estimation, and fallback. Report concurrent load, batch size, and tail percentiles separately. If vector reads or local fitting dominate, examine the cost of fetching originals after compression and whether $L$ needs to be so large.

## 8. Translate retrieval error into prediction and decision error

### 8.1 What do three replays reveal?

For the same queries, fix information availability, target, reference identity rules, distance, tie handling, estimator, and fallback. For a continuously updated system, replay each request against the snapshot actually visible at the time. Respect access limits throughout.

| Replay | Records considered | Method | What the comparison establishes |
|---|---|---|---|
| Exact search over all eligible records $E$ | Valid versions in $E_q$ | Compute the intended distance for every record and apply the agreed ordering. | Is the local method worth using given the available information? |
| Exact search over visible records $V$ | $E_q\cap V_q$ | Apply the same distance, total order, and estimator. | Which neighbors disappear because of visibility gaps, and how do replacements change loss? |
| Approximate search over visible records $P$ | Same visible snapshot and eligibility rules | Use actual candidate generation, filtering, and reranking. | What is the combined effect of the search budget, approximate scores, and truncation? |

If a revoked record contributes, report the eligibility violation first. Treating it as ordinary approximation error conceals the problem. If a vector appears in the wrong version, locate the mismatch first. To distinguish missed records from distance distortion, add two replays within the candidates from $P$. First fix the final identifiers and recompute only distances and weights using original coordinates. Then fix the entire candidate set, rerank by original distance, and select the top $k$ again. The first step checks weights. The second also checks ranking within the candidate set. Recovering records absent from the candidates requires changing the search scope or method.

For the loss on each common request, $\ell_P-\ell_E=(\ell_V-\ell_E)+(\ell_P-\ell_V)$. Averaging with identical evaluation weights preserves this equality. The decomposition depends on the specified intermediate path, and the two terms may have opposite signs. Discarding fallback requests or timeouts separately for each path destroys comparability.

### 8.2 Define the recall denominator first

For a given comparison, let $T$ be the exact target set and $J$ the final selected set. Deduplicate first by stable identifier and valid version. For $T\ne\varnothing$, record

$$
R_{\mathrm{cand}}=\frac{\#(C_q\cap T)}{\#T},\qquad
R_{\mathrm{used}}=\frac{\#(J\cap T)}{\#T}.
$$

Here $J$ denotes selection before zero-weight and fallback rules. Check actual contributors $U_q$ separately. When $T$ is the exact top $k$ from the full eligible set, records absent from the index count as misses. To evaluate search alone, use the exact top $k$ from the visible eligible set. For the recency-adjusted rule in §4.1, use the complete score to determine both targets. If only $k'<k$ eligible records exist, use $k'$ as denominator and report the fraction falling short of $k$ separately. For empty exact sets, check erroneous returns and fallback separately. Do not assign perfect recall by default. For radius searches, also count returns outside the exact set and measure the largest distance beyond the boundary. Averaging per request weights requests equally. Dividing total hits by total targets weights target records equally.

When any choice among boundary ties is acceptable, let $T_<$ contain records strictly closer than $r_k$ and $T_=$ those exactly at $r_k$, with $k$ records required. A tie-adjusted hit count is

$$
\#(J\cap T_<)+\min\{\#(J\cap T_=),\,k-\#T_<\}.
$$

Extra boundary records cannot compensate for missing interior points. But with different labels at equal distances, even full credit by distance can yield a different prediction. For deterministic results, check identifiers against the agreed total order as well. If all ties must enter, use the expanded target set directly.

**Distance guarantees differ from identifier recall.** With enough neighbors and no finite distance limit, SciPy 1.15.2 [`cKDTree.query`](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.spatial.cKDTree.query.html) guarantees that the $k$th returned distance is at most $(1+\mathrm{eps})r_k$ for the specified `eps`. If the $k$ returned entries are distinct and eligible and $r_{k+1}>(1+\mathrm{eps})r_k$, this guarantees the correct top-$k$ set. Otherwise the distance bound alone cannot certify membership. The guarantee does not transfer to arbitrary graph search widths. [Reeve and Brown (2017, Theorem 3)](https://proceedings.mlr.press/v76/reeve17a/reeve17a.pdf) bound cost-sensitive classification risk under assumptions on the manifold, density, smoothness of conditional probabilities, classification margin, and approximation factor. Mean recall on one collection cannot establish those premises.

**Reported errors in both directions for approximate radius search.** [`query_ball_point`](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.spatial.cKDTree.query_ball_point.html) uses different bounds. A node can be skipped if its minimum possible distance exceeds $r/(1+\mathrm{eps})$ and included wholesale if its maximum possible distance is below $r(1+\mathrm{eps})$. The check indexed two one-dimensional datasets separately with default `cKDTree` settings and queried at 0 with $r=1$. Exact search selected the first point of each. With `eps=0.2`, it returned neither point from $(0.95,1.01)$ but both points from $(0.8,1.1)$. Recomputing candidate distances removes 1.1 but cannot recover 0.95. Recheck distances exactly for a hard radius exclusion. Prefer exact search if completeness is required too. Only when the stated pruning rules hold and no other truncation applies should one consider searching at $r(1+\mathrm{eps})$ and filtering at $r$. Check floating-point boundaries and additional cost separately.

### 8.3 Transferred weight controls error in a bounded mean

Suppose both paths return local weighted means, response versions agree, and $Y_i\in[a,b]$. Align nonnegative normalized weights $w,\tilde w$ by record identity over their union, filling absent entries with zero. Define total variation (TV) distance as

$$
D_{\mathrm{TV}}=\frac12\sum_i|w_i-\tilde w_i|
=1-\sum_i\min(w_i,\tilde w_i).
$$

Because $\sum_i(w_i-\tilde w_i)=0$, subtracting a common midpoint from all responses leaves the prediction difference unchanged. Thus

$$
\begin{aligned}
|\widehat y-\widetilde y|
&=\left|\sum_i(w_i-\tilde w_i)\left(Y_i-\frac{a+b}{2}\right)\right|\\
&\le \frac{b-a}{2}\lVert w-\tilde w\rVert_1
=(b-a)D_{\mathrm{TV}} .
\end{aligned}
$$

Equality is attainable with responses $b$ at all positive weight differences and $a$ at all negative ones. Physical bounds give an advance guarantee. Extrema observed in the current union yield only a retrospective bound. If labels also change, replace weights on a shared response table first and then account for $\sum_i\tilde w_i(Y_i-\tilde Y_i)$. Report cases without comparable historical versions separately to avoid attributing their entire difference to retrieval.

Let $M=\sum_{i\notin J} w_i$ be the missed weight among exact neighbors. If exact weights lie entirely on $T$, total variation can be written as

$$
D_{\mathrm{TV}}=M+\sum_{i\in T\cap J}(w_i-\tilde w_i)_+ .
$$

For two equally weighted sets of size $k$, $D_{\mathrm{TV}}=1-R_{\mathrm{used}}$. Suppose retrieval within the same visible set merely replaces missed top-$k$ records with more distant ones. Use the same nonincreasing distance function for raw weights, no additional observation weights, a fixed bandwidth, and positive denominators on both sides. Total raw weight cannot increase after replacement. Normalized weights of shared records can only increase or stay fixed, so $D_{\mathrm{TV}}=M$. Recompute the second term when weighting depends on exposure, age, source, compressed distances, or each path’s own $k$th distance. Even identical identifiers can then yield error.

**Arithmetic check with two hits out of three in both cases.** Exact neighbors have raw weights $(8,2,1)$ and responses $(1,0,0)$, giving $8/11$. A substitute has raw weight $1/2$ and response 0. Replace one original record at a time.

| Record replaced | Recall | Missed mass $M$ | New mean | Absolute change | Decision at threshold $1/2$ |
|---|---:|---:|---:|---:|---|
| First | $2/3$ | $8/11$ | 0 | $8/11$ | Positive to negative |
| Third | $2/3$ | $1/11$ | $16/21$ | $8/231$ | Remains positive |

Conversely, both records in §4.1 were retrieved, yet confusing squared and ordinary Euclidean distances changed the prediction. Recovering the set rules out misses while leaving possible weight mismatches.

### 8.4 Which outputs need another check?

**Class probabilities and actions.** For weighted empirical probabilities based on hard labels, grouping records by class cannot increase total variation. Any class probability changes by at most $D_{\mathrm{TV}}$, and the probability vector changes by at most $2D_{\mathrm{TV}}$ in $L_1$. Each class corresponds to a set of records whose net change cannot exceed the sum of all positive differences or the magnitude of all negative ones. A binary decision stays fixed if the exact probability lies farther than $D_{\mathrm{TV}}$ from the threshold. A multiclass gap above $2D_{\mathrm{TV}}$ between the first two classes also suffices. The converses do not hold. For cost-based actions, let $a_*$ be the optimal action under exact search. For each competitor $a$, write $g_c=C(a,c)-C(a_*,c)$. The action stays fixed if every competitor satisfies

$$
\sum_c g_c\widehat p_c>(\max_c g_c-\min_c g_c)D_{\mathrm{TV}}
$$

For downstream calibration, prior adjustment, hard thresholds, or other constraints, propagate changes through to the actual decision scale before assessing acceptance.

**Quantiles.** For any $t$, the event $Y_i\le t$ also specifies a set of records. Thus $\sup_t|\widehat F(t)-\widetilde F(t)|\le D_{\mathrm{TV}}$. Write $D=D_{\mathrm{TV}}$. If $0<\tau-D\le\tau+D<1$, lower quantiles satisfy

$$
\widehat Q_{\tau-D}\le\widetilde Q_\tau\le\widehat Q_{\tau+D}.
$$

Below $\widehat Q_{\tau-D}$ the new cumulative mass is still below $\tau$, giving the lower bound. At $\widehat Q_{\tau+D}$ the new mass reaches at least $\tau$, giving the upper bound. If a level is out of range, use the known response limit on that side. A small $D$ can still yield a very wide interval. For two responses 0 and 100, reducing the mass at zero from 0.901 to 0.899 gives total variation of only 0.002 but moves the lower 0.9 quantile from 0 to 100. Inspect cumulative mass and gaps in response values near the target level.

**Local linear fits and fallback.** If each set of equivalent weights in §5 sums to 1, the centered $L_1$ bound still holds. Half the $L_1$ difference can exceed 1, so it cannot represent missed probability mass. Check directional coverage, condition number, and the signs of $\ell_i$. If either path can switch to fallback, count requests where both stay local, only the exact path stays local, only the approximate path stays local, or both fall back. Compare final outputs, losses, and decisions directly for switches. Report weight bounds only for requests with local values on both paths.

### 8.5 Allocate error budgets to candidates, distance, and postprocessing

If every candidate distance has proven absolute error at most $e$ and candidates include the true top $k$, then $d_{(k+1)}-d_{(k)}>2e$ suffices to preserve the top-$k$ set. The $k$th distance can rise by at most $e$, while later records remain at least their original distances minus $e$. Compressed indexes generally provide no such uniform record-level bound. A maximum from a few sampled points cannot replace it. In that case, use the same snapshot and stratify checks by distance gap, zero-distance rate, filter fraction, and shard.

**Convert quantization error to inverse-distance weight error.** For an uncompressed query, let $e_i=\|x_i-\tilde x_i\|$. By the reverse triangle inequality, Euclidean distances satisfy $|\tilde d_i-d_i|\le e_i$. With fixed positive observation weights, identical neighbors, $v_i=a_i/d_i$, and $e_i<d_i$,

$$
\left|\frac{\tilde v_i}{v_i}-1\right|
=\frac{|d_i-\tilde d_i|}{\tilde d_i}
\le \frac{e_i}{d_i-e_i}.
$$

If $e_i<d_i/2$ for every neighbor, take the largest right-hand side as $\epsilon$ below. For example, $e_i\le d_i/11$ throughout implies $\epsilon\le0.1$. The same absolute reconstruction error near zero can invalidate the bound. Fetch original vectors for recomputation first, checking zero distances and candidate substitutions separately. The derivation assumes real arithmetic. Account separately for rounding error in the computational routine.

For identical sets with positive raw weights and $\tilde v_i=v_i(1+\delta_i)$, $|\delta_i|\le\epsilon<1$, let $\bar\delta=\sum_iw_i\delta_i$. Then

$$
\tilde w_i-w_i=w_i\frac{\delta_i-\bar\delta}{1+\bar\delta},\qquad
D_{\mathrm{TV}}\le\min\left(1,\frac{\epsilon}{1-\epsilon}\right).
$$

If this loose bound cannot resolve the budget decision, derive a sharp one. For $0<\epsilon<1$, let $a=1-\epsilon$, $b=1+\epsilon$, $r_i=1+\delta_i$, and $t=\sum_i w_i r_i$. Here $a,b$ bound weight multipliers. The convex function $(r-t)_+$ on $[a,b]$ lies below the chord joining its endpoints. Combining this fact with $t+ab/t\ge2\sqrt{ab}$ gives

$$
D_{\mathrm{TV}}
=\frac{\sum_iw_i(r_i-t)_+}{t}
\le\frac{(b-t)(t-a)}{(b-a)t}
\le\frac{\sqrt b-\sqrt a}{\sqrt b+\sqrt a}
=\frac{\epsilon}{1+\sqrt{1-\epsilon^2}}.
$$

Equality holds when multipliers take only the two endpoint values and have weighted mean $\sqrt{ab}$. For instance, if all positive raw weights have relative errors at most 10%, reweighting alone can change a single class probability by at most about 0.05013. A common multiplier gives zero difference. Near zero with inverse distances, or at very low temperatures with exponential weights, small absolute distance errors can cause large relative weight errors. If this effect dominates, fix candidates and recompute distances from original vectors to see whether weights recover. If recomputation fails because target neighbors never entered the candidate set, expand search. If even exact estimation trails the baseline, return to §§2–3 to examine the representation and local support.
