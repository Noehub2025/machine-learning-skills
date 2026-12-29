# Find the first discrepancy between computation paths

Chapter XI · [§§1–2](inputs.md) · §3 · [§§4–5](reuse.md) · [§§6–7](updates.md) · [Sources](updates.md#references)

## 3. Compare training and prediction paths and locate discrepancies

### 3.1 Choose a comparison before deciding whether values should agree

Ask two questions separately. Did each path select the correct data and state under its own cutoff and update rules? Given the same data, state and request, do the two implementations produce results with the same meaning? The second check alone can miss a production read of the wrong version. The first alone makes it difficult to distinguish changes in the data from changes in the computation.

| Objective | Comparison | Interpretation |
|---|---|---|
| Locate an implementation discrepancy | Give both implementations the same request, snapshot, configuration and fitted state. Fix any order or branch that affects results. | Assess equivalence under each field's requirements. Relax execution constraints one by one to isolate the source. |
| Determine whether a historical backfill represents online service | Backfill actual requests at their original cutoffs with the update schedules and fallback rules then in force. Pair each result with the inputs delivered. | Differences may arise from availability, version selection and implementation. Separate them step by step. |
| Check how training rows received their values | Reconstruct state for each row using its fold, entity exclusions or eligible history at the time. | Out-of-fold values can differ from production mapping outputs. Verify the data used and the values computed on each path separately. |
| Determine whether two designs are interchangeable | Align requests and run each design with its own compatible state. Examine decisions, loss and constraints. | Conclusions apply to the specified task. When coordinates differ in meaning, omit coordinate-by-coordinate equality checks. |

**Consider target encoding.** An out-of-fold training value comes from a mapping that excluded the current row and the required related data during fitting. The mapping for new requests can use more eligible data. Applying the production mapping to the training set generally cannot reconstruct the out-of-fold column (scikit-learn, *TargetEncoder*). For ordered target statistics, reconstruct the eligible records preceding each row in the order used for training (Prokhorenkova et al., 2018). For chronological prediction, even an earlier record must have an outcome available by the specified time to contribute.

To compare two prediction implementations, select requests excluded from both fits and load the same production mapping on both paths. To reproduce the out-of-fold training column, use the original splits and their corresponding state. See Chapter IX, §§[3–4](../fitting/exclusions.md#3-generate-out-of-sample-features-within-the-eligible-training-data) and [6.1](../fitting/state.md#61-retain-training-features-separately-from-mappings-for-new-requests).

### 3.2 Report pairing coverage separately from discrepancies among paired requests

Determine the denominator from a request roster independent of both sets of results, then join the records from each path. Two response logs alone cannot reveal requests omitted from both. Report requests present on only one side, missing on both, duplicated ambiguously, lacking required historical versions or uniquely pairable. Duplicate keys that create many-to-many matches can count one request repeatedly (TensorFlow Data Validation, *DetectFeatureSkew*).

Let $Q$ be a prespecified set of requests expected to produce results on both paths, with $M$ the subset that can be paired reliably. For feature $j$, let $Q_j\subseteq Q$ denote requests expected to produce that feature. Let $E_j$ contain the requests in $Q_j$ that can be paired with enough evidence for a comparison, and $D_j\subseteq E_j$ the requests that violate the comparison rule for that feature. With equal request weights, report

$$
\begin{aligned}
\text{Pairing coverage} &= \frac{|M|}{|Q|},\\
\text{Comparison coverage for feature }j &= \frac{|E_j|}{|Q_j|},\\
\text{Discrepancy rate among comparable requests} &= \frac{|D_j|}{|E_j|}.
\end{aligned}
$$

Report a ratio as undefined when its denominator is zero. Use the prespecified rules to decide whether a feature was required, independently of whether a value appears in the logs. An explicit missing value on one path and a number on the other usually establish a difference in state. A field absent from the log gives no such evidence of what the model received. Even when neither path returns a prediction, check whether each handled the request as specified.

**Suppose one input can be checked for 800 of 1,000 requests and differs in 8.** The discrepancy rate among the requests checked is 1%. If all 1,000 required that input and the other 200 remain unresolved, the overall rate can only be bounded between 0.8% and 20.8%. If unpaired requests concentrate on the timeout path, recover evidence for that path first.

When summarizing by request, count any known discrepancy in a critical item once, even if multiple columns differ. Classify a request as matching only if every required comparison is possible and all agree. Report the remaining requests as unresolved. Examine the results by source, model version, request type and fallback path.

Distributional comparisons can reveal an overall shift. Permuting a column's values across requests, however, can leave its distribution unchanged. Conversely, a change in the population served can alter the distribution (Breck et al., 2017, 2019, Rabanser et al., 2019).

### 3.3 Define equivalence for each output type

When paths must be equivalent, require exact agreement on request and result keys, category identities, valid positions, missingness states, exact counts and specified versions. For unordered collections, compare member identities and required multiplicities. When order matters, compare positions, ranking and tie rules as well. For approximate retrieval, assess the agreed recall requirement and downstream effects. Restricting both sets to their intersection before comparing scores would conceal missing members.

For finite real numbers with the same units and meaning, a common comparison is

$$
|x-r|\le a+b|r|.
$$

Here $r$ is the reference, $x$ the value under comparison, $a\ge 0$ the absolute tolerance in the original units and $b\ge 0$ the relative tolerance. Near a reference of zero, the absolute tolerance usually dominates. Interchanging the values can change the verdict (NumPy, `numpy.isclose`). Handle nonfinite numbers, overflow and states represented by special values according to their own definitions. Increasing the tolerance cannot correct inconsistent units, misinterpreted missing values or incorrect quantization parameters.

**Assess numerical proximity and decision agreement separately.** Suppose the actual score differs from reference score $r$ by at most $\varepsilon$ and $|r-t|>\varepsilon$. Both scores then lie on the same side of threshold $t$. Within the boundary region, compare the decisions directly. An error bound for an input column cannot be assumed to bound the final score error.

**Trees and piecewise rules can change abruptly at a split.** Suppose a node branches left when $x\le 1$. If the value used at that node changes from $1$ to $1+10^{-7}$, a difference within numerical tolerance can still switch the branch from left to right. The score change depends on the leaves reached. For the same tree, report the fraction of changed paths among requests traceable on both implementations and locate the first divergence. Separately, report the fraction of changed decisions among requests with verifiable final decisions on both sides. For ranking tasks compare the shortlist and ranks. Specify acceptable changes in advance according to the intended use.

Different batch sizes, parallel reduction orders and arithmetic precision can produce floating-point differences at the bit level (PyTorch, *Numerical Accuracy*). Set tolerances using representation precision, normal operational variation and acceptable decision consequences. Where necessary, compute an independent, higher-precision reference. The largest observed sample discrepancy provides no error guarantee for all future inputs. Retain a fixed reference across successive releases. Even if every adjacent pair falls within tolerance, a sequence of small changes can move far from the original reference.

### 3.4 Locate the first observable discrepancy

Compare successive stages for the same set of discrepant requests and several matching requests. Reuse recorded intermediate results first, then recompute intervals where the evidence is incomplete. Stage-by-stage comparisons also help distinguish preprocessing, model conversion and execution errors in edge inference (Qiu et al., 2022).

| First observed discrepancy | What to hold fixed next |
|---|---|
| Candidates, members or source records differ | Query keys, cutoffs, snapshots, time boundaries, deduplication, exclusions and shards that have yet to respond |
| Source records agree but aggregates differ | Initial state, window progress, expiry and retractions, join multiplicities, denominators and accumulation order |
| Aggregates agree but transformations differ | Vocabularies and fitted parameters actually loaded, source item processing, encoders and computation precision |
| Transformations agree but model inputs differ | Column and candidate order, types before and after serialization, defaults, padding and any transformations repeated by the caller |
| Model inputs agree but predictions or actions differ | Verify that the records cover all inputs, then check the model, its internal state, inference settings, thresholds and postprocessing. |

The last matching point and first mismatching point delimit an interval to investigate. Under controlled conditions, replace the inputs or state of one step while holding the rest fixed and observe whether the downstream difference disappears. If substitution creates an impermissible combination of versions, compare complete compatible branches instead. After correction, trace the original request back through to the model input to check whether two errors had canceled each other.
