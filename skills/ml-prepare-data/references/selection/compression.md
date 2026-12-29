# Compare representations and selection stability

Chapter X · [§§1–2](search.md) · [§§3–4](value.md) · §§5–6 · [§7](cost.md) · [Sources](cost.md#references)

## 5. Choose the representation and its capacity by task loss

### 5.1 Identify the resource to conserve

Reducing the number of sources, raw fields, model input dimensions, nonzero entries, bits per value or bytes transferred can require different designs. If the system must stop reading certain fields, start with a subset of the original columns or a representation derived solely from permitted fields. If the bottleneck occurs after the model receives its inputs, consider lower-dimensional representations that still use all raw fields.

| Representation | What it can preserve | What to check |
|---|---|---|
| Original or representative columns | Meaning, units, thresholds on individual columns and direct traceability | Whether deviations from the representative still matter and whether other derived features still require removed columns |
| Principal component analysis (PCA) or truncated singular value decomposition (SVD) | A linear approximation to inputs that vary together, using a few directions | Centering and scaling affect the directions. A low-variance direction can determine the target. The output may become dense. |
| Sparse projection | Each new coordinate can depend on a small subset of fields. | The union of fields used across all retained directions and any indirect dependencies introduced by preprocessing |
| Random projection or feature hashing | Approximate distances or inner products in a limited number of dimensions | Neighbor rankings and threshold decisions can change. Hash collisions merge distinct features into one coordinate. |
| Lower-precision floating point or scalar quantization | The original number of coordinates with fewer bits per value | Whether the range suffices and whether rounding or clipping changes threshold decisions or neighbor rankings |
| Binary quantization or product quantization (PQ) | Compact codes for vector storage and approximate retrieval | Compatibility with the scoring method, candidates lost before exact reranking and any need to retain original vectors |
| Supervised projection or a few task scores | Low-dimensional variation associated with a specified target | Label eligibility and distinctions that become predictive only in combination with other inputs |

**Check constraints on explanations and monotonicity before mixing fields.** If each decision needs an explanation in terms of the original fields, projections or hash collisions can obscure individual contributions. For monotonicity in a raw field, trace every path from that field through derived features to the prediction. Monotonicity constraints on individual projected coordinates rarely suffice on their own. If the guarantee fails, keep the field separate, constrain its effect and exclude it from mixed transformations, or reject the design.

Column selection for matrix reconstruction and column selection for prediction optimize different objectives. Sparse principal components restrict the columns in each direction. The set of sources required across directions can still be large (Belhadji et al., 2020, Bertsimas et al., 2022).

For random mappings, identify the geometric relationships the downstream computation uses. Under suitable conditions, a random projection approximately preserves pairwise distances in a finite point set with high probability. Signed feature hashing can yield unbiased inner product estimates under suitable randomization. Deployment uses a particular mapping. Compare key neighbors, rare features and task loss across mappings before fixing the version (Weinberger et al., 2009, scikit-learn, *Random Projection*).

### 5.2 Determine which distinctions compression removes

Let $X$ denote the inputs to compress and $Z$ the remaining inputs. The model receives $U=T(X)$ and $Z$. For a fixed $Z$, distinct values of $X$ that map to exactly the same $U$ become indistinguishable. For nearby values of $U$, check whether storage precision, measurement noise and the downstream model still permit discrimination. If loss on critical requests exceeds tolerance, retain the relevant columns, increase dimensionality or change the compression method.

For squared loss, fix the mapping $T$ and assume the target $Y$ has a finite second moment. Let $R^*$ be the minimum mean squared error over all measurable predictors of $Y$ from the given inputs in the same population. The conditional mean decomposition gives

$$
R^*(U,Z)-R^*(X,Z)
=\mathbb E\!\left[
  \bigl(\mathbb E[Y\mid X,Z]-\mathbb E[Y\mid U,Z]\bigr)^2
\right].
$$

Compression raises the minimum attainable error if $X$ still distinguishes conditional means given $U,Z$ on a set of positive probability. A zero difference establishes preservation of the conditional mean alone. Quantiles, tail probabilities or other relevant distinctions can change. With finite samples, compression can improve actual predictions by reducing estimation error (Covert et al., 2020, 2023).

**A representation can retain 99% of the variance and lose the entire predictive signal.** Suppose two independent inputs have zero means and variances 99 and 1. The target equals the second input. Without other inputs or column standardization, the first population principal component retains only the first input. Using this component alone raises the minimum mean squared error from 0 to 1. Jolliffe (1982) discusses the importance of low-variance components in regression.

Use cumulative explained variance and reconstruction error to describe the retained input variation. Decide by task loss, with particular attention to infrequent requests for which errors are costly. Aggregate reconstruction error can also conceal differences between populations. If such differences occur, check their effect on predictions (Samadi et al., 2018).

### 5.3 Separate a change of coordinates from a reduction in dimension

**Specify the scale of each quantity before projection.** PCA on centered data favors directions of high variance. Standardization changes the relative weight of quantities with different units and magnitudes. It can amplify low-amplitude noise. In scikit-learn, PCA centers columns by default without scaling them, while truncated SVD can operate on uncentered sparse inputs. Even at equal dimension, the two representations may capture different variation (scikit-learn, *PCA* and *TruncatedSVD*).

**When compression degrades performance, include a change of coordinates alone as a control.** For $d$ original dimensions, compare the original coordinates, a full $d$-dimensional orthogonal transform and a truncation of that same transform to $k$ dimensions, if feasible. Keep other preprocessing fixed and refit the downstream model in each case.

- The full transform preserves information and Euclidean distances. If performance changes at this step, check sensitivity to orientation, regularization and the computing budget. A threshold that requires one split on an original column may need several splits after rotation.
- Truncation to $k$ dimensions can change both the information available and model complexity. The additional performance difference can reflect both information loss and a change in estimation difficulty.
- If the centered training matrix has rank below $d$, retaining all directions with nonzero variance and restoring the training mean reconstructs the training observations. New observations outside that subspace may be impossible to reconstruct. This control does not establish full invertibility.

In a tabular classification benchmark with numerical features, Grinsztajn et al. (2022, §5.4) applied the same random rotation to training and test inputs and observed changes in the relative performance of models. If critical thresholds concentrate in a few columns, leave those columns intact and compress the rest.

### 5.4 Set capacity and decide which original inputs to retain

**Derive candidate capacities from actual constraints.** Choose feasible dimensions and bit widths given storage, latency and model size. Keep the original representation as a reference. First compare a broad range. Refine the search where cost or performance changes appreciably. Fit each dimension separately when it requires different directions. Use a prefix of a longer representation as a designated shorter representation only if the design supports truncation.

**Evaluate precision and dimensionality separately.** First compare 32-bit floating point with lower precision at fixed dimension. Then assess any further need to reduce dimension. Both float16 and bfloat16 occupy 16 bits. The former offers more significant bits over their common normal range. The latter has a wider exponent range. For linear quantization to 8-bit integers (int8), record the scale, zero point and treatment of values outside the range. A narrow range can clip extremes. A wide range can map common neighboring values to the same level (Open Neural Network Exchange, *QuantizeLinear*).

Binary quantization can store the sign of each coordinate as a bit. Product quantization partitions a vector into subvectors and learns a codebook of representative vectors for each part. Store the index of the nearest representative for each part. Use a compatible distance computation or decode first. The numerical order of indices carries no distance information (Jégou et al., 2011, Sentence Transformers, *Embedding Quantization*). Estimate quantization ranges or learn codebooks using only eligible fitting data for the current round. Version them with the encoding, query and decoding rules.

For a storage-only change, keep the model fixed and compare the actual read and decode paths. With an existing tree, count requests that cross a split threshold because of quantization. If deployment includes retraining, refit with the corresponding input precision. Compare scores, decisions and task loss on common requests. For neighbor search, also count new ties and omitted candidates from the original shortlist. Exact reranking cannot recover excluded candidates.

**For supervised compression, identify where labels enter.** One supervised principal component method screens columns by marginal association with the target and fits components to the selected columns. Partial least squares uses joint variation in inputs and targets to find directions. Marginal screening can discard columns useful only in combination. Directions selected by partial least squares may poorly serve a nonlinear predictor (Bair et al., 2006, scikit-learn, *Cross Decomposition*).

A shared projection fitted within the training pipeline can usually define one coordinate system for the training and held-out requests of the same model. Projections fitted separately on different batches can differ in direction and ordering. Check alignment before combining coordinates by column number.

When a separately trained upstream model compresses inputs into prediction scores, downstream training rows usually need out-of-sample scores. Exclude each row and related data that require isolation from both upstream fitting and selection (scikit-learn, *StackingClassifier*). Set aside evaluation data before generating training scores within the remainder. Scoring the full table before splitting can transmit evaluation labels through other training rows. See [Chapter IX, §5](../fitting/scores.md#5-use-upstream-model-outputs-as-downstream-features) for exclusion and alignment across folds.

**For existing vectors, check output length and encoding cost separately.** Some nested representations train prefixes of several lengths for prediction or retrieval. Ordinary vectors lack that ordering guarantee. Even with a supported prefix, apply the normalization required at that length. Count an encoding saving only when execution actually omits layers or operations (Kusupati et al., 2022, Zhang et al., 2026).

If most of the loss traces to a few original columns, also compare a design that retains those columns alongside the compressed representation. If restoring the columns requires access to an expensive source, recalculate the total cost of all required operations. If compression works when one group is used alone, check whether it preserves interactions when other inputs return.

## 6. Assess the stability of selection, performance and individual decisions

### 6.1 Repeat the choices that can change

A single list records one selection. To find out whether the next training run might replace critical inputs, repeat selection itself. Repeatedly training with a fixed list cannot reveal variability in screening or compression.

| Source of variation | Comparison | Results to retain |
|---|---|---|
| Randomness in training or search | Fix training data and repeat randomized screening, projection, search and training. | Where results first diverge and which groups and dimensions are selected at equal budgets |
| Training data | Resample or hold out the specified independent units. Repeat screening, combination and fitting each time. | Eligible candidates, final list, required sources, loss and cost |
| Time and data updates | Advance through successive periods on the actual update schedule. Use only data available by each update. | Candidates that appear or disappear, coverage, source quality, selection and subsequent performance |
| Input variation with a fitted model | Hold fitted state fixed and simulate an isolated missing input or a shared outage. | Changes in predictions, fallback rate and affected requests. Report separately as input sensitivity. |

Selection stability measures whether the algorithm selects the same inputs when training samples or randomness change (Nogueira et al., 2018). Other work studies the sensitivity of algorithm outputs to removing an input (Ma & Sun, 2026). The two measures are not interchangeable. Identify the intervention when reporting either measure.

For candidates generated from training data, report how often each was eligible, how often it was selected when eligible and how often it reached the deployed design. Distinguish a source not yet available in a period from one available but unselected. Show period-specific results when systematic changes over time could be mistaken for sampling variation.

### 6.2 Compare lists in common units

For features eligible in every round, record selection frequencies, combinations selected together and the number selected per round. For interchangeable members, also record how often at least one member of a group was selected. For a group that works only as a unit, count complete selections. Define groups before comparing lists to avoid concealing differences by regrouping after the fact.

**Interpret overlap relative to the candidate set.** Two independent uniform selections of $k_1$ and $k_2$ features from the same $d$ candidates have expected intersection size $k_1k_2/d$. Two random selections of 80 out of 100 features therefore share 64 in expectation. Report mandatory columns separately. A random reference should observe the same group, exclusivity and cost restrictions as the actual selection.

For a fixed candidate universe and variable subset sizes, consider a chance-adjusted measure. Nogueira et al. (2018, Definition 4) use the sample variance of binary selection indicators for each column and adjust for the average selection proportion. When every run selects everything or every run selects nothing, the denominator vanishes. Report the outcome directly. Consistently selecting the same uninformative columns also yields stable lists. Stability alone is a poor optimization objective (Hamer & Dupont, 2021).

**Selection frequency does not estimate the probability that a feature is useful.** If a frequency threshold determines the final list, apply this aggregation step within the data eligible for selection. Bounds on false selections in stability selection require particular sampling schemes, thresholds and assumptions. Counts across ordinary cross-validation folds carry no such automatic guarantees (Meinshausen & Bühlmann, 2010).

For projections, compare dependencies and output dimensions first. Coordinate indices alone say little about direction. To compare directions, use a common original feature order and scale to compare retained subspaces, or compare reconstructions and task outputs on common requests. Two bases for the same subspace can yield identical reconstructions yet different predictions from a model that splits on individual columns.

### 6.3 Compare consequences on the same requests

Designs with similar aggregate loss can fail on different requests. Align individual results when the same eligible requests can be evaluated with each fixed design. For classification, count decision changes. Once labels arrive, distinguish corrections, newly introduced errors and changes from one wrong class to another. Without labels, disagreement alone cannot identify improvement. For rankings, examine entries into and exits from the top ranks. For regression, count differences beyond the application tolerance. Break down each change by critical populations, source coverage and error cost (Marx et al., 2020).

| Change in selected inputs | Performance and individual decisions | Next step |
|---|---|---|
| Small | Stable loss and critical decisions | Check for cheaper candidates that meet the same requirements. |
| Large | Stable loss and critical decisions | Identify substitutes. Prefer reliable sources and combinations that require less maintenance. |
| Small | Unstable loss or critical decisions | Examine input versions, coverage, parameters, thresholds and request mix. Increasing list overlap rarely helps locate the cause. |
| Large | Unstable loss or critical decisions | Hold some choices or dependencies fixed to isolate the source of variation. Retain the compliant design if critical requirements remain uncertain. |

For comparisons on common requests, use only designs that had no prior access to those outcomes. If each period permits evaluation only on its own subsequent requests, report performance and request composition by period. Differences between averages on distinct requests cannot identify how many individual decisions would change.
