# Choose tree growth and input precision

Chapter V · [§1–3](updates.md) · **§4** · [§5](histogram.md) · [§6](xgboost.md) · [§7](lightgbm.md) · [§8](catboost.md) · [§9–10](delivery.md)

When an expected split is absent, check candidate bins, leaf support and constraints before increasing tree depth.

## 4. Select partitions, tree shape and structural constraints

### 4.1 Identify which distinctions survive histogram construction

Candidate thresholds on continuous feature $x_j$ assign values to finite bins. Accumulate counts $N_b$, gradients $G_b$ and curvatures $H_b$ for each nonmissing bin in a node. For a cut after bin $k$,

$$
(N_L,G_L,H_L)=\sum_{b\le k}(N_b,G_b,H_b).
$$

Subtract from nonmissing totals for the right child. If missing routing is learned, add the missing bin to each side in turn, check eligibility and compare scores. Preordering missing values at one end produces different candidates. Unordered category codes require indicator splits, node-specific ordering or training statistics.

**Bins determine candidate availability.** Two requests identical after binning, categorical processing and missingness checks cannot be separated on those coordinates by constant-leaf trees. Offsets, continuous terms inside leaves or external fallback can still produce different outputs. Depth cannot recover distinctions lost in every field.

| Observation | Minimal comparison | Decision |
|---|---|---|
| High-weight observations in a wide bin | Identify whether binning uses counts, weights or curvature. Increase resolution for that field and rebuild with the same sample and objective. | Retain extra resolution if the cut appears and independent error falls. Otherwise inspect sampling, rounding and ties. |
| Path changes concentrate where missingness rises | Replay known values, explicit zeros, absent entries and missing values through one saved model. | Repair input conversion first. Validate new patterns separately or fall back. |
| High training gain on many categories | Examine familiar and rare levels, unseen combinations and unseen levels on fixed splits. | Rebuild eligible statistics for leakage or inappropriate entity overlap. Compare pooling, smoothing and restricted combinations for sparse support. |
| More candidates without predictive gain | Inspect independent sources, curvature, path limits and actual splits around new thresholds. | Restore the cheaper setting if more bins leave usable candidates unchanged. |

See [Chen and Guestrin (2016, §3)](https://arxiv.org/abs/1603.02754) on weighted quantile sketches and sparsity-aware search. Binning time, weights and caching vary. For reused quantized objects, confirm that changing settings actually changes thresholds.

### 4.2 Compare depth, leaf count and sampling at a common budget

Level-wise growth expands nodes by depth. Leaf-wise growth selects the eligible leaf with greatest current gain. Symmetric trees additionally share one split per level. Ordinary level-wise trees may use different splits at the same depth. With root depth zero, $L$ leaves and two nonempty children per split, maximum depth ranges from $\lceil\log_2 L\rceil$ to $L-1$. Symmetric trees can allocate unvisited leaf positions.

If each leaf requires $m$ distinct contributing rows counted once, $L\le\lfloor n/m\rfloor$. With minimum curvature $h_{\min}>0$ per leaf and additive nonnegative curvature totaling $H_{\mathrm{root}}$, a split tree has $L\le\lfloor H_{\mathrm{root}}/h_{\min}\rfloor$. An ineligible root usually remains alone or stops growth. Approximate counts, parent-only checks or repeated sampling invalidate a literal count bound. Gain, depth and growth strategy impose further limits.

**Test limits that can bind.** On the same training window, compare depths 3 and 6 or 7, 15 and 31 leaves. At the cap, check whether additional splits reach regions with systematic error. With few leaves, inspect feasibility first. Report the distribution of path lengths over requests and maximum depth for uneven trees. For symmetric trees also report occupied leaves and category table storage. Refine the search where settings actually change tree shape.

**Row sampling.** For $r$ critical rows independently retained with probability $s$, the probability of missing them all is $(1-s)^r$. For a simple random sample of $m$ out of $n$ without replacement, it is $\binom{n-r}{m}/\binom{n}{m}$, zero for $m>n-r$. Independent half-sampling misses three critical rows with probability $1/8$. Child support must still suffice. Recalculate for gradient sampling, group sampling or weight perturbation. See [Friedman (2002)](https://doi.org/10.1016/S0167-9473%2801%2900065-2).

**Column sampling.** Uniformly selecting $q$ of $p\ge2$ columns without replacement for an entire tree includes two specified fields with probability $q(q-1)/[p(p-1)]$. For node-level sampling use conditional path probabilities. Check whether interaction constraints filter fields before or after sampling. Fewer columns reduce search but may rarely expose important combinations. Compare score variance at fixed rounds, then total cost to equal quality.

After a reproducible full-data fit, try reducing one sampling fraction from 1 to 0.8 with the other fixed. Check multiple independent seeds if important subgroups become unstable. If the result depends on a few rows selected by chance, improve support, reduce local flexibility or restore the full sample.

### 4.3 Trace constraints through splits and descendant leaves

Suppose increasing $x_j$ must never reduce a prediction on the allowed domain with other raw inputs held fixed wherever the domain permits. First assume one changing model coordinate, a nondecreasing initial term, nonnegative learning rates and constant leaves. Nondecreasing trees give a nondecreasing sum. A nondecreasing scalar inverse link preserves the property.

At a constrained split, $u_L\le u_R$ alone cannot bind later descendants. A sufficient construction chooses $m$ between the values, tightens the left descendants' upper bound to $m$ and the right descendants' lower bound to $m$ while retaining existing bounds. Separating all descendants can be excessive if only corresponding predictions must be ordered. Propagating bounds among comparable regions requires more state and updates. See [Auguste, Malory and Smirnov (2020)](https://arxiv.org/abs/2011.00986).

1. **Check the final stored values.** Surrogate curvature, quantile reestimation, linear leaves and additional updates can change the quantities constrained. Inspect final leaves, then each tree and the ensemble.
2. **Vary the intended quantity.** Change ratios, bin indicators, category combinations, references and routing consistently when a raw input changes. A single-coordinate result cannot cover these changes by itself.
3. **Check the required output.** Multiclass probability depends on other scores. Nondecreasing differences between the target score and every other score suffice. Include calibration, clipping and fallback switches.

**Two meanings of a prohibited interaction.** For a path restriction, collect all raw dependencies of all nodes on each path and require their union to fit inside one allowed group. Permitting $\{A,B\}$ and $\{B,C\}$ excludes a path using all three. A statistic derived from $A,C$ can violate the rule alone. For functional noninteraction, check the decomposition on the stated output scale. Two columns on a path need not give a nonzero mixed difference. A nonlinear transformation can induce response-scale interactions from additive tree scores.

### 4.4 Distinguish insufficient bins, insufficient support and active constraints

**Reported run.** For $x=0,\ldots,7$ and $y=(4,4,4,4,0,0,0,8)$, `HistGradientBoostingRegressor` used squared loss, unit weights, no leaf penalty, `max_iter=1`, `learning_rate=1`, `max_depth=1`, `max_leaf_nodes=2` and `early_stopping=False`. The initial mean was 3. Shifting inputs to $x+0.1$ with the same reference responses checks routing near cuts. These errors verify the rules only.

| `max_bins` | Minimum rows | Nondecreasing | Cut and child counts | Left and right predictions or root | Mean squared error on shifted inputs |
|---:|---:|---|---|---|---:|
| 2 | 1 | Yes | None, depth 0 | 3 | 7 |
| 2 | 1 | No | 3.5, 4 and 4 | 4, 2 | 6 |
| 8 | 1 | Yes | 6.5, 7 and 1 | $16/7$, 8 | $24/7$ |
| 8 | 2 | Yes | 5.5, 6 and 2 | $8/3$, 4 | $20/3$ |
| 8 | 3 | Yes | None, depth 0 | 3 | 7 |

With two bins the sole cut would require a higher left prediction. Eight bins can isolate the high endpoint with updates $16/7-3$ and $8-3$. Requiring two rows brings a zero into the right leaf. At three, no supported cut offers a positive ordered gain. The first and last runs both retain the root but require different remedies.

Fix eligible training and validation cases, raw inputs, objective and fit budget. Change one suspected restriction and rebuild affected quantization. Record available thresholds, actual depth, support, values and affected validation requests and errors. If relaxing a constraint alone helps, check its definition and domain. A model violating a hard requirement can only inform diagnosis.

### 4.5 Distinguish a guarantee from a finite check

With constant leaves, a constant starting term and other coordinates fixed, merge all cuts along the target direction. Evaluate each open interval, threshold and allowed endpoint and check adjacent values. This exhausts that slice. With continuous starting terms or leaf slopes, also check within intervals. Compare categories, missing states and numbers only where the requirement orders them.

To extend the claim, cover all relevant regions of other coordinates or use a structural proof, verification algorithm or valid bound. Let $\mathcal P$ be the allowed pairs with required $H(x')\ge H(x)$ for delivered function $H$. With $[z]_+=\max(z,0)$, define

$$
V^\star=\sup_{(x,x')\in\mathcal P}[H(x)-H(x')]_+ .
$$

One admissible violation beyond tolerance refutes the guarantee. A finite maximum is only a lower bound on $V^\star$. Accept a hard requirement on the basis of a reliable upper bound within tolerance or a structural proof covering the whole implementation. Otherwise justify a narrower domain, change the method or withhold deployment. For preferences report frequency, severity, coverage and predictive cost.
