# Enforce restrictions on raw inputs

Chapter III · [§1–3](availability.md) · [§4–6](encoding.md) · **§7–8** · [§9–10](boundaries.md)

Define the allowed change to the raw fields. Trace all affected features and every prediction path. Use §7 for direction and proportionality or §8 for prohibited interactions.

[7. Make sign, monotonicity and proportionality requirements testable](#7-make-sign-monotonicity-and-proportionality-requirements-testable) · [8. Specify which variables may act together](#8-specify-which-variables-may-act-together)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. The LightGBM and CatBoost notes use documentation.

Central processing unit (CPU).

## 7. Make sign, monotonicity and proportionality requirements testable

### 7.1 Define comparable pairs of raw inputs

Let $\mathcal U$ be the raw input domain permitted by the contract and $H(u)$ the output of a fixed version on the specified scale. Let $\mathcal P\subseteq\mathcal U\times\mathcal U$ contain the input pairs for which the ordering must hold. The full nondecreasing requirement is

$$
H(v)-H(u)\ge0,\qquad \forall (u,v)\in\mathcal P.
$$

To define $\mathcal P$, specify which raw variable to change and in which direction. Identify the other raw variables to hold fixed, those that must change together and combinations that have no meaning. Given each raw state, recompute all derived features through the same procedure. State whether comparisons may cross missingness states, versions or fallback paths. If the requirement applies only in normal operation with all other information fixed, say so explicitly.

| Requirement | What to compare | Distinction to preserve |
|---|---|---|
| Nonnegative coefficient | The designated coefficient under the specified parameterization | With interactions, transformations or redundant encodings, a single sign may not restrict the raw effect. |
| Nonnegative prediction | Check $H(u)\ge0$ for every valid input. | Nonnegative outputs need not be nondecreasing in any given variable. |
| Nondecreasing prediction in a raw quantity | Compare final outputs for every permissible pair. | With other raw quantities fixed, several derived coordinates can change together. |
| Average slope of at least $m$ over every allowed positive increment | Require $H(v)-H(u)\ge m(a_v-a_u)$ for $a_v>a_u$. | For $m>0$, a plateau violates the requirement. |
| Proportionality to a reference given the other information | Compare $H(v)/b_v$ and $H(u)/b_u$ for positive references. | A nondecreasing prediction can have a varying ratio to the reference. |
| No interaction between two variables on a specified scale | Check the mixed difference on the four feasible combinations. | Define the raw variables, controls and scale separately (§8). |

Sign constraints can also depend on whether parameters are unique. For two identical columns, a linear prediction depends only on the sum of their coefficients. Constraining one coefficient to be nonnegative leaves the other free to make the total effect negative. When the direction of prediction matters, express the requirement in terms of an identifiable effect or prediction difference.

**Justify the input domain.** If a measurement identity ties two quantities together, changing one while holding all others fixed may be impossible. Highly correlated quantities that can vary independently are different. A rare combination may remain part of the domain for a hard constraint even when historical data provide little evidence for predictive accuracy there. Report the compliance domain and empirical support separately.

### 7.2 Trace one raw change through several input coordinates

Let $a$ be the raw quantity and $Z$ the raw conditions held fixed. For the linear predictor

$$
\eta(a,Z)=\alpha+o(a,Z)+\sum_j\beta_j\phi_j(a,Z),
$$

a change from $a_1$ to $a_2>a_1$ gives

$$
\Delta\eta=\Delta o+\sum_j\beta_j\Delta\phi_j .
$$

If the delivered prediction applies the same nondecreasing function to $\eta$ and no other path depends on $a$, then $\Delta\eta\ge0$ suffices for a nondecreasing output. This condition also covers bins and step functions. If some $\phi_j$ can decrease as $a$ increases, judge the sign of its contribution by the actual direction of change.

**Linear model with an interaction.** Let $\eta=\alpha+\beta a+\gamma z+\delta az$. Require it to be nondecreasing in $a$ at any fixed $z\in[l,h]$. The slope is $\beta+\delta z$. On a rectangular domain that admits at least two comparable $a$ values at every $z$, the necessary and sufficient conditions are

$$
\beta+\delta l\ge0,\qquad \beta+\delta h\ge0.
$$

Requiring $\beta\ge0$ alone controls the slope at $z=0$. Centering $z$ at $c$ changes the main effect coefficient to $\beta+\delta c$. The same prediction function can have different main effect signs under different centers. Translate the constraint along with the parameterization.

Endpoint checks suffice here because the slope is affine in $z$. For $\eta=a(z^2-1/4)$ on $z\in[-1,1]$, both endpoint slopes with respect to $a$ equal $3/4$, yet the slope at $z=0$ is $-1/4$. For nonlinear interactions, find the minimum slope on the feasible domain or establish a reliable lower bound. Also check jumps in piecewise models.

**Coupled phase coordinates.** For the phase in §6.6, if $\eta(t)=\beta_c\cos\theta(t)+\beta_s\sin\theta(t)$, then

$$
\frac{\mathrm d\eta}{\mathrm dt}
=\frac{2\pi}{P}\bigl(-\beta_c\sin\theta(t)+\beta_s\cos\theta(t)\bigr).
$$

Varying one coordinate alone usually leaves the unit circle. Check this derivative over the specified time interval or compare outputs directly at valid times. A periodic function that must be nondecreasing over an entire closed period must be constant because the endpoints agree. If the requirement concerns elapsed time, model duration separately from phase.

**Raw variables that must change together.** For a nondecreasing requirement along $(a,b)\mapsto(a+s,b+cs)$, check the directional derivative of a differentiable function along the feasible segment.

$$
\frac{\mathrm d H(a+s,b+cs)}{\mathrm ds}
=H_a(a+s,b+cs)+cH_b(a+s,b+cs).
$$

For $c>0$, nonnegative partial derivatives in both coordinates suffice, a stronger condition than monotonicity in this direction alone. The units of $c$ are change in $b$ per unit of $a$. Convert it whenever those units change. If $H$ is continuously differentiable along the segment, a nonnegative directional derivative throughout implies a nondecreasing function on the segment. For steps or path switches, compare both sides of the jump too. See [Gupta et al. (2020, §5)](https://proceedings.mlr.press/v119/gupta20b.html) on joint monotonicity.

### 7.3 Establish guarantees for trees and other piecewise models

Suppose a tree model is monotone in the specified direction for each constrained coordinate. Consider an admissible change that increases only coordinates with nondecreasing effects, decreases only coordinates with nonincreasing effects and leaves all others fixed. If the changes can occur one coordinate at a time within the domain of the guarantee, successive comparisons establish a nondecreasing score. This sufficient condition no longer applies if a coordinate moves in the opposite direction or an unconstrained derived column changes too.

**Correlated fields can reverse trends in grouped predictions.** An unconstrained $Z$ can convey information similar to $A$ even if it is not derived from $A$. A tree can split on $Z$, allowing higher $A$ to coincide frequently with lower predictions in the sample. Take $H(a,z)=a-2z$. For fixed $z$, the prediction strictly increases in $a$. Yet if $\mathbb E[Z\mid A=a]=a$, then $\mathbb E[H(A,Z)\mid A=a]=-a$. Falling group means and a positive conditional slope are compatible.

First test direction on valid pairs holding other raw quantities fixed. Then compare the conditional distribution of $Z$, grouped predictions and errors across sources or periods. If correlations may change, refit with and without $Z$ on identical partitions to assess error sensitivity. A reversed group trend alone establishes neither a violation of a coordinate constraint nor transfer of a causal effect to $Z$.

**Identify the quantity the library constrains.**

| Implementation | Available property | Remaining checks |
|---|---|---|
| [scikit-learn 1.7 histogram gradient boosting, §1.11.1.1.5](https://scikit-learn.org/1.7/modules/ensemble.html#monotonic-constraints) | For binary classification, monotonicity constrains the positive-class probability. | Check positive-class identity, numeric feature directions and actual output. This implementation supports neither monotonic constraints on nominal columns nor multiclass monotonicity. |
| [XGBoost 3.2 monotonic constraints](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/monotonic.html) | Specify increasing or decreasing direction by input feature. | With `hist` or `approx`, constraints may eliminate every candidate split at a node. Compare a larger `max_bin` and check predictive quality, tree depth and cost. |
| [LightGBM 4.6.0 linear_tree](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#linear_tree) | With linear leaves, monotonic constraints affect split selection. | They do not apply automatically when fitting the linear models in the leaves. Check slopes within leaves and jumps across leaves separately. |
| [CatBoost monotone_constraints](https://catboost.ai/docs/en/references/training-parameters/common#monotone_constraints) | The parameter documentation covers numeric features on the CPU. The scope here is single-output models with symmetric trees (`SymmetricTree`). | Assign directions by numeric column identity. Check feature combinations that depend on the column, output transformations and fallback. Recheck support and behavior after changing the device or growth policy. |

For implementation checks, use the relevant path in Chapter V for [scikit-learn §5.3](../boosting/histogram.md#53-verify-final-leaves-after-constrained-split-selection), [XGBoost §6.3](../boosting/xgboost.md#63-distinguish-excluded-cuts-from-violations-after-reestimation), [LightGBM §7.4](../boosting/lightgbm.md#74-check-categorical-partitions-permitted-paths-and-linear-leaves) or [CatBoost §8.3](../boosting/catboost.md#83-inspect-growth-combinations-and-constraints). For random forests, see [Chapter VI §5](../forests/output.md#5-verify-structural-constraints-on-actual-inputs-and-final-outputs). When the system transforms scores or switches predictors, check [§8.3](#83-check-the-operations-that-follow-a-constrained-score) and [Chapter XI §9.4](../predictions/replay.md#94-check-monotonicity-across-the-main-and-fallback-paths) on the final output.

For constant leaves, a derivative of zero almost everywhere inside the intervals cannot rule out downward jumps. Holding other coordinates fixed, a single tree changes value only at finitely many split boundaries in the coordinate of interest. Compare leaf values in order across all reachable intervals. If other coordinates can vary, cover all relevant regions they induce. Nondecreasing individual trees combined with nonnegative weights suffice for a nondecreasing ensemble. Even when one tree decreases, others may offset it. Judge the total output that the requirement actually constrains.

**When finite checks constitute proof.** For multilinear interpolation on a rectangular grid, fix an axis. The remaining coordinates within a cell determine nonnegative interpolation weights summing to 1. The slope along the axis is the weighted sum of the parallel edge slopes. Nonnegative endpoint differences along every adjacent edge in that direction and continuity at cell boundaries therefore establish monotonicity throughout the grid domain. The proof uses a specific interpolation structure. Running an arbitrary black box on the same vertices tests those points alone. See [Gupta et al. (2016, §4.1, Lemma 1)](https://jmlr.org/papers/v17/15-243.html).

The same paper (§10.2, Tables 3–4) reports a business entity matching experiment. Seven similarity measures among nine inputs required monotonicity. Active sampling biased most labeled examples toward difficult cases. A random split produced 8,000 training pairs and 4,000 test pairs. The lattice model selected by cross-validation achieved 81.9% test accuracy. Removing monotonicity constraints from that configuration yielded 81.4%. This ablation suggests a possible regularizing effect in that setting. It cannot establish the benefit of imposing those directions on other data. The two figures compare a selected model with an ablation, without separate retuning of both alternatives.

### 7.4 Check proportionality along every dependency on the reference

Suppose $H(Z,b)=b\,r(Z)$ is required with the other raw quantities $Z$ fixed. For positive $b$ in the permitted range, this is equivalent to

$$
\frac{H(Z,b_2)}{b_2}=\frac{H(Z,b_1)}{b_1}
\quad\text{for all comparable }b_1,b_2>0.
$$

If $H$ is positive and differentiable, this is also equivalent within each connected interval to a log elasticity $\partial\log H/\partial\log b=1$. On a disconnected domain, checking elasticity within each interval cannot show that the proportionality constants match across intervals. Compare ratios across intervals whenever the requirement extends to such pairs.

Suppose an input is the ratio $a/b$ computed from an independently variable raw quantity $a$ and the reference $b$. With a fixed log offset, the actual output is

$$
H(a,b)=b\exp\{\gamma a/b\}.
$$

Hold $a$ fixed. If $\gamma a\ne0$ and $b$ can vary, then $H/b=\exp\{\gamma a/b\}$ varies with $b$. Along the direction of change in $b$,

$$
\frac{\partial\log H}{\partial\log b}=1-\gamma a/b .
$$

When $\gamma a/b>1$, a small increase in $b$ at that point even decreases $H$. A test that changes only the offset and leaves the ratio column fixed would show perfect proportionality while missing the actual request path.

For exact proportionality, start with a free correction that uses only inputs invariant to $b$, or prove structurally that their combined effect remains invariant. Specify the requirement at zero separately if the reference can be zero. If proportionality includes zero and $r(Z)$ is finite, then $H(Z,0)=0$ is necessary. If the task permits a positive output when the reference is zero, revisit proportionality or narrow its domain.

> **Design review for a weekly batch duration forecast**
>
> Predict actual batch duration before work begins. The scheduling system supplies a positive reference duration $b$. A variant is a combination of product specification and process route. With equal weight per batch and evaluation by mean absolute error on batches starting in the next calendar month, the conditional median is a suitable target. At each weekly update, identify unseen variants relative to the training window for that model. The following check assumes an additional requirement. For fixed batch size, variant and other raw conditions, the predicted median must be proportional to $b$.
>
> Besides the reference duration, inspect planned output per labor hour, bins of reference duration and any corrector chosen using reference duration. When $2b$ is an admissible replacement for $b$, recompute all derived columns. The final median should also double. If the check fails, compare the corrector inputs, path and conversion results step by step. If the task treats the schedule only as an estimate subject to correction, exact doubling has no basis. Compare errors across reference ranges instead.
>
> Test only pairs for which both reference values are available and the proposed change is permissible. If the other fixed conditions uniquely determine the reference duration, clarify whether the comparison concerns a manual revision of the upstream estimate or a joint change in raw conditions such as batch size. Check unseen variants and late reference values separately. Never substitute a schedule completed after the request for the input available at the time.

## 8. Specify which variables may act together

### 8.1 Define the prohibited interaction

A requirement of “no interaction” has at least three possible meanings. One prohibits two fields from appearing together along a decision path so that the executable rules can be audited. Another requires the prediction increment from one field to be independent of the value of the other. A third excludes a field from prediction altogether, directly or indirectly. Each needs a different check.

Let $a,b$ be two raw variables, $w$ the remaining raw conditions held fixed and $F$ the output on the specified scale. For four feasible combinations, define the mixed difference

$$
\begin{aligned}
D_F={}&F(a_1,b_1,w)-F(a_0,b_1,w)\\
     &-F(a_1,b_0,w)+F(a_0,b_0,w).
\end{aligned}
$$

If the effect of moving $a$ from $a_0$ to $a_1$ must be invariant to $b$, require $D_F=0$. For fixed $w$ on a Cartesian product domain, suppose the condition holds for every such quadruple. Choose a fixed reference point $(a_0,b_0)$ and rearrange to obtain

$$
F(a,b,w)=F(a,b_0,w)+F(a_0,b,w)-F(a_0,b_0,w).
$$

On this domain, the function is the sum of one term involving only $(a,w)$ and another involving only $(b,w)$. If the valid combinations do not form the required rectangles, do not invent missing points. Zero differences on a few feasible quadruples cannot establish additivity across the domain.

**Fix the scale of the check.** For a log mean $\eta=u(a)+v(b)$, $D_\eta=0$. The original-scale mean is $\mu=\exp\{u(a)\}\exp\{v(b)\}$, so

$$
D_\mu=
\left[\exp\{u(a_1)\}-\exp\{u(a_0)\}\right]
\left[\exp\{v(b_1)\}-\exp\{v(b_0)\}\right].
$$

When both factors vary, the original-scale increment generally depends on the other variable. The relative multiplier stays constant. Requirements for equal absolute increases and equal proportional increases therefore call for different constraint scales.

To exclude a field from the computation, trace its use from the source through ratios, target statistics, encodings, references, path selection and output corrections. Removing the column of the same name closes only one direct route. Restrictions on correlated proxies, statistical independence or causal influence require separate criteria. Absence of a direct structural dependency cannot by itself establish these properties.

### 8.2 Apply restrictions on raw fields to tree paths

A regression tree with constant leaves returns a sum of leaf values multiplied by indicators for their respective path conditions. When each path condition uses only one permitted group of raw variables, its leaf term depends only on that group. A fixed weighted sum of such trees preserves this additive structure across groups. Check the delivered scale separately if the inverse link or path selection combines terms nonlinearly.

For every coordinate $z_j$, let $S_j$ be the set of raw fields needed to construct it. For each path, take the union of the $S_j$ for all coordinates it uses. Check whether a single allowed group contains the entire union. For linear leaves include the fields used within the leaf. Review external initial scores and baselines separately.

For example, let the permitted groups be $\{A,B\}$ and $\{B,C\}$. After a split on $B$, the next split can use $A$ or $C$. Once the path has used $A$, adding $C$ would produce $\{A,B,C\}$, which neither permitted group contains. Even a single column $A/C$ already depends on both $A$ and $C$. If the restriction concerns raw fields, resolve this column before assigning interaction groups.

**Distinguish path restrictions from restrictions on feature combinations.** Suppose the final input has five columns numbered 0 through 4. If the only listed groups are `[[0,1],[1,2]]`, ask separately whether unlisted columns 3 and 4 can appear together and whether overlapping groups may merge.

| Implementation | What the parameter constrains | Implication for path checks |
|---|---|---|
| [scikit-learn 1.7 histogram gradient boosting](https://scikit-learn.org/1.7/modules/ensemble.html#interaction-constraints) | `interaction_cst` puts all omitted features into an additional group. | Columns 3 and 4 may share a path. List `[3]` and `[4]` explicitly to restrict each to use alone. |
| [XGBoost 3.2 interaction constraints](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/feature_interaction_constraint.html#advanced-topic) | In the reported CPU implementation, any feature can split at the root. If a path uses several distinct features, one allowed group must contain them all. | An unlisted feature may recur on the same path. Explicitly add `[3,4]` to allow 3 and 4 together. |
| [CatBoost max_ctr_complexity](https://catboost.ai/docs/en/references/training-parameters/ctr#max_ctr_complexity) | Limits the feature count in a single combination for a categorical statistic. Such a combination contains at least one categorical feature and may include threshold tests on numeric features. | Even a limit of 1 permits successive tree splits on two fields. To restrict whole paths, inspect every split. |

In CatBoost, start with [InternalFeatureImportance](https://catboost.ai/docs/en/concepts/faq) to identify combinations in use, then reconstruct individual paths from the model. A split on a statistic combining category $A$ with the test $C>c$ already depends on both $A$ and $C$. If the implementation cannot ensure that one permitted group contains every dependency of a path, train a separate submodel on each permitted group and add their predictions with fixed weights on the constrained scale.

**Comparative check.** The reported check used all 32 combinations of five binary inputs once each. One round of squared-error boosting fit a single regression tree with maximum depth 3, learning rate 1 and random seed 0. In scikit-learn, `HistGradientBoostingRegressor` used `min_samples_leaf=1` with early stopping disabled. XGBoost used the CPU `hist` and `exact` methods separately with `base_score=0`, `reg_lambda=0` and `min_child_weight=1`. The table gives split columns from root to leaf for $j$ equal to 3 and 4 in turn.

| Response | Permitted groups | scikit-learn | Both XGBoost methods |
|---|---|---|---|
| $8x_3+4x_4$ | Unconstrained | $3\to4$ | $3\to4$ |
| $8x_3+4x_4$ | `[[0,1],[1,2]]` | $3\to4$ | 3 only |
| $8x_3+4x_4$ | Add `[3,4]` to the previous setting | $3\to4$ | $3\to4$ |
| $8x_0+4x_1+2x_j$ | Unconstrained | $0\to1\to j$ | $0\to1\to j$ |
| $8x_0+4x_1+2x_j$ | `[[0,1],[1,3,4]]` | $0\to1$ | $0\to1$ |
| $8x_0+4x_1+2x_j$ | Expand the first group to $[0,1,j]$ | $0\to1\to j$ | $0\to1\to j$ |

The last example in the XGBoost 3.2 branch tutorial says that 3 or 4 remains eligible after the path $0\to1$. The final three rows test that claim directly. The observed results agree with the [subsequent official correction](https://github.com/dmlc/xgboost/commit/de046377d2cc39cc3eef4a3813d4bf3df574ac09). Overlap does not permit arbitrary merging of groups along a path. That revision also covers the graphics processing unit (GPU) implementation. The CPU results cannot establish behavior on other devices or versions. If refitting changes category expansion or column order, rebuild groups by coordinate identity and recheck the saved trees.

Check the fitted paths in [Chapter V §5.4 for scikit-learn](../boosting/histogram.md#54-check-path-constraints-after-column-reordering), [§6.4 for XGBoost](../boosting/xgboost.md#64-preserve-input-identity-and-check-permissible-paths), [§7.4 for LightGBM](../boosting/lightgbm.md#74-check-categorical-partitions-permitted-paths-and-linear-leaves) or [§8.3 for CatBoost](../boosting/catboost.md#83-inspect-growth-combinations-and-constraints). For forests, use [Chapter VI §5.4](../forests/output.md#54-verify-path-restrictions-on-raw-fields). For restrictions on the delivered function, also trace the transformations in [§8.3](#83-check-the-operations-that-follow-a-constrained-score).

Permission to share a path does not imply a nonzero fitted interaction. Even when two variables share a path, contributions from different leaf terms or trees may cancel. For auditability of rules, inspect paths. For a requirement on functional effects, check differences on the specified scale. Interpreting individual main effects and interaction terms also requires a unique decomposition. See [Lengerich et al. (2020)](https://proceedings.mlr.press/v108/lengerich20a.html).

### 8.3 Check the operations that follow a constrained score

When several transformations yield a valid numeric range, select among them by the required property. The same postprocessing can preserve one property and break another.

| Subsequent operation | What it can preserve | What to check |
|---|---|---|
| Apply one fixed nondecreasing map to a scalar | Nondecreasing order | Plateaus remove strict increases. Nonlinearity generally changes additivity on the original scale. |
| Add the same constant to every request | Order and additive differences | Exact proportionality to a reference generally changes. |
| Multiply by a fixed positive constant | Order and existing direct proportionality | If the multiplier depends on the input, trace its variation again. |
| Clip to bounds or round monotonically on a fixed grid | Nondecreasing order | Increments, ratios and precision across saturation or rounding points |
| Calibrate by group or choose a model by state | Order may persist within a path. | Are mappings compatible where a comparable pair crosses a group boundary? |
| Normalize several scores to probabilities | Normalization can ensure the probability range and unit sum. | Other class scores may increase faster than the class score of interest. |

For the last case, let $p_k=\exp(s_k)/\sum_j\exp(s_j)$. Along a differentiable path in raw variable $a$,

$$
\frac{\mathrm d p_k}{\mathrm da}
=p_k\left(\frac{\mathrm ds_k}{\mathrm da}
-\sum_jp_j\frac{\mathrm ds_j}{\mathrm da}\right).
$$

A nonnegative derivative for $s_k$ alone cannot ensure a nondecreasing $p_k$. A sufficient condition is that all relevant differences $s_k-s_j$ be nondecreasing along that direction, since $p_k=1/\sum_j\exp(s_j-s_k)$. This expression also allows direct two-point comparisons for nonsmooth scores.

Specify both the constrained quantity and the relationships that postprocessing must preserve when passing the model to the delivery step. [Chapter XI §5.2](../predictions/calibration.md#52-choose-a-mapping-that-can-correct-the-observed-distortion) covers selecting and fitting probability calibration methods. During input review, if a required conversion conflicts with a hard constraint, redesign the score, the conversion or the permitted input domain.
