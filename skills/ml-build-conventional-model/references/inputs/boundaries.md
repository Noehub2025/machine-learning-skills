# Handle extrapolation and verify guarantees

Chapter III · [§1–3](availability.md) · [§4–6](encoding.md) · [§7–8](constraints.md) · **§9–10**

Decide where to predict, reject or use a fallback. Check the transitions between paths as well as the rules on each path.

[9. Specify extrapolation and fallback behavior](#9-specify-extrapolation-and-fallback-behavior) · [10. Verify the input contract and structural constraints](#10-verify-the-input-contract-and-structural-constraints)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. The LightGBM and CatBoost notes use documentation.

## 9. Specify extrapolation and fallback behavior

### 9.1 Separate valid ranges, historical support and the domain of service

For a new request, determine separately whether the values meet the field definitions, whether enough similar observations exist in training and whether the system may respond under those conditions. The three domains often differ.

| Observation | Supported conclusion | What remains open |
|---|---|---|
| A value falls outside the valid field range. | An input error, unit change or change of definition is possible. | Whether the value indicates a new trend worth extrapolating |
| A value exceeds the training maximum. | This fit saw no larger value for that field. | Whether the population assigns any probability to that region |
| Every field lies within its historical range. | No univariate range check fired. | Whether this combination occurred or has nearby independent observations |
| A new combination violates a physical or operational identity. | Check joins, time alignment and derivation logic. | Model accuracy for such a combination |
| Few observations lie near a valid combination. | Local quality estimates are imprecise. | Whether the model will fail or simply adding trees will solve the problem |

An empty region in a finite training sample differs fundamentally from a region outside population support. More draws from the same distribution may supply evidence in the former. In the latter, the conditional relationship requires additional extrapolation assumptions. [Pfister and Bühlmann (2026, §3)](https://jmlr.org/papers/v27/24-0838.html) discuss how conditional means and quantiles may extend beyond support.

Suppose historical support is $[0,1]$ and $f(x)=x$ throughout that interval. For $x>1$, both $f(x)=1$ and $f(x)=x$ extend the known function continuously and monotonically. Proving monotonicity cannot determine the slope outside the domain. With a credible additional slope bound $L$ giving a Lipschitz condition from the boundary to the prediction point, one can write

$$
1\le f(x)\le 1+L(x-1),\qquad x>1.
$$

This assumes the boundary value 1 is known. If estimated, account for its uncertainty too. The range follows from structural assumptions and is distinct from a prediction interval for an individual future observation.

### 9.2 Choose a response based on how the model extrapolates

1. **Build credible proportionality, slope or saturation relationships into the structure.** Keep an analytic baseline for a known trend and fit only the correction. Specify whether the correction can continue growing far from the training range or must approach a constant. To recover the baseline factor in the tail, an additive residual or log multiplier should approach 0 and a direct multiplier should approach 1. For an unbounded baseline, a multiplier tending to 1 gives relative agreement. If absolute agreement is required, the product of the baseline and the multiplier's deviation from 1 must tend to 0. Establish that the baseline is valid in that domain.
2. **If only local predictions have support, define insufficient support.** Candidate criteria include neighborhood radius, key field overlap, comparable historical counts, valid sources and data age. Select thresholds using eligible independent results at historical extremes, on unseen combinations and in later periods. Report coverage and state what further extrapolation still assumes.
3. **If only the valid range is known and no extension rule is reliable, specify an acceptable output path.** Compare a conservative baseline, explicitly bounded clipping, another justified model and abstention. If every permitted path needs the same missing source, classify that state as unserviceable under the current design.

Describe how the representation affects extrapolation before passing the input to the model. The table assumes a fixed version and a single path.

| Representation and predictor | Typical behavior with other coordinates fixed | Easily overlooked changes |
|---|---|---|
| Linear score with identity link | Continues the linear slope | Logs, piecewise terms and interactions can change the slope in raw units. |
| Linear score with log link | A linear extension in score can become exponential growth in the mean. | Check units, upper bounds, extreme values and numeric overflow. |
| Finite sum of axis-aligned trees with constant leaves | Reaches a plateau beyond all relevant splits on that coordinate | Derived features, initial scores and external offsets may keep changing. Linear leaves violate the premise. |
| Linear combination of spline basis functions | Outside the boundary, the extension rule can hold values constant, follow a tangent, continue the last polynomial or repeat periodically. | Check endpoint knots, boundary conditions and extrapolation settings. A linear score tail need not remain linear after the inverse link. |
| Neighbor mean with nonnegative weights summing to 1 | Stays between the minimum and maximum responses of the neighbors used | A fixed neighbor count still finds distant points. Local linear estimates and an added baseline need not obey the same range. |
| Clipping inputs before any model | Values beyond the same bound become indistinguishable in that coordinate. | Other derived columns can retain magnitude, so the output need not saturate. |

**Specify spline boundary conditions and extrapolation separately.** In [SplineTransformer in scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.SplineTransformer.html), the default `constant` holds basis values at the boundary. The `linear` setting follows the boundary tangent, `continue` extends the outer polynomial, `periodic` repeats the cycle and `error` rejects out-of-range inputs. For linear tails, select explicit linear extension or a natural cubic spline basis that includes this convention, such as [R's splines::ns](https://stat.ethz.ch/R-manual/R-patched/library/splines/html/ns.html). Setting endpoint second derivatives to zero alone does not make the extended polynomial linear.

**Minimal check.** Interpolate $(0,0),(1,1),(2,0)$ with [CubicSpline in SciPy 1.15.2](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.interpolate.CubicSpline.html), `bc_type="natural"` and `extrapolate=True`. With $v=x-2\ge0$, continuing the last polynomial gives $f(2+v)=-1.5v+0.5v^3$. Despite $f''(2)=0$, the reported value was $f(3)=-1$. A tangent extension would give $-1.5$ and a constant extension 0. On each side, check the boundary, a nearby exterior point and the farthest permitted point. Inspect magnitude and direction after conversion back to the required scale.

See [scikit-learn 1.7 on decision trees](https://scikit-learn.org/1.7/modules/tree.html) for piecewise constant predictions. To compare extrapolation assumptions, narrow the training interval deliberately and evaluate on labeled observations beyond that interval. This can rule out a design that fails even at an observed edge. It cannot verify behavior farther away. If time, source and range change together, describe the comparison as testing that entire change in operating conditions.

### 9.3 Combining two compliant paths can violate the requirement

With other conditions fixed, suppose the system uses $H_1$ for $a<c$ and $H_2$ for $a\ge c$. If each branch is nondecreasing and both sides have feasible inputs, monotonicity over the whole interval including all cross-boundary pairs also requires

$$
\sup_{a<c} H_1(a)\le\inf_{a\ge c} H_2(a).
$$

When every cross-boundary pair must be comparable, this condition and monotonicity within each branch are jointly necessary and sufficient. A nondecreasing function permits an upward jump. For continuity, both one-sided limits must equal the value at the switch. If $H_1(a)=a$ and $H_2(a)=a-1$, each branch strictly increases but the combined function jumps downward at the switch. First check units and reference definitions for both paths. Then consider a common boundary value, a constrained transition or a different switching condition.

Smooth weighting also requires verification. For $H=\omega H_1+(1-\omega)H_2$ with $0\le\omega(a)\le1$, on a differentiable interval,

$$
H'=\omega H_1'+(1-\omega)H_2'+\omega'(H_1-H_2).
$$

Even if the first two terms are nonnegative, the third can make the combined function decrease. Constant weights preserve monotonicity in a common direction. With input-dependent weights, verify the third term or check the composite function directly.

For switches triggered by a timeout, source outage or new category, first determine whether a cross-state comparison is defined. With no reference value, one usually cannot test monotonicity in the reference. Units, permissible output range and constraints on other observable variables remain testable. If the main and failure paths must agree, specify comparable conditions and allowable deviations.

Reproduce path selection under conditions actually observable at request time. Use all eligible requests as the denominator and report the shares served normally, served by fallback and left unanswered. Assess quality separately for main and fallback predictions. Unanswered requests have no ordinary prediction error. Include a prespecified abstention cost or count them as hard violations when every request requires an answer. If waiting for the main path consumes most of the deadline, a fast fallback in isolation can still finish too late. Switching cannot restore availability if both paths depend on the failed source.

## 10. Verify the input contract and structural constraints

### 10.1 Design tests that locate the first discrepancy

Select a small set of records that trigger different behaviors. Retain the raw state, eligible versions, expected representation, model output and delivered value. Derive expectations from independent calculations, explicit source records or proven properties. A test and production system that share the same faulty transformation can agree while hiding an error. See [Breck et al. (2017)](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) on testing and monitoring production systems.

Choose the checks relevant to the actual dependencies. For implementation-specific behavior, record library versions, input containers, device or execution mode, fitted state and loading procedure. Repeat the checks at least once through the final delivery interface.

| Check | Change | Expected relationship or criterion | Investigate first if it fails |
|---|---|---|---|
| Field role | Vary only positive exposure with other raw inputs fixed. | If strict proportionality is required, the total changes in proportion and the unit rate stays fixed. | Double multiplication, missing offset, denominators and freely estimated effects |
| Historical read | Insert a retroactive correction after the original read time. | Raw and derived values and availability for the same historical request stay fixed. | Version selection, event corrections, caches and window endpoints |
| Historical rate and cold start | Construct cases with zero opportunities, one opportunity and incomplete labels for a cohort. | The denominator counts only eligible opportunities. Zero opportunities trigger the agreed fallback. Missing history remains distinct from no events. | Observation period, label arrival, prior source and historical coverage |
| Isolation of supervision | Freeze partitions and change only held-out labels. | Mappings and upstream fits that may not use these labels stay unchanged. | Priors, selection, binning, upstream model choice and stopping |
| Distinct states | Supply explicit zero, absent entry, missing, inapplicable and parsing failure in turn. | Each distinction the contract requires survives to the step that needs it. | Serialization, conversion to sparse format, missing sentinels and defaults |
| New category | Supply a reference level, rare level, unknown level and missing field. | Encoding and routing follow the contract. Existing output classes retain their identities. | Dropped columns, category mapping, rare groups and merging with missingness |
| Coordinate order | Permute columns or dictionary codes and restore identities as specified. | Restored scores agree within tolerance. Reject incompatible inputs if restoration is impossible. | Positional indices, field names, splits and constraint vectors |
| Precision | Supply nearby values on either side of a critical threshold and the threshold itself. | The actual comparison type still distinguishes the required states. | Rounding, precision loss, binning and endpoint rules |
| Cycles and splines | Hold other inputs fixed, compare phases a period apart and query both sides of boundary knots. | Periodic components repeat within tolerance. Splines extend or reject as specified outside the domain. | Time zone, first and last knots, extrapolation settings and conversion of outputs |
| Mixed versions | Freeze requests and downstream components, then replace one encoding component. | The combination meets compatibility criteria or the system blocks it before use. | Preprocessing, coordinate meanings, index and downstream thresholds |
| Structural property | Change the raw variable and recompute all dependencies. | Differences, ratios or four-point differences on the specified scale meet the requirement. | Derived dependencies, scale of effect, within-leaf effects and inverse link |
| Path interactions | Expand each composite tree feature to its raw dependencies and inspect every path. | One specified group covers the union of fields on each path. | Unlisted fields, overlapping groups, combined category statistics and variables within leaves |
| Fallback and recovery | Trigger missingness, timeout, boundary switches and recovery. | Each available path and every required comparison across paths comply. | Shared failure sources, waiting budget, output conversion and jumps at switches |

For example, if fields are identified by name, restoring the old order after a column permutation may be correct. If the protocol transmits by position and column identities cannot be verified, reject mismatches. Continuing silently moves an input error into downstream diagnosis.

### 10.2 Distinguish mathematical guarantees, implementation checks and empirical tests

**Frame hard requirements as a search for counterexamples.** For the nondecreasing requirement in §7, define the supremum of the signed decrease

$$
V^\star=\sup_{(u,v)\in\mathcal P}\left[H(u)-H(v)\right].
$$

Take a nonempty comparison set $\mathcal P$. If decreases of at most $\varepsilon\ge0$ are permitted, require $V^\star\le\varepsilon$. Exact nondecrease uses $\varepsilon=0$. Numerical solver tolerance and permissible degradation in the task are separate parameters. Inadequate solver precision cannot justify relaxing a task constraint.

Given reliable bounds $L\le V^\star\le U$, use the following criteria.

| Evidence | Conclusion | Next step |
|---|---|---|
| A feasible input pair shows a decrease greater than $\varepsilon$, or a reliable lower bound satisfies $L>\varepsilon$. | The design violates the requirement. | Save or recover a counterexample, reproduce it on the final serving path and locate the first discrepancy. |
| A structural proof covers the required domain, or valid verification yields $U\le\varepsilon$. | The requirement holds under the proof's assumptions. | Check that export, precision, postprocessing and the actual version satisfy the assumptions. |
| Only finite sampling has passed, or $L\le\varepsilon<U$. | The evidence cannot establish the requirement over the full domain. | Strengthen structural restrictions, refine verification or select a design with a proof of compliance. |

For a tree ensemble, represent two inputs and their path conditions jointly. Ask whether any feasible pair reverses the required output order. [Devos, Meert and Davis (2021, §5.1)](https://doi.org/10.1137/1.9781611976700.51) describe this formulation for verifying ensemble monotonicity. Their [subsequent work (2021)](https://proceedings.mlr.press/v139/devos21a.html) discusses upper and lower bounds while search is still in progress. Solving only over model coordinates verifies a property of those coordinates. To verify raw requests, include the permissible input relationships, feature transformations, path switches and relevant output processing in the proof or establish separately that each step preserves the property.

On a finite domain, enumerate all permissible pairs if feasible. If checking only representatives of bins, prove that all relevant inputs in each bin yield equivalent results, including boundaries and missing branches. State any gaps when a verifier times out, encounters numerical uncertainty or cannot represent a necessary step.

### 10.3 Evaluate preferences alongside predictive quality

When monotonicity is a preference, specify how to generate comparable pairs first. Sampling starting points from actual requests and constructing endpoints with permitted increments measures a different violation frequency from sampling uniformly over the entire input domain. Test critical boundaries separately and report those results apart from results representative of production traffic.

For pair $i$, let $d_i=H(u_i)-H(v_i)$ with prespecified weights $w_i\ge0$ and $\sum_iw_i>0$. Compute both

$$
\widehat p_{\mathrm{viol}}
=\frac{\sum_i w_i\mathbf 1\{d_i>\varepsilon\}}{\sum_iw_i},
\qquad
\widehat m_{\mathrm{excess}}
=\frac{\sum_i w_i\max(d_i-\varepsilon,0)}{\sum_iw_i}.
$$

The first quantity is the violation rate. The second is the mean excess over tolerance across all pairs, in output units. For the mean excess conditional on a violation, use the total weight of violating pairs as the denominator. This conditional mean is undefined if no violation carries positive weight. Also report the largest observed violation, the number of independent requests involved and high-cost subgroups. When several pairs come from the same entity or request, estimate uncertainty by independent source or appropriate time block.

**Arithmetic check.** For four equally weighted pairs with $d_i$ equal to $-2,0,1,3$ and $\varepsilon=0$, the violation rate is $2/4$, the mean excess per pair is $(1+3)/4=1$ and the mean excess among violations is $(1+3)/2=2$. Keep the pair generation rule, weights and denominator consistent across designs.

Average effect curves help identify regions to inspect. They cannot exclude an effect in the opposite direction for a subgroup. Replacing one column at a time among strongly correlated inputs can also produce combinations far outside empirical support. See [Apley and Zhu (2020)](https://doi.org/10.1111/rssb.12377). Constructed valid pairs can test a prediction relationship. Without actual outcomes, their prediction differences cannot measure accuracy or establish real intervention effects.

For selection, compare feasible procedures on the same information sources, outcome definition and evaluation requests. Allow each its own suitable settings. Compare delivered quality, violations and operating costs. An unconstrained candidate that violates a hard requirement can help estimate the cost of compliance but cannot qualify for delivery. If the choice depends on how the constraint changes predictions, also hold unrelated settings fixed and trace the affected paths ([Chapter I §7.3](../selection/comparison.md#73-match-the-comparison-to-the-question)).

### 10.4 When to deliver and when to redesign

Complete a field record for every important input. For each hard constraint, give its domain and supporting evidence. This example shows the detail needed for positive exposure.

| Item | Example for expected count given exposure |
|---|---|
| Request and field | Each request supplies planned exposure duration $e$ in hours from the plan active at request time. Do not substitute actual duration observed later. |
| Target and role | Predict expected count conditional on planned duration. Assume strict proportionality with other conditions fixed. Use a log link and supply positive $e$ or $\log e$ as the interface specifies. |
| Permitted dependencies | The rate model uses raw conditions invariant to planned duration. Check ratios, bins, upstream scores and routing rules individually. |
| Boundaries | Specify the valid positive duration range. Apply approved rules separately to zero duration, absent plans, expired plans and revisions. |
| Verification | Vary duration within the permitted range and recompute derived quantities. Check the unit rate and final count. Repeat after an equivalent unit conversion and after reloading the model. |
| Reassessment triggers | Planned duration changes to actual duration, a new derived field uses duration, units or interfaces change, an upstream version or output clipping rule changes, or independent results undermine the proportionality assumption. |

Proportionality here is an explicit design assumption. Reconsider it if planned duration changes the mix of work or execution conditions. If the task requires the actual count given the plan, including deviations in execution, test against the corresponding conditional outcome. Planned duration cannot simply stand in for known realized exposure.

**Before fitting, resolve these questions.**

1. Can every required field be obtained at the specified time, with the right identity and units? If a field becomes available only afterward, change the input, target or prediction time.
2. Do essential distinctions survive the actual interfaces to reach the steps that use them? If states have merged, repair the representation or path first.
3. Does every hard constraint cover the raw variables, permissible changes, output scale and required fallback conditions? Mark guarantees without structural support as unverified.
4. Which new versions admit exact conversion and which require rebuilding or refitting? Matching dimension alone cannot justify reuse of the old state.
5. Which conclusions depend on historical support, collection conditions or a particular implementation? When those conditions change, start reassessment with the affected fields, fitted components and outputs.

Once the input contract is clear, configure linear and generalized linear models in [Chapter IV](../linear/fit.md), gradient-boosted trees in [Chapter V](../boosting/updates.md), random forests in [Chapter VI](../forests/fit.md), neighbor-based predictions in [Chapter VII](../neighbors/reference.md) or specialized models in [Chapter VIII](../specialized/selection.md). [Chapter X §11.1](../fitting/release.md#111-start-at-the-first-dependency-that-changes) determines which fitted states can be reused. [Chapter XI §9.1](../predictions/replay.md#91-replay-the-same-requests-through-each-stage) checks the actual delivery procedure. If the observed discrepancy remains unexplained, use [Chapter XII §1.3](../diagnosis/triage.md#13-find-the-first-comparison-by-symptom) to investigate from the earliest point where results diverge.
