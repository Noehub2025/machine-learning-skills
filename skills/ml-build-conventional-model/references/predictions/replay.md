# Check prediction paths and reconsider a correction

Chapter XI · [§1–3](recover.md) · [§4](structure.md) · [§5–6](calibration.md) · [§7–8](actions.md) · **§9–10**

Trace a request to its final action. After refitting, isolate the effects of a changed predictor, mapping or policy before deciding what to reuse.

[9. Verify the entire procedure from the original request to the final action](#9-verify-the-entire-procedure-from-the-original-request-to-the-final-action) · [10. Reassess corrections after a change to the model or its use](#10-reassess-corrections-after-a-change-to-the-model-or-its-use)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0.

Total variation (TV).

## 9. Verify the entire procedure from the original request to the final action

### 9.1 Replay the same requests through each stage

Keep a small set of requests with answers that can be checked by hand. Include failures that averages could conceal. Draw a second set from production traffic under a specified sampling plan to estimate the fraction affected. Include abstentions, invalid inputs and fallback in both sets.

Fix the raw fields and their versions, availability times, reference values, fitted state, candidate identifiers, number of rounds and action rule. Change one component at a time to isolate a cause. For release decisions, also replay combinations that can occur in production.

| Stage | Requests to include | Acceptance criterion |
|---|---|---|
| Inputs and routing | Missing fields, explicit zeros, unstored sparse entries, late reference values, reordered columns, known and new categories | The values and interpretation of missingness match the specification. Unsupported inputs follow a permitted fallback. |
| Model scores | A split point and its two adjacent representable values, nonzero offsets, fewer selected rounds than stored | Verify the actual branches or neighbors, raw scores and column identities at the specified precision. |
| Reconstruction and calibration | Extreme log odds, ties after isotonic regression, a common shift in all class scores, rare classes, permuted class columns | Units are correct, the calibrator receives the intended input, the probability vector is valid and no transformation runs twice. |
| Final response | Rounding midpoints, transitions between paths, failed fallback, too few eligible items | The serialized result still satisfies equalities, bounds, order and coverage requirements. |
| Action | Equal expected costs, exact decision thresholds, the last request assigned a review slot and the first denied one | An independent calculation reproduces eligibility, expected costs, decisions, reasons and displaced actions. |

[Amazon SageMaker shadow testing](https://docs.aws.amazon.com/sagemaker/latest/dg/model-validation.html) illustrates how to pair live requests. Send a fraction of requests to both versions and record both responses. Only the original response reaches the caller. Isolate the shadow version from side effects such as charges, approvals or reservation of capacity. This comparison detects score changes, execution failures and different proposed actions. It cannot reveal outcomes under actions never taken. Measure end-to-end latency and resource use separately at the intended load, including preprocessing, serialization and fallback traffic.

If an interface hides intermediate values, narrow the discrepancy to the interval between the last verified agreement and the first verified difference. When an auditable decision path is required, verify that path even if the final value agrees.

### 9.2 Determine when a numerical difference can change the action

A common test for finite reference and candidate values $r$ and $v$ is

$$
|v-r|\le \epsilon_{\rm abs}+\epsilon_{\rm rel}|r|.
$$

Set absolute and relative tolerances by output column in advance. Near zero, bound absolute error in physical or probability units. Farther from zero, account for magnitude with the relative term. Measure variation across repeated runs of the same implementation, then assess whether the allowed error is small enough for the intended use. Specify separate rules for infinities, missing values and invalid outputs. The tolerances in earlier checks apply only to those checks.

**One threshold.** If the absolute error is provably at most $\delta$ and the reference score is strictly more than $\delta$ from threshold $t$, the candidate remains on the same side. Compare actual actions inside the boundary band. A probability change of $10^{-7}$ can cross a threshold while passing a numerical check with tolerance $10^{-6}$.

**Several actions.** For a fixed cost matrix, let $a$ be the original choice and $b$ another eligible action. For true class $j$, write $D_j=C_{bj}-C_{aj}$. Replacing a valid probability vector $p$ with $p'$ changes the expected cost difference by at most

$$
\left|\sum_j D_j(p'_j-p_j)\right|
\le \left(\max_j D_j-\min_j D_j\right)
\frac12\sum_j|p'_j-p_j|.
$$

Let $c$ be the midpoint between the maximum and minimum $D_j$. If the two probability sums agree exactly, subtracting $c$ from every $D_j$ leaves the left side unchanged. The remaining coefficients have absolute values at most half the range. If row sums may differ, add $|c|\,|\sum_j(p'_j-p_j)|$ to the bound or recalculate with the normalized vectors the action rule uses.

With fixed costs and feasible actions, $a$ remains uniquely optimal if its original advantage over **each** alternative strictly exceeds the corresponding bound. Replay the actual selection procedure for ties, changes in eligibility or shared capacity.

**Arithmetic check before scoring.** At a split $x\le0.5$, the input $x=0.5+2^{-26}$ goes right in double precision (binary64). In single precision (binary32), the next value above 0.5 is $2^{-24}$ away. Rounding to nearest gives 0.5 and sends the input left. Now hold precision fixed, change the predicate to $x<0.5$ and check equality again. Use `nextafter` with the data type the runtime receives. Adding or subtracting a small decimal constant can leave the machine value unchanged. See [Goldberg (1991)](https://doi.org/10.1145/103162.103163) on rounding.

**When the path must be explainable**, reconstruct each branch and the resulting leaf from the actual input and missing-value rules. Check the logged path independently. Node identifiers may change across formats, so compare predicates and their truth values. Suppose a missing value should go left. The left leaf gives $(4/5,1/5)$ and the right gives $(2/3,1/3)$ in class order $(0,1)$. Both choose class 0 at equal misclassification costs. Only the right leaf triggers action at a class 1 threshold of 0.30. If scoring reached the left leaf but the log says right, repair the audit record. If the exported scorer actually went right, both probability and action are wrong. Suspend uses that depend on a verified path until the check passes.

### 9.3 Validate probabilities before computing loss

For mutually exclusive and exhaustive classes, check class identities, finiteness and membership of each component in $[0,1]$, then verify $|\sum_j p_j-1|\le\epsilon_{\rm sum}$. For a small double-precision calculation, $\epsilon_{\rm sum}=10^{-12}$ can be a starting tolerance if the operation count and conditioning permit it. Specify whether normalization may correct small residuals. It cannot repair a zero sum. For events that may co-occur, check each probability and any relations among the events. Their sum need not be one.

Let the class order be $(A,B)$ and the true class be $A$. The first component is zero in both rows.

| Response | Interpretation | Required treatment |
|---|---|---|
| $(0,1)$ | Valid distribution with zero probability for the true class. Unclipped log loss is positive infinity. | Retain the request and locate the first zero. With positive evaluation weight, the mean loss is infinite too. |
| $(0,0)$ | Invalid distribution | Record delivery failure or use a justified fallback. Silently substituting a uniform distribution would conceal the failure. |

Inspect log scores, normalization, changes in precision, clipping and serialization. A paired difference is undefined if both losses are infinite. An invalid response also precludes ordinary subtraction. Report counts, the denominator for comparable requests and the effect of failure handling on the overall result.

For finite class scores $z$ and softmax probabilities, let $m=\max_j z_j$. Compute log loss for class $y$ as $(m-z_y)+\log\sum_j\exp(z_j-m)$. Evaluate the difference in parentheses first. With two equal scores of $10^{20}$, adding $\log 2$ to the maximum before subtracting the true-class score can erase the entire loss in double precision. A finite loss from raw scores can coexist with a delivered probability that has underflowed to zero. Identify which output was evaluated.

If reporting alone floors the true-class probability of valid rows at $10^{-6}$, the reported loss for $(0,1)$ is $6\log 10\approx13.81551$. The delivered probability and action are unchanged. If the service floors every component and renormalizes, it has changed the prediction. Verify probabilities and actions again.

**Reported check of indistinguishable loss values.** In scikit-learn 1.7.1, take 0 as the true class. `log_loss` [rejects components outside the unit interval](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/metrics/_classification.py#L193-L201). It warns about row sums substantially different from one but can still return finite values. It [clips each component](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/metrics/_classification.py#L3240-L3251) to $[\varepsilon,1-\varepsilon]$ using the machine epsilon of the input floating-point type, without subsequent row normalization. `normalize=True` controls averaging versus summation of sample losses.

| Input | float32 | float64 | Row sum warning | Delivery assessment |
|---|---:|---:|---|---|
| $(0,1)$ | 15.942385 | 36.043653 | No | Valid. Report the zero true-class probability and unclipped loss separately. |
| $(0,0)$ | 15.942385 | 36.043653 | Yes | Invalid. The finite loss does not establish a valid prediction. |
| $(0.8,0.8)$ | 0.223144 | 0.223144 | Yes | Invalid. The function scores 0.8 in the true-class column directly. |

Monitoring only the metric conflates the first two rows and may reward the third. Independently check class labels, dimensions, finiteness, lower and upper bounds and [row sums](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/metrics/_classification.py#L254-L262) before calling the metric. Record invalid rows and their treatment. Tests can also treat `UserWarning` as a failure.

### 9.4 Check monotonicity across the main and fallback paths

Specify the original variable, other raw inputs held fixed, permitted domain, order relation and final scale. Recompute dependent features whenever the variable changes. A nondecreasing scalar map preserves weak order. Clipping and flat segments in isotonic regression can break strict order. Even if one class's calibration function increases with its score, normalization can reduce that class's probability when other components also change.

For proportionality, check the ratio as in §3. Capping $2b$ at 10 yields an increasing segment followed by a plateau. The ratio to $b$ changes above 5.

Suppose the main path returns $x$ until $x\ge1$, when another path returns $x-0.2$. Both paths increase separately. The full procedure maps $0.99,1$ to $0.99,0.80$, a drop of $0.19$. Changing the upper path to $x+0.2$ gives a nondecreasing function with a jump. If continuity is required, check both one-sided limits and the boundary value.

For the mixture $f=w f_1+(1-w)f_2$ in [Chapter III §9.3](../inputs/boundaries.md#93-combining-two-compliant-paths-can-violate-the-requirement), repeat the calculation with fixed weights. If $w\in[0,1]$ is constant and both paths are nondecreasing, so is their mixture. With differentiable functions and input-dependent weights, the derivative includes the extra term $w'(f_1-f_2)$, which can make it negative. Check derivatives within smooth intervals and transitions separately. For discrete inputs, compare ordered pairs and enumerate small finite domains where feasible. Hard requirements need evidence covering the permitted domain and all reachable paths. For a preference, report the frequency and magnitude of violations, affected groups and tradeoffs in predictive quality and coverage.

### 9.5 Check neighbor identities, distances and weights separately

Fix the participating records. Specify distance units separately for radius filtering and weighting. With faiss-cpu 1.10.0, `IndexFlatL2(1)` returns 1 and 4 for a query at 0 and single-precision reference points 1 and 2. This matches [Faiss squared Euclidean distances](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances). For radius 1.5, compare against $2.25$ and keep only the first point.

Remove the radius limit and keep both neighbors. Inverse Euclidean distance weighting requires taking square roots first, giving normalized weights $(2/3,1/3)$. Direct reciprocals of the returned values give $(4/5,1/5)$. Define separate handling for exact matches, zero usable weight and insufficient support. Check requests exactly on, just inside and just outside the radius in the actual comparison units.

Now let membership change. As in [Chapter VII §8.3](../neighbors/search.md#83-transferred-weight-controls-error-in-a-bounded-mean), align normalized weights $w_i,v_i$ over the union of old and new record identifiers. Assign zero to absent records. For the set $J$ actually retrieved by the candidate, the original weight mass omitted and total variation distance are

$$
M=\sum_{i\notin J}w_i,\qquad D_{\mathrm{TV}}=\tfrac12\sum_i|w_i-v_i|.
$$

Check cumulative weight and effective support too. With labels fixed, the sum of positive weight changes equals $D_{\mathrm{TV}}$. For probabilities obtained by summing weights within each class, any one probability can change by at most $D_{\mathrm{TV}}$. A difference between two probabilities can change by at most $2D_{\mathrm{TV}}$. Redistribution across shared records can change an action even with $M=0$.

To isolate distance error, retain the candidate identifiers and recompute with original vectors, the same algorithm and normalization. If membership also agrees and all other stages are unchanged, $D_{\mathrm{TV}}$ should return to zero within tolerance. Compare actual fallback decisions separately. For a minimum of four usable neighbors, check three, four and five after applying all eligibility rules.

### 9.6 Measure probability changes with the same five neighbors

Use the visible subset and fallback boundary from [Chapter VII §9.2](../neighbors/refresh.md#92-construct-a-reproducible-visible-set-and-partitioned-search) and [§9.4](../neighbors/refresh.md#94-fallback-changes-the-value-of-additional-search). That comparison measures retrieval error. Here the question is when a change in weights reaches the predicted probabilities. Select 450 queries by stratified sampling from the [scikit-learn digits data](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_digits.html) in the order returned by the splitter. Sort the remaining 1,347 rows by original index and sample 1,077 without replacement to form the visible subset. The index omits 270 otherwise eligible records in both conditions. Estimate the eight-bit scalar quantization (SQ8) range on the visible subset alone. Encode and decode only reference vectors. Keep queries fixed. Use exhaustive search in both conditions to exclude missed partitions. Compute all squared distances in double precision, break ties by ascending original row index and weight the five nearest neighbors by inverse Euclidean distance. Disable fallback initially.

The reported faiss-cpu 1.10.0 check retained 2,245 of 2,250 neighbor identities across queries. Mean omitted mass was 0.002020 and mean total variation was 0.002357. A probability change means an absolute difference above $10^{-12}$ in at least one class. Multiclass Brier loss sums over classes and averages over queries.

| Query group | Queries | Probability changed | Top class changed | Original Brier loss | Brier loss after SQ8 |
|---|---:|---:|---:|---:|---:|
| Same five identifiers in any order | 445 | 32 | 0 | 0.031256 | 0.031259 |
| At least one identifier changed | 5 | 1 | 0 | Approximately 0 | 0.014760 |
| All queries | 450 | 33 | 0 | 0.030909 | 0.031076 |

For all 445 queries with unchanged membership, $M=0$. Mean $D_{\mathrm{TV}}$ was 0.000339 and its minimum was about 0.0000418. For 413 queries all five neighbors belonged to one class. Its probability remains one under any normalized allocation. Of the rest, 26 involved two classes and six involved three. These were exactly the 32 queries with changes above tolerance. More generally, redistributing weight within a class leaves probabilities unchanged if each class total stays fixed. Recomputing with original vectors and identifiers selected after quantization restored all 445 distributions within absolute tolerance $10^{-12}$. If differences persist here, check units, ties and weighting before increasing search breadth.

With fallback triggered by a fifth squared distance strictly above 715, both paths selected the same 68 requests. The table gives local losses with fallback disabled. To evaluate delivery with fallback, substitute the actual fallback outputs for those 68 requests.

**Check whether quantization can change actions on different inputs.** Use `np.random.default_rng(7)` to generate 1,000 eight-dimensional standard normal reference vectors followed by 500 queries. Convert both arrays to single precision. In each set, a positive first coordinate defines the positive class. Use `IndexFlatL2(8)` and `IndexScalarQuantizer(8, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2)` trained on the same reference set. Add records in identical order and retrieve five neighbors from each index. Convert the returned squared distances to double precision, take reciprocal square roots and normalize. All distances were positive in this check. Predict 1 only for a positive-class probability strictly above 0.5. Keep fallback disabled.

| Query group | Count | Exact binary Brier loss | Quantized binary Brier loss | Changed actions |
|---|---:|---:|---:|---:|
| Same five identifiers | 455 | 0.084088 | 0.084127 | 0 |
| Changed membership | 45 | 0.078690 | 0.072582 | 2 |
| All queries | 500 | 0.083602 | 0.083088 | 2 |

Among the 455 unchanged sets, omitted mass was zero, mean total variation was $0.001730$ and the largest probability change was $0.003480$. Both indexes had error rate 0.104 across 500 queries. One change corrected an error and one introduced an error. Compare losses by query. The synthetic result cannot establish a general benefit from compression.

**Trace differences after reload to the action.** See [Chapter VII §7.4](../neighbors/search.md#74-control-graph-construction-and-query-search-separately) and [Chapter X §10.2](../fitting/release.md#102-after-reloading-check-everything-from-search-settings-to-final-actions). In hnswlib 0.8.0, [binary loading](https://github.com/nmslib/hnswlib/blob/v0.8.0/hnswlib/hnswalg.h#L789-L800) sets `ef_` to 10. [Search breadth](https://github.com/nmslib/hnswlib/blob/v0.8.0/hnswlib/hnswalg.h#L1304-L1314) is the larger of this value and $k$. [Restoration from pickle](https://github.com/nmslib/hnswlib/blob/v0.8.0/python_bindings/bindings.cpp#L537-L551) follows separate logic. Compare the same requests before reload, after reload and after restoring the original search parameters. Trace neighbors, weights, fallback, probabilities and actions.

## 10. Reassess corrections after a change to the model or its use

### 10.1 Identify what changed

Specify the input a correction consumes, its target population and event, and the range over which the evidence supports it. Reconstruct the scoring state as in §2. Check the final interface as in §9. An obsolete reference value or a change in feature mapping can appear as a probability bias. Hold requests and predictor fixed. Restore only the previous feature mapping in one replay and only the previous reference values in another. If either removes the discrepancy, repair that stage before evaluation. Otherwise compare event frequencies at the same score and check whether the score now pools requests that need different actions.

| Change | What to hold fixed and compare | Decision still required |
|---|---|---|
| Error costs, eligible actions or review capacity | Keep the event and probabilities fixed. Recompute all affected actions and identify displaced requests. | If old costs entered weights, labels or sampling, can the required probability still be recovered? |
| New feature value, reordered classes or additional target class | Apply the original encoding to new values. Align reordered columns by class. Redefine the event space for a new target class. | A verified unknown-category rule may suffice for new inputs. A new target class can change fitting, normalization, calibration and the cost matrix. |
| New fit, score representation or training population | Align raw scores and existing corrections. Account for the sampling design of each fit. | Can the new procedure reproduce the inputs required by the old mapping? Do conditional event frequencies still apply? |
| Reference values, encoder, retrieval or fallback | Compare actual routing and predictions within each path. Recheck availability times, exclusions and units. | Are updated or restored components compatible? |
| Candidate population, hierarchy nodes or horizon | Reconstruct exposure, event definitions, jointly observed outcomes and past errors at the corresponding cutoffs. | Assess calibration separately for established and newly eligible candidates. Repeat the reconciliation comparison in §4 for affected forecasts. |

**Rolling back only the query encoder** creates a third combination even if both the old and new encoder–index pairs passed verification. Equal dimensions and successful loading do not ensure that old query coordinates are comparable with the new index. If a verified conversion exists, check distances, identifiers, eligibility and downstream decisions after conversion. Otherwise restore the compatible encoder and index together, including dependent caches and corrections. Retain components that can operate independently.

### 10.2 Determine whether poorer overall calibration calls for separate fits

Let $R$ denote the path actually taken, $P$ the delivered probability, $B$ a fixed probability bin and $Y$ the event indicator. Define the signed gap as observed frequency minus mean predicted probability. Conditioning on the path gives

$$
G_B=E[Y-P\mid P\in B]
=\sum_r \Pr(R=r\mid P\in B)\,E[Y-P\mid R=r,P\in B].
$$

Use **path shares within this bin** and the agreed evaluation weights. Suppose both paths report 0.5 and their event rates remain at 0.4 and 0.6. Equal shares give zero pooled error. With shares of 0.8 and 0.2, the event rate falls to 0.44 and the gap becomes $-0.06$. The two existing biases previously canceled. Calibration within specified subgroups imposes a stronger requirement than pooled calibration. See [Hébert-Johnson et al. (2018, §2)](https://proceedings.mlr.press/v80/hebert-johnson18a.html).

This comparison involves populations of different composition. Merely relabeling paths on identical requests with unchanged outcomes and probabilities leaves the pooled frequency unchanged. To evaluate changes to search budgets, support requirements or fallback rules, record both assignments for each request. Where both paths can legitimately run, retain their scores, calibrator inputs and actions. Recheck bin membership and within-bin frequency after rerouting.

| Original → proposed path | Separate check |
|---|---|
| Main → main | Change only the scorer, then only the calibrator relative to the original. Locate the first change in distances, eligible records, score scale or mapping. |
| Fallback → fallback | Check the fallback's reference version, eligibility, support and probability reliability. |
| Main → fallback | Identify the support or capacity limit. Compare fallback with the previous response, including any new abstentions. |
| Fallback → main | Check whether newly covered requests fall within the main path's calibration range. Compare its results with the former fallback on these requests alone. |

For each transition report counts of requests, mature labels, events and unavailable alternative scores, together with score ranges, actions and identifiable paired costs. Aggregate by delivered path and overall, including path shares. When both paths can run, first hold their predictions fixed and vary routing alone. Then fix routing and change the mapping. Keep request-level pairs because bin membership can change. A request with no eligible neighbors has no local estimate to compare.

**If risks differ at the same score**, first rule out differences in label maturity and sampling. Check that the gap recurs on new data over comparable score ranges. For a group or path $g$ known and permitted at decision time, proceed in the following order. See [de Jong et al. (2021)](https://doi.org/10.1002/sim.8981) on model updating across groups and applicability to new populations.

1. **The base model can be retrained.** If the score discards usable information within groups, include group membership and justified interactions, refit and generate fresh scores for calibration. A path selected from this prediction cannot serve as an input to the same scoring step.
2. **The base model is fixed and groups differ mainly in intercept.** For $0<p<1$, try $\sigma(a+b\operatorname{logit}p+\gamma_g)$ with a common slope, $\sum_g\gamma_g=0$ and penalty $\lambda\sum_g\gamma_g^2$ on total log loss. This shrinks groups with little evidence toward the common map. Select the penalty on development data. Observations at $p=0.5$ alone cannot identify the slope. With $b=1$, $a=0$ and offsets $-\log(1.5)$ and $\log(1.5)$, the map reproduces 0.4 and 0.6 exactly. Its behavior elsewhere remains unverified.
3. **Stable group differences remain with a common slope.** Try group-by-score interactions first. Fit separate curves only if their shapes differ and each group has enough events and nonevents on both sides of critical thresholds. Choose the form on development data. On the same independent requests compare original probabilities, a common map, group offsets and separate maps. Check probability loss and action costs by group. Recompute shared allocations because cross-group ranks can change.

For $p=0$ or $1$, trace the origin of the endpoint as in §9.3. Fit on finite raw logits directly when available. Use a common mapping for sparse or new groups only with independent support for its transfer. Otherwise restrict use, collect mature labels or activate a verified fallback. A smaller pooled gap alone cannot identify which path needs a new calibrator.

### 10.3 Change the model with calibration fixed, then the calibrator with the model fixed

Let $s_0,s_1$ be the old and new scores, $g_0,g_1$ the original and proposed maps and $d$ the action rule. Compare jointly eligible requests in this order.

1. **Reproduce the original procedure.** Check $g_0(s_0)$ and $d(g_0(s_0))$. List requests the original procedure could not handle.
2. **Change scores alone.** Compare $s_0$ and $s_1$ on a common scale. If definitions are compatible, compare $g_0(s_1)$ with $g_0(s_0)$. Examine scores outside the supported range, mass at the endpoints, threshold crossings and changes in predicted cost. Document incompatibility and omit that combination if necessary.
3. **Change the mapping alone.** Fix $s_1$ and compare the old map where applicable, $g_1$ fitted on eligible data and any base output with a probability interpretation. Raw scores require a justified conversion before comparing probability losses.
4. **Evaluate the complete procedure.** With independent mature labels, assess reliability, probability loss, realized cost, critical groups and resource limits. For thresholds learned from data, apply the selection and assessment rules in §6.1. Treat a policy with reselected thresholds as a separate candidate. Requests already used to make these choices can support replay. Obtain independent evidence for acceptance.

### 10.4 Trace changes in review decisions from 113 to 136 rounds

[Chapter X §7.3](../fitting/refit.md#73-measured-check-separating-round-count-from-training-data) varies the training set and number of rounds separately. Here use only the two conditions with all 1,347 development records. Keep the 64 raw pixel columns, stratified split with seed 42 and XGBoost 3.2.0 settings. Fit 136 rounds in the order returned by the splitter and evaluate two prefixes of that model. Use the specified counts without reselecting them on these requests.

Apply the same temperature map $p_j^{1/T}/\sum_k p_k^{1/T}$ to both versions. At $T=1$ it preserves the original distribution up to normalization. Use $T=1.25$ as a fixed sensitivity check chosen independently of the 450 labels. Suppose an incorrect automatic action costs 1, review corrects every error and capacity is unlimited. At review cost $c$, refer a request if its maximum probability is strictly below $1-c$. At equality, decide automatically.

| Temperature | Rounds | Mean log loss | Multiclass Brier loss | Errors if all automatic | Reviews at $c=0.20$ | Mean predicted cost | Mean realized cost |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 113 | 0.146704 | 0.063989 | 16 | 39 | 0.028582 | 0.028444 |
| 1 | 136 | 0.145557 | 0.063105 | 16 | 39 | 0.027837 | 0.028444 |
| 1.25 | 113 | 0.156828 | 0.066405 | 16 | 50 | 0.042304 | 0.028889 |
| 1.25 | 136 | 0.154768 | 0.065464 | 16 | 50 | 0.041018 | 0.028889 |

At $T=1$ the reported losses and error counts match both rows in [Chapter X §7.3](../fitting/refit.md#73-measured-check-separating-round-count-from-training-data). At each fixed temperature, changing the prefix left all top classes unchanged. No action changed at $c=0.20$ even in a request-level comparison. Checking only that cost would miss changes under other conditions.

| Temperature | Cost per review | Reviews at 113 | Reviews at 136 | Changed actions | Realized total at 113 | Realized total at 136 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.10 | 50 | 50 | 0 | 8.00 | 8.00 |
| 1 | 0.05 | 66 | 65 | 3 | 5.30 | 5.25 |
| 1 | 0.01 | 131 | 130 | 3 | 2.31 | 2.30 |
| 1.25 | 0.10 | 70 | 67 | 3 | 9.00 | 8.70 |
| 1.25 | 0.05 | 101 | 96 | 5 | 7.05 | 6.80 |
| 1.25 | 0.01 | 242 | 231 | 11 | 2.42 | 2.31 |

Inspect the requests that change action. Even with unchanged class predictions, a small movement in maximum probability can cross a decision boundary. In this comparison the same change of rounds had different effects at different temperatures and review costs.

The tables show how to isolate the effect of a score change at fixed costs and mappings. Repeated inspection of these evaluation requests throughout the series precludes using them as independent evidence to select a production temperature, choose review costs or establish transfer of a calibrator. To retain an old calibrator, obtain independent scores from the new model and mature outcomes for the intended population.

### 10.5 Test whether refitting the map reduces action costs

A separate binary experiment compares a fitted original map, a refitted map and uncalibrated probabilities. The 113- and 136-round prefixes again come from one training run, here on different data from §10.4. This comparison isolates prefix and map changes. It does not simulate early stopping or a refit on additional training data.

Use 3,000 independent observations with the three standard normal inputs and conditional risk in [Chapter XII §9.3](../diagnosis/change.md#93-measured-check-can-one-calibrator-comparison-determine-future-refit-policy). Draw binary outcomes at that risk. Use `binary:logistic` with exact splits, depth 2, `eta=0.04` and one thread. Use seed 7 for the draws and the model. Use the first 1,200 to train boosted trees, the next 800 to fit a calibrator for each prefix and the last 1,000 for paired evaluation. Fit logistic regression with a quadratic penalty, `C=1` and `solver="lbfgs"` on raw scores with unsmoothed binary labels. Class 1 means failure to meet specifications. Action $-1$ sends a case for review. Perfect review has unlimited capacity and costs 0.20 per request. An incorrect automatic decision costs 1. Break cost ties in favor of automation. To isolate the effects of rounds, mapping and initialization, set `base_score=0.5` explicitly. Then remove only that setting, retrain on the same split and fit new maps for both prefixes of the second run. Both runs use XGBoost 3.2.0.

**Initial probability fixed at 0.5.** Compare two prefixes of a single fit. Count changed actions relative to the first row, with review and the two automatic decisions as three distinct actions.

| Rounds and calibration | Binary Brier loss | Reviews | Actions changed from first row | Mean predicted cost | Mean realized cost |
|---|---:|---:|---:|---:|---:|
| 113, original map | 0.184600 | 729 | 0 | 0.18787 | 0.1728 |
| 136, original map | 0.184229 | 707 | 24 | 0.18543 | 0.1734 |
| 136, refitted map | 0.184461 | 740 | 13 | 0.18758 | 0.1760 |
| 136, inverse logit alone | 0.183894 | 702 | 27 | 0.18403 | 0.1754 |

Predicted cost is the sample mean of $\min(p,1-p,0.2)$. With the old map retained, all 24 requests that changed action kept their top class. On evaluation row 37 (zero-based), probability fell from $0.805517$ to $0.797305$, triggering review. Another 12 requests changed top class but required review both times. The last row has the lowest Brier loss. The first has the lowest realized cost.

**Check support near the decision boundaries.** Report the event count and sample size on both sides of a threshold. In the highest bin (0.8 to 1), the observed event rate exceeded the mean prediction by about 0.0745 on 135 requests. Confirm a suspected local error on fresh outcomes before targeting that region.

**Use the contrast that isolates the decision.** Conditional on the fitted procedures, evaluation requests in this example are independent. Let $\Delta_i$ be the realized cost for the later procedure minus that for the earlier one on request $i$. The paired standard error is $\operatorname{sd}(\Delta_i)/\sqrt{1000}$. Changing rounds alone from the first to the second row yields a mean difference of $+0.00060$ with standard error $0.00199$. To decide whether to refit the map, compare the second and third rows at 136 rounds. This changes 33 actions. Subtracting the two counts of changes relative to the first row, 24 and 13, cannot recover this number.

**Repeat the full comparison after changing only the initialization setting.** Without an explicit `base_score`, the saved configuration gives an initial probability of about 0.493333, the training event rate. Compare mappings within each run. Report refitted minus retained cost. Both Brier losses and realized costs are means per request.

| Initial probability | Retained Brier | Refitted Brier | Retained cost | Refitted cost | Cost difference | Paired standard error | Actions changed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed at 0.5 | 0.184229 | 0.184461 | 0.1734 | 0.1760 | +0.0026 | 0.00193 | 33 |
| Estimated | 0.183307 | 0.183499 | 0.1726 | 0.1722 | −0.0004 | 0.00152 | 13 |

Both refits slightly increased Brier loss, but the realized cost difference changed sign. With fixed initialization, changing rounds alone moved row 37 across 0.8. With estimated initialization, the probability moved from 0.804392 to 0.801941, leaving both decisions automatic. **To replay the decision, retain the actual initial value, each calibrator's corresponding fit and individual actions** along with round counts and tree settings. The two comparisons reuse the same evaluation requests. Both absolute cost differences are below twice their paired standard errors. The direction of the expected change in future cost remains uncertain. These standard errors also exclude variation from resampling training and calibration data.

### 10.6 Identify conclusions that require mature labels

**Predictions affect which labels become observable.** In [LinkedIn's account of ad click prediction](https://www.linkedin.com/blog/engineering/machine-learning/challenges-and-practical-lessons-from-building-a-deep-learning-b), the former ranker influenced which ads were shown and therefore logged. A new model changes the exposure population. The team first deployed it on a small traffic share and fitted calibration on the resulting impressions. The strength of this evidence depends on exposure opportunities and traffic allocation. Computing a shadow score for an unshown ad cannot reveal whether a user would have clicked it.

**The input population can change under a fixed rule.** [Ovadia et al. (2019, §4.1, Figure 1)](https://papers.nips.cc/paper/2019/file/8558cb408c1d76621371888657d2eb1d-Paper.pdf) studied LeNet on MNIST, a handwritten digit dataset derived from the US National Institute of Standards and Technology collection. With larger rotations or horizontal translations, temperature scaling fitted on validation data did not preserve probability quality. For a conventional model, check the new population directly. Inspect both the fraction of requests in each score bin and event frequencies within bins. Consider reweighting only when the required assumptions, including stability of the relevant conditional distribution and sufficient overlap, have support.

**Some outcomes are still pending.** Record the event window and reporting cutoff separately. A recent request with no recorded event may have no event yet or an event still unreported. [Chapelle (2014, §§2–3)](https://doi.org/10.1145/2623330.2623634) modeled elapsed time after an ad click and conversion delay. Delay corrections require evidence for the assumed reporting mechanism. Start with mature cohorts of equal follow-up and check for residual selective reporting. Before maturity, verify reconstruction of scores, coverage, numerical agreement and proposed actions. Defer conclusions about reliability, realized benefit and policy choice that depend on missing outcomes.

### 10.7 Decide when to conclude the review

| Decision | Minimum evidence | Action |
|---|---|---|
| Retain the calibrator | Input and output meanings remain compatible. Independent outcomes support the old map on new scores and critical groups within specified tolerances. | Identify compatible predictors, paths and versions and changes that trigger reassessment. |
| Refit | A consequential probability bias recurs. Eligible labels support fitting. Independent evaluation favors the candidate over simpler alternatives and confirms compliance with the limits. | Record predictor, mapping, event order, action rule, data roles and evaluation cohort together. |
| Remove an optional correction | Base probabilities meet requirements and independent evidence shows harm from the correction, or the old mapping is incompatible and the base probabilities have separate support. | Recheck thresholds, structural constraints and final outputs. Where probabilities are required, raw scores alone remain insufficient. |
| Defer or restrict delivery | Required calibration, valid output or a necessary path lacks support. | Retain a supported version, activate verified fallback or suspend the affected output. Identify missing evidence and the next opportunity to check. |
| Investigate upstream | Available mappings cannot recover the distinctions required, or a discrepancy precedes scoring. | Identify the earliest unexplained difference and the next comparison that can distinguish plausible causes. |

For evaluation row 37 in §10.5 with initial probability 0.5, the input and first 113 trees were identical. The additional 23 rounds changed the score. The same mapping moved the probability below 0.8, so referral followed the rule. This explains the change in action. Its value still requires independent evaluation in the intended population.

When referring an unresolved discrepancy to [Chapter XII §1.3](../diagnosis/triage.md#13-find-the-first-comparison-by-symptom), keep the request identifier, fitted version, cutoff, expected and observed values by stage, actual path, action, label eligibility and loss contribution. Record the last agreement, any comparison still impossible and the explanation the next observation could rule out. Include data and policy versions for replay. If the identity of the fit is uncertain, first recover the selected state in [Chapter X §1.4](../fitting/selection.md#14-keep-a-traceable-record-of-each-independent-fit). If the next decision requires new labels, an operating rule or information absent from the score, obtain that evidence before changing the predictor.
