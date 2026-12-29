# Choose and fit a probability correction

Chapter XI · [§1–3](recover.md) · [§4](structure.md) · **§5–6** · [§7–8](actions.md) · [§9–10](replay.md)

Identify which probability is needed and the distortion to correct. Use §6 to check eligible scores and match maps to the predictors used at delivery.

[5. Decide whether to calibrate and which method to use](#5-decide-whether-to-calibrate-and-which-method-to-use) · [6. Fit predictors and calibrators together](#6-fit-predictors-and-calibrators-together)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0.

## 5. Decide whether to calibrate and which method to use

**Start with the probabilities the procedure delivers after known corrections.** For raw scores alone, retain the original ranking as a reference and fit an initial probability model from eligible scores. A decision threshold on a raw score can support an action while leaving the event probability unknown. Define the event, horizon, eligible population and information available for action. In §1's inspection procedure, use results from all eligible batches after the seven-day review period. Results observed only for batches sent to review cannot establish risk among automatically released batches.

### 5.1 Match the calibration requirement to the use

For binary outcome $Y$, let $P$ denote the delivered probability and $X$ the permitted predictors. Take expectations over the target population.

| Requirement | Population condition | Check |
|---|---|---|
| Mean calibration | $\mathbb E[P]=\mathbb E[Y]$ | Compare predicted and observed event totals with identical weights. Errors can cancel across ranges. |
| Weak calibration | In a population logistic recalibration of $Y$ on $\operatorname{logit} P$, the identifiable intercept and slope are zero and one, respectively. | Inspect overall level and spread under §7. A local curve can still depart from the diagonal. |
| Reliability given the reported probability, also called moderate calibration | $\mathbb E[Y\mid P]=P$ almost surely | Compare event frequencies with stated probabilities across the supported range, particularly near action boundaries. |
| Strong calibration given inputs | $P=\Pr(Y=1\mid X)$ almost surely for a fixed predictor using $X$ | Requires correct risk across input combinations. A reliability diagram alone cannot establish it. |

These terms follow [Van Calster et al. (2019, pp. 3–4)](https://doi.org/10.1186/s12916-019-1466-7). State the conditioning variables because terminology varies. A constant prediction of population prevalence meets the third condition but cannot rank requests. Under squared loss the optimal probability using only score $S$ is $m(S)=\mathbb E[Y\mid S]$. Iterated expectation gives $\mathbb E[Y\mid m(S)]=m(S)$. A function of $S$ alone cannot recover two different group risks at the same score. When these call for different actions, check group visibility and support before adding flexibility.

For mutually exclusive classes, let $\mathbf P$ denote the probability vector, $J$ the largest-probability class under a fixed tie rule and $C=P_J$ its confidence.

| Use | Reliability condition |
|---|---|
| Estimate top-class accuracy from confidence alone | $\Pr(Y=J\mid C)=C$ |
| Interpret confidence separately for each predicted class | $\Pr(Y=J\mid C,J)=C$ |
| Use one specified class probability at a time | $\Pr(Y=k\mid P_k)=P_k$ for each $k$ |
| Apply a general fixed cost matrix to the vector | $\Pr(Y=k\mid\mathbf P)=P_k$ for every $k$ suffices to estimate expected cost given the vector. |

The last condition implies the first three by conditioning again. If costs or eligibility depend on request attributes $Z$, check relevant frequencies given $(\mathbf P,Z)$ or validate policy costs directly. For fixed costs and actions based only on $\mathbf P$, one may restrict the assessment to those actions and compare expected with realized costs. Limit conclusions to decisions tested. See [Gupta and Ramdas (2022, §§2–3)](https://arxiv.org/abs/2107.08353), [Vaicenavicius et al. (2019, §3.1)](https://proceedings.mlr.press/v89/vaicenavicius19a.html) and [Zhao et al. (2021, Definition 2)](https://proceedings.neurips.cc/paper/2021/hash/bbc92a647199b832ec90d7cf57074e9e-Abstract.html).

### 5.2 Choose a mapping that can correct the observed distortion

Use $\sigma(t)=1/(1+\exp(-t))$ and $\operatorname{logit}p=\log[p/(1-p)]$ for $0<p<1$. Select the simplest set of mappings consistent with development evidence. Always include the identity for existing probabilities. For scores without probability semantics, compare fitted probabilities with a constant estimated from eligible observations and with the existing predictor's output on a comparable scale.

| Evidence and input | First comparison | When to adjust |
|---|---|---|
| Approximately constant log-odds shift | Add a fitted intercept to $\operatorname{logit}p$ with slope fixed at one. | Persistent opposite errors at the two ends suggest spread or shape errors. |
| Raw score $s$ oriented toward the positive class, or probabilities with incorrect spread | Fit $\sigma(a+bs)$ by binary log loss. For probabilities set $s=\operatorname{logit}p$ so $(a,b)=(0,1)$ is the identity. | In exact arithmetic a positive slope preserves strict order and a negative one reverses it. Check class identity, direction and coverage. A near-zero slope can indicate little discrimination. |
| Different distortions in the two tails | Compare beta calibration $\sigma(a+b\log p-c\log(1-p))$ with logistic recalibration. For $b,c\ge0$ it is nondecreasing. | The extra coefficient needs data at both ends. Setting $b=c$ recovers logistic recalibration on log odds. |
| Stable increasing relationship of irregular shape | Fit weighted isotonic regression on score–outcome pairs. | Prefer simpler maps for broad plateaus, unstable tail segments or excessive ties near thresholds. Investigate persistent reversals in the score or population. |
| A common confidence error across multiclass logits $\mathbf z$ | Minimize multiclass log loss for $\operatorname{softmax}(\mathbf z/T)$ with $T>0$, starting at $T=1$. Raising $T$ flattens probabilities. Lowering it concentrates mass on the largest logits. | A common temperature preserves class order and ties within a request. It cannot correct a class-specific bias. Check ordering across requests separately. |
| Persistent class-specific biases with sufficient support | Compare a regularized joint mapping such as Dirichlet calibration $\operatorname{softmax}(W\log\mathbf p+\mathbf b)$ on strictly positive probabilities. | Matrix size grows quadratically with class count. The leading class can change. Check confused pairs, rare classes, actions and gains over a single temperature. |

For Platt scaling, verify the score and target definitions. [Lin, Lin and Weng (2007, Equations 1–2)](https://doi.org/10.1007/s10994-007-5018-6) negate the sigmoid argument and smooth binary targets using class counts. Ordinary logistic regression on hard labels can give different parameters, especially under separation. Applying a sigmoid to an affine function of probability $p$ cannot represent the identity across the full probability range. [Kull, Silva Filho and Flach (2017, §3)](https://proceedings.mlr.press/v54/kull17a.html) derive beta calibration. For logarithmic mappings, obtain finite scores before probability saturation where possible. If endpoints are legitimate, specify their treatment or choose a mapping defined there. Clipping changes inputs and requires independent verification.

**Check isotonic regression by hand.** Sort by score, pool identical inputs and merge adjacent blocks whose weighted event rates violate nondecreasing order. Each merged block's weighted mean minimizes weighted squared loss within it. For strictly increasing scores and equally weighted outcomes $(0,1,0,1)$, expect $(0,0.5,0.5,1)$. Test a score between fitted points, both endpoints and one beyond each end. Fitting alone does not specify interpolation or extrapolation. Constant extrapolation can assign zero or one outside support. Plateaus introduce ties that can change ranking metrics on new data. Verify tie handling before adoption.

**Count events per calibrator.** The [scikit-learn 1.7 guide](https://scikit-learn.org/1.7/modules/generated/sklearn.calibration.CalibratedClassifierCV.html) warns of isotonic overfitting with far fewer than 1,000 calibration cases. Even 1,000 can be insufficient. For independent requests each with probability $10^{-4}$, the probability of zero events in 1,000 is $(1-10^{-4})^{1000}\approx0.905$. At least $\lceil\log(0.05)/\log(1-10^{-4})\rceil=29\,956$ are needed for a 95% chance of even one event. This does not support estimating a curve. Count separately by calibration fold and path where applicable. Check both outcomes near the action threshold before comparing simpler maps with isotonic regression on independent data. Direct `IsotonicRegression` returns `NaN` beyond the fitted range by default. The isotonic path in `CalibratedClassifierCV` uses the nearest fitted endpoint. Section 6.4 reproduces the difference.

### 5.3 Interpret comparisons under the reported conditions

- [Niculescu-Mizil and Caruana (2005, §5 and Figure 7)](https://icml.cc/Conferences/2005/proceedings/papers/079_GoodProbabilities_NiculescuMizilCaruana.pdf) varied calibration samples from 32 to 8,192 across eight binary problems. For small calibration sets, Platt scaling gave lower mean squared error than isotonic regression for all nine learners shown. Count events, nonevents and independent units near the intended threshold before transferring those learning curves.
- In Google's ad click system, [McMahan et al. (2013, §7)](https://research.google/pubs/ad-click-prediction-a-view-from-the-trenches/) reported less bias at both ends of the predicted click rate range with monotone piecewise linear correction than with power correction. Bidding affects observed outcomes. Recheck tail errors under the actual exposure policy.
- [Berta et al. (2026, CalArena preprint v3, Table 1, Figure 1 and §6.1)](https://arxiv.org/abs/2605.30188v3) compared mappings on saved predictions. Across 832 binary TabRepo experiments, the original predictor was competitive by mean pairwise win rate on Brier loss. A sigmoid applied directly to probabilities ranked lower. Win rates measure frequency of wins and cannot estimate cost savings per request.
- [Guo et al. (2017, Table 1)](https://proceedings.mlr.press/v70/guo17a.html) reported a drop in 15-bin confidence calibration error from 16.53% to 1.26% with temperature scaling for ResNet-110 on CIFAR-100. For conventional predictors, [Kull et al. (2019, §4.1 and Table 2)](https://proceedings.neurips.cc/paper/2019/hash/8ca01ea920679a0fe3728441494041b9-Abstract.html) completed 229 combinations in a nested comparison of 21 datasets from the University of California, Irvine and 11 classifiers. Ranking by increasing log loss gave mean ranks of 2.73 for $L_2$-regularized Dirichlet calibration and 5.66 for temperature scaling. These studies measure different properties. Compare mappings for the required probabilities and actual policy.

### 5.4 Check the inputs to calibration after replacing the predictor

Softmax is invariant to adding a common constant to all logits. For strictly positive $\mathbf p=\operatorname{softmax}(\mathbf z)$ with sufficient precision, normalize $p_k^{1/T}$ to recover temperature scaling. A mapping applied directly to raw class scores may depend on the discarded shift.

**Arithmetic check.** Add $\log 2$ to each component of $(0,0,\log 2)$. The last softmax probability remains $1/2$. Applying a separate sigmoid to each score and normalizing changes the last probability from $2/5$ to $3/8$. A threshold of $0.39$ then changes the action. A fixed mapping of the aligned softmax vector would receive identical inputs. Verify the source interface for each mapping. Reassess calibration after any normalization that can alter delivered probabilities.

## 6. Fit predictors and calibrators together

**For a selected, frozen predictor, prefer a separate calibration sample with enough recent observations excluded from development.** This measures the score actually used for delivery. If withholding the sample would substantially weaken the predictor, compare procedures that reuse development observations across training partitions. Decide which fitted objects will handle a request together before producing calibration scores.

### 6.1 Trace one calibration score to its sources

For each pair $(s_i,y_i)$, retain the request identifier, observation and label cutoffs, group, predictor version, upstream transformations, training partition, scoring interface, event definition, actual path and weight. Check a sample against the original records for every path and cutoff.

1. **Reconstruct availability.** Reconstruct raw inputs at each request's permitted read time. Use the training partition and label cutoff of the fit that produced the score. For a chronological comparison, that fit must have been possible by the prediction time. For an exact production replay, restore the versions then in use ([Chapter III §3.2](../inputs/availability.md#32-separate-historical-facts-fitted-state-and-inputs-derived-from-labels)). The event label must mature by the calibration cutoff. Count pending outcomes, unavailable scores and exclusions by group and path. If events arrive later than nonevents, restricting recent cohorts to complete reports can underestimate risk.
2. **Trace upstream label use.** A held-out label that affected proposals, exclusions or stopping still influences the selected configuration after refitting on other records. For strict exclusion, fix choices independently in advance or repeat them inside each eligible training partition. Include supervised encoding, pruning, internal predictions and split-dependent preprocessing. With seeds and partitions fixed, change only held-out labels. A score change establishes dependence. No change still requires a review of dependencies. [Varma and Simon (2006, Methods and Results)](https://doi.org/10.1186/1471-2105-7-91) demonstrate selection bias in classification error estimates. Trace the same dependencies in calibration inputs.
3. **Respect the sampling unit.** Keep each entity together for new-entity prediction. For chronological use, score at each origin with eligible history and actual label delays. Exclude origins with insufficient history from calibration and report the uncovered range. For repeated splits, decide in advance whether to combine the scores for a request first or divide its weight among occurrences. These choices fit different functions.
4. **Establish weight semantics.** For nonnegative weights $w$, differentiating weighted squared probability loss gives the unrestricted optimum $\mathbb E[wY\mid S=s]/\mathbb E[w\mid S=s]$ where the denominator is positive. Error costs can therefore change the estimated event rate. Apply the agreed inclusion correction once when selection probabilities are known. Weighting by the ratio of target to source input densities under covariate shift requires overlap and an unchanged outcome distribution conditional on inputs. Large ratios concentrate influence. See [Park et al. (2020, §§3–4)](https://proceedings.mlr.press/v108/park20b.html). If the mapping already estimates target frequencies, preserve its input semantics in production and omit further population correction.

Separate fitting the map, selecting its form, choosing a policy with estimated parameters and evaluating the entire procedure. Use eligible independent data or repeat every data-dependent step within the agreed outer validation design. Selecting a mapping on final evaluation requests converts them into development evidence for that choice. Use `ml-design-validation` for independent assessment and the decision to reselect a fitted threshold. Keep a threshold fixed by policy and check the resulting actions.

**Intervals or class sets.** Under split conformal prediction (§4.7), reserve a further calibration set before fitting and selecting the probability map. Complete the procedure on the remaining data, then compute scores and the rank once on the reserved cases. Keep release evaluation separate.

### 6.2 Specify which fitted objects handle each new request

Let $f_j(x)$ be the score from the predictor fitted without fold $j$, and $g_j$ the mapping fitted on that fold's eligible predictions. Align events before combining outputs.

| Procedure | Prediction for $x$ | Verify |
|---|---|---|
| Fixed predictor with holdout calibration | $g(f(x))$ | Exclude calibration outcomes from fitting and selecting $f$. Freeze it before using those labels. Recheck compatibility if a later refit includes the observations. |
| One predictor and calibrator per fold | $\sum_j v_j g_j(f_j(x))$ with nonnegative weights summing to one | Check support for each mapping. Save objects in pairs and measure the cost of calling them all. Validate the final average independently. |
| One mapping on pooled out-of-fold scores | $g(f_{\mathrm{refit}}(x))$ | Fit $g$ on eligible $f_j(x_i)$ for row $i$ in fold $j$. At prediction use the full refit's scores. Check scale and transfer. |

Check class counts in training and calibration separately. A missing training class can leave no score. A calibration fold with no positives for that class cannot estimate its risk curve alone. Verify class identities, proportions, weights and scores. Where grouping and timing permit, reduce the fold count, pool only comparable scores or obtain more data. Padding with a zero column restores shape while assigning an attainable event zero probability.

**Order of operations.** For scores $0.2,0.4$ on the same event and test mappings $g_1(p)=p$ and $g_2(p)=p^2$, averaging paired outputs yields $(0.2+0.16)/2=0.18$. Feeding the mean score into both mappings before averaging gives $(0.3+0.09)/2=0.195$. Only the latter passes a threshold of $0.19$. Neither represents a single mapping fitted on pooled out-of-fold scores. For that procedure replay the full refit and apply the mapping once.

Averaged probabilities need independent verification. Assume each binary forecast $P_j$ is exactly calibrated for the same event in the same population. With fixed weights as above, let $Q=\sum_j v_j P_j$. Then

$$
\mathbb E[Q(Y-Q)]
=\sum_j v_j\mathbb E[P_j^2]-\mathbb E[Q^2]
=\mathbb E\!\left[\sum_j v_j(P_j-Q)^2\right].
$$

The first equality uses $\mathbb E[P_jY]=\mathbb E[P_j^2]$. Exact calibration of $Q$ would make the left side zero. If two positively weighted forecasts differ with positive probability, the right side is strictly positive. Even these ideal inputs then lose calibration when averaged. See [Ranjan and Gneiting (2010)](https://doi.org/10.1111/j.1467-9868.2009.00726.x). Actual fold mappings rarely meet the assumptions exactly. Compare combination rules independently.

### 6.3 Verify transfer from partial fits

A pooled mapping describes the joint contribution of scores from several predictors. A full refit can change dispersion, tail resolution and conditional outcome frequencies. Record paired scores from eligible fold predictors and the full refit on independent requests eligible for both paths. Compare distributions by fold, group and path before pooling. In common score ranges, compare coverage and mature event rates with the calibration sample. On the same unused outcomes compare the full refit with and without correction. Matching score histograms cannot establish equal conditional risks.

For a random forest, only trees whose bootstrap sample excluded row $i$ contribute to its out-of-bag score. With $n$ independent uniform draws with replacement from $n$ rows, a tree omits that row with probability $(1-1/n)^n$, approaching $e^{-1}$. Across $B$ independent bootstrap samples the expected count is $B(1-1/n)^n$. Record actual counts, including zero. Mark the estimate missing for zero trees. Check resolution, endpoints, coverage and calibration by count. Row exclusion cannot rule out leakage through other observations of the same entity, future inputs or tuning on the excluded label.

[Shaker and Hüllermeier (2025, §7.4.2 and Table 8)](https://doi.org/10.1016/j.knosys.2025.114143) compared out-of-bag and holdout calibration on 30 datasets. For Platt scaling the former reduced Brier and log losses while the reported binned calibration error increased. Data use also differed. To check transfer, fix the deployed forest and compare mappings on its full scores. If the relationship fails to transfer, refit from eligible scores of the deployed predictor or remove the correction. Where calibrated results are mandatory, use the agreed fallback until evidence suffices.

**Check local corrections as well as calibration.** Use only eligible residuals ([Chapter VII §6.4](../neighbors/local.md#64-transfer-from-an-out-of-bag-subforest-to-the-full-forest)). If some are unavailable, recompute neighborhood weights and fallback. On independent requests, check both the correction and the resulting probability mapping when the full forest supplies the scores.

### 6.4 Verify the fitted objects before release

For each supported interface recover the score entering calibration, positive event, weights actually supplied to each fit and order of combination. Repeat after saving and reloading. [scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.calibration.CalibratedClassifierCV.html) uses `decision_function` where available and otherwise `predict_proba`. In ordinary cross-validation, `ensemble=True` retains fold pairs and averages calibrated probabilities. With `ensemble=False`, one mapping uses out-of-fold scores and one full refit serves requests.

**Calibrating a fitted predictor.** Import [`FrozenEstimator`](https://scikit-learn.org/1.7/modules/generated/sklearn.frozen.FrozenEstimator.html) from `sklearn.frozen`. Freeze the predictor including preprocessing, then fit `CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")` on independent calibration data. Version 1.6 deprecated `cv="prefit"`. In 1.7.1 `ensemble="auto"` selects `False` for a frozen estimator and `True` for an ordinary one. With the frozen object, internal splitting leaves the predictor unchanged and all calibration records contribute to one mapping. Check split feasibility and exclude records used for fitting, selection or early stopping. The number of retained pairs alone cannot distinguish a frozen fit from a full refit.

**Reported check outside the calibration range.** Direct [`IsotonicRegression`](https://scikit-learn.org/1.7/modules/generated/sklearn.isotonic.IsotonicRegression.html) defaults to `out_of_bounds="nan"`. Setting `"raise"` gives an error. The [isotonic path](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/calibration.py#L685-L691) in `CalibratedClassifierCV` sets `"clip"`, assigning the nearest fitted endpoint. All requests beyond an endpoint of zero or one inherit that extreme probability.

Fit `LogisticRegression()` as `base` on $(-4,-3,4,5)$ with labels $(0,0,1,1)$. On separate inputs $(0,1,2,3)$ with labels $(0,1,0,1)$, fit default isotonic regression on decision scores and `CalibratedClassifierCV(FrozenEstimator(base), method="isotonic", cv=2)` on original inputs. For $(-1,0,0.5,1.5,3,4)$, the former received decision scores and gave $(\mathrm{NaN},0,0.25,0.5,1,\mathrm{NaN})$. The latter gave probabilities for the positive class $(0,0,0.25,0.5,1,1)$. Two folds accommodated four calibration records. If the true label for the first request is 1, the unclipped log loss on the second path is infinite. Clipped loss in §9.3 conceals this. Count requests below and above each calibrator's limits and contradictions between endpoint probabilities and outcomes.

### 6.5 Reconstruct paired and pooled predictions

**Reported implementation check.** The two scikit-learn 1.7.1 calibration modes use identical rows, unequal weights and three stratified folds. Both apply sigmoid calibration to the `decision_function` of `LogisticRegression` with `solver="lbfgs"`. Compare the delivered probabilities at $x=0.25$. They verify delivered results with deliberately few events. They cannot assess calibration quality. For `classes_[1]`, the binary map transforms score $z$ as $\sigma(-(a z+b))$. The [fitting code](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/calibration.py#L368-L483) passes weights to both estimators in this example. A [fold helper](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/calibration.py#L621-L646) partitions them by role. Regardless of row weights, [prediction](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/calibration.py#L508-L518) gives equal weight to fitted pairs. [Sigmoid fitting](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/calibration.py#L835-L878) uses row weights in the loss and class weight totals for smoothing targets. Uniform rescaling can therefore change the mapping even at fixed scores.

With `ensemble=True`, fold probabilities $0.392308$, $0.675948$ and $0.636526$ averaged to $0.568261$. With `ensemble=False`, one map applied to the full refit gave $0.598558$. A threshold of $0.58$ yields different actions. Both reloaded predictions matched reconstruction at absolute tolerance $10^{-12}$ in the reported environment. For discrepancies, check class order, score extraction, coefficient signs and predictor–calibrator pairing first. Access to internal attributes depends on the version. Load only trusted files. Successful reconstruction leaves relative transfer performance open.
