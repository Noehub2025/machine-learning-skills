# Assess out-of-bag evidence and set forest size

Chapter VI · [§1–2](fit.md) · [§3](weights.md) · [§4–5](output.md) · [§6](quantiles.md) · **§7–8** · [§9–10](delivery.md)

Check which observations and entities each tree excluded. Use §8 to determine whether more trees reduce relevant error or only variation between runs.

[7. What can out-of-bag predictions evaluate?](#7-what-can-out-of-bag-predictions-evaluate) · [8. Choose the number of trees from shared errors, stability, and prediction cost](#8-choose-the-number-of-trees-from-shared-errors-stability-and-prediction-cost)

Reported checks used scikit-learn 1.7.1, with separate 1.9.0 and XGBoost 3.2.0 comparisons where stated.

Random forest (RF). Extremely randomized trees (ET). Central processing unit (CPU).

## 7. What can out-of-bag predictions evaluate?

For each training record, identify the trees whose samples excluded it. Check whether those trees still used its label to generate its prediction. Then check whether the evaluation reflects the prediction task at deployment. These checks determine which trees count, whether their aggregate qualifies as an out-of-sample prediction, and which population the error estimate represents.

### 7.1 Recover each record's out-of-bag prediction from the sample indices

In the notation of §3, record $i$ occurs $M_{it}$ times in the draw sequence for tree $t$. Define

$$
\mathcal O_i=\{t:M_{it}=0\},\qquad K_i=\#\mathcal O_i.
$$

[Breiman (2001, §3.1)](https://doi.org/10.1023/A:1010933404324) counts votes for a record only from trees whose samples excluded it. To apply this principle to an equally weighted forest, let $s_t(x_i)$ denote a tree's regression output or probability vector in the common class order. The out-of-bag (OOB) prediction is

$$
\widehat s_i^{\mathrm{OOB}}
=\frac{1}{K_i}\sum_{t\in\mathcal O_i}s_t(x_i),\qquad K_i>0.
$$

Aggregate as you would for the delivered prediction, then compute the loss for that row. Averaging OOB errors across individual trees reverses these steps and can also change the relative contributions of rows. For the conditional distribution in §6, restrict the trees and renormalize the response weights. If all training records populate leaves after the tree is grown, record $i$ may still contribute to its own quantile estimate. Exclude it from the leaf estimation sample as well and check the fallback for empty leaves.

A record drawn once with zero fitting weight is still in the bag. When every tree uses all rows, random features or thresholds alone produce no OOB records. Both forest families in scikit-learn 1.7.1 [reject `oob_score=True` when `bootstrap=False`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L442-L448). ET uses this sampling scheme by default. To retain full-sample trees, use a holdout set or cross-validation. Enabling sampling with replacement changes the procedure under comparison.

### 7.2 Estimate how many trees are available and which rows the score covers

Given the training data and sampling rule, suppose each tree makes $m$ independent draws with replacement, each selecting row $i$ with probability $p_i$. The probability of excluding it from one tree is $q_i=(1-p_i)^m$. Across $B$ trees, $\mathbb E[K_i]=Bq_i$. This expectation requires only a common marginal exclusion probability across trees. If trees also draw independently of one another,

$$
K_i\sim\operatorname{Binomial}(B,q_i),\qquad
\Pr(K_i=0)=(1-q_i)^B.
$$

With $n$ uniform draws from $n$ rows with replacement, $q_i$ approaches $e^{-1}$ as $n$ increases. For a simple random sample of $m$ rows without replacement, $q_i=1-m/n$. Compute probabilities by group when sampling entire groups, and within strata when drawing fixed quotas. With weighted sampling, the rows drawn most frequently have the fewest OOB predictions in expectation. Weights used only for fitting cannot be normalized to obtain $p_i$.

**Reported implementation check. One expected tree still leaves about a 30% chance of no coverage.** With $B=4,m=2,p_i=1/2$, we have $q_i=1/4$ and $\mathbb E[K_i]=1$, yet $\Pr(K_i=0)=(3/4)^4=81/256$. A separate sampling simulation using NumPy's `np.random.default_rng(0).choice(3, size=(4, 2), p=[.5, .25, .25])` yielded $(1,0),(0,0),(2,2),(1,1)$ for the four trees. In index order $0,1,2$, expected counts were $(1,2.25,2.25)$ and observed counts were $(2,2,3)$. By the union bound, $\sum_{i\in A}(1-q_i)^B$ bounds the probability that at least one row in a specified set $A$ lacks coverage, without assuming independence across rows. If any row in the set has $q_i=0$, adding trees cannot yield full coverage.

**Which denominator to use.** Let $C=\{i:K_i>0\}$ and let $a_i\ge0$ be the evaluation weights for the target population. Report row coverage $\#C/n$ and weight coverage $\sum_{i\in C}a_i/\sum_i a_i$ when total weight is positive. For a loss additive across rows, also report

$$
\widehat R_C=
\frac{\sum_{i\in C}a_i\,\ell(y_i,\widehat s_i^{\mathrm{OOB}})}
     {\sum_{i\in C}a_i}.
$$

A zero denominator leaves the score undefined. For binary classification, evaluating the area under the receiver operating characteristic curve (AUC) requires forming positive–negative pairs within the eligible rows. If pair weights are products of the two row weights, the denominator is the product of the total covered positive and negative weights. Ranking cannot be evaluated if either total is zero.

For each weight band, class, and entity group, report total rows, the count and weight of uncovered rows, expected and observed mean tree counts, and a lower quantile of observed counts. If you require a minimum number of trees, recompute coverage and denominators on that set. $K_i$ measures the number of trees in an aggregate. Weighting losses by it changes the evaluation population. When comparing forest sizes, pair the predictions on rows covered by both, then report rows excluded on each side. If important groups remain absent, evaluate the full forests on an independent set. The common subset alone cannot establish population performance.

**Reported implementation check. Stratifying by weight after an upgrade.** For 100 rows, both the single feature and the response took integer values from 0 through 99. Weights were 1 on the first 60 rows, 4 on the next 30, and 10 on the last 10, totaling 280. The check fitted `RandomForestRegressor(n_estimators=64, bootstrap=True, max_samples=None, random_state=0, n_jobs=1)` with these values as `sample_weight` and reconstructed $K_i$ from each tree's sampled indices. Each tree made 100 draws, with $p_i=1/100$ in 1.7.1 and $p_i=w_i/280$ in 1.9.0. Lower quantiles weight rows equally within each group. The last two columns give 1.7.1 first and 1.9.0 second.

| Observation weight | Rows | 1.7.1 mean, expected and observed | 1.9.0 mean, expected and observed | 10th percentiles | Uncovered rows |
|---|---:|---|---|---|---|
| 1 | 60 | 23.43, 23.05 | 44.75, 44.23 | 17, 39 | 0, 0 |
| 4 | 30 | 23.43, 23.83 | 15.18, 15.00 | 19, 11 | 0, 0 |
| 10 | 10 | 23.43, 24.00 | 1.69, 1.60 | 18, 0 | 0, 2 |

With $w_i$ also used for evaluation, coverage was complete in 1.7.1. In 1.9.0, row coverage was $98/100$ and weight coverage $260/280$. In the highest-weight group, the theoretical probability that a given row had no coverage was about 0.181. Observed counts ranged from 0 to 3. Even setting the two uncovered rows aside, very few trees contributed to each of the other eight predictions. Base the decision on independent held-out requests from this group scored by the full forest.

**Reconstruct exclusions whenever the sampler changes.** The calculations above depend on each tree's exclusion probabilities and, for the binomial law, independence across trees. Check each implementation separately.

| Training procedure | How to identify the OOB set |
|---|---|
| ranger 0.17.0, ordinary classification | Look for zero counts by original row in `inbag.counts`. The [built-in OOB classification error](https://github.com/cran/ranger/blob/0.17.0/src/ForestClassification.cpp#L153-L186) uses votes, assigns `NaN` to predictions for uncovered rows, and omits them from the misclassification denominator. The zeros in §7.3 are specific to another implementation. |
| XGBoost 3.2.0, CPU `hist`, `sampling_method="uniform"` | [Resample for each tree](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/updater_quantile_hist.cc#L654-L675) with a [Bernoulli inclusion trial](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/hist/sampler.cc#L153-L168) per row. A retention rate $r$ gives exclusion probability $1-r$. The sample size is random and rows cannot repeat. A leaf path alone does not establish inclusion. |
| LightGBM 4.6.0, ordinary `bagging` without separate positive and negative sampling rates | [Each row can enter at most once](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/bagging.hpp#L230-L246) per draw of the subset. With `bagging_freq` greater than 1, [several iterations share the same subset](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/bagging.hpp#L30-L36). These iterations cannot count as independent opportunities for coverage. Column sampling alone produces no OOB rows. |

**Use original row indices for two-stage sampling.** In the version of `BalancedRandomForestClassifier` in §3.4, the default `bootstrap=False` [precludes built-in OOB scoring](https://github.com/scikit-learn-contrib/imbalanced-learn/blob/0.14.2/imblearn/ensemble/_forest.py#L632-L633). With the second sampling stage enabled, the implementation [finds unsampled positions in the balanced array, then maps them to original rows](https://github.com/scikit-learn-contrib/imbalanced-learn/blob/0.14.2/imblearn/ensemble/_forest.py#L791-L823). Another copy of the same row may have entered the bag.

**Index check.** Suppose the first stage returns original row indices $(2,2,7,8)$ and the second draws zero-based positions $(0,0,2,3)$. Unsampled position 1 corresponds to original row 2. However, the tree used original rows $(2,2,7,8)$ for fitting, so it cannot score row 2 as OOB. Conversely, rows omitted at the first stage never appear in the position table. First map the final sampled positions back to original row indices, then count occurrences over the full set of original rows. Follow §7.4 to check whether their labels contributed to quotas or other upstream calculations.

### 7.3 Check how default scores treat uncovered rows

**Reported implementation check. Four rows and three trees.** In scikit-learn 1.7.1, a single input column took values $(0,1,2,3)$, with regression responses $(1,2,3,4)$ and class labels $(0,0,1,1)$. All four estimators used `bootstrap=True`, `oob_score=True`, `n_estimators=3`, `random_state=0`, and `n_jobs=1`, with other settings at their defaults. In zero-based indexing, `estimators_samples_` returned $(0,3,2,0)$, $(3,1,3,0)$, and $(1,3,2,1)$. Applying `np.bincount(a, minlength=4)==0` to each sequence `a` identified a single OOB index per tree, respectively $1,2,0$. Summing over trees gave $K=(1,1,1,0)$ and coverage $3/4$. Both rows with label 0 had coverage, as did one of the two rows with label 1.

| Estimator | Stored OOB outputs in original row order | Default score on four rows | Score on three covered rows |
| --- | --- | --- | --- |
| `RandomForestRegressor` | $(2,1,2,0)$ | $R^2=-2.8$ | $R^2=-0.5$ |
| `ExtraTreesRegressor` | $(2,1,4,0)$ | $R^2=-2.8$ | $R^2=-0.5$ |
| `RandomForestClassifier` | $(1,0),(1,0),(1,0),(0,0)$ | Accuracy $1/2$ | Accuracy $2/3$ |
| `ExtraTreesClassifier` | $(1,0),(1,0),(0,1),(0,0)$ | Accuracy $3/4$ | Accuracy $1$ |

This version [warns about zero counts and sets the divisor to 1](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L591-L622), leaving uncovered outputs at their initial zeros. A check for `NaN` alone misses these rows. Both regressors had mean absolute error $3/3=1$ on covered rows. The [default regression score](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L1124-L1132) was $1-19/5$. On the restricted set, recompute the response mean, residual sum of squares, and total sum of squares to obtain $1-3/2$. For [classification](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L817-L827), `argmax` on an all-zero vector selects the first class. Even a custom `oob_score` function for single-output classification receives internally encoded labels and hard decisions, without the fitting weights. For probability losses and weighted metrics, use `oob_decision_function_` on valid rows and separately saved evaluation weights.

The same random forest classifier used labels A, A, B, B and `sample_weight=[1,1,1,10]` for fitting. The custom scoring function received encoded labels $(0,0,1,1)$ and hard decisions of zero throughout. If evaluation also uses these weights, weighted accuracy is $2/3$ on the three covered records, representing only $3/13$ of the weight. Reporting $2/13$ would treat the missing fourth decision as an error. Reporting $2/3$ as accuracy over all the weight would also be misleading.

**Preserve the original sampling information when adding trees.** This version [regenerates indices from each tree's seed and the forest's current row and draw counts](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L684-L712). The random forest regressor above used `warm_start=True` from its first fit, then refitted on the same data with `n_estimators=4, max_samples=2`. The first tree was unchanged, yet its regenerated indices were just $(0,3)$, incorrectly marking training index 2 as OOB. Keep row identities, order, and sampling rules fixed when adding trees. If you cannot recover historical indices, discontinue comparisons using reconstructed OOB scores.

### 7.4 Trace how labels and features enter predictions

If a category mean uses all labels before sampling, $y_i$ affects both the input for row $i$ and the inputs for in-bag rows in the same category, potentially changing splits. Leave-one-out encoding for $i$ alone leaves the second path open. If the design calls for a separate encoder per tree, fit category statistics, smoothing priors, and fallback values on that tree's in-bag data alone. Apply the same mapping to its OOB inputs. If the deployed forest shares one upstream encoder, fit it in each outer training fold and score the outer validation fold. Refitting per tree would change the shared procedure.

[Smith et al. (2024, Figure 5)](https://doi.org/10.7717/peerj-cs.2445) simulated a three-class problem with no signal and one random categorical field. They repeated each setting 99 times and fitted 500 trees with `ranger` 0.15.1. Both alphanumeric ordering and ordering by class probabilities yielded independent test misclassification rates near $2/3$. The latter used labels before sampling. Its OOB error fell as the number of levels increased, with greater bias in small samples. The finding concerns a particular supervised ordering method. Other categorical representations can differ in their bias.

**Reported implementation check. Changing only the OOB label.** The random forest classifier in §7.3 used a constant zero input and grew only the first tree, excluding index 1. Changing its label from 0 to 1 left two negative and two positive draws in the bag. Under `class_weight="balanced"`, [full-sample class weights](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L873-L879) changed from $(1,1)$ to $(2,2/3)$. The OOB positive probability changed from $1/2$ to $(4/3)/(4+4/3)=1/4$. With [`balanced_subsample`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L168-L186), both probabilities were $1/2$. This change removes only the path through global class frequencies.

**Check initialization even when you saved the sampling mask.** In LightGBM 4.6.0 RF mode with the built-in binary objective, both classes present, and `boost_from_average=True`, the [positive fraction across training rows](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/binary_objective.hpp#L138-L166) determines the initial score used to [compute common derivatives](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/rf.hpp#L90-L113). A label may thus affect a tree's derivatives even when its row contributes to none of that tree's split statistics. In binary classification, ranger with [`respect.unordered.factors="order"`](https://github.com/cran/ranger/blob/0.17.0/R/ranger.R#L56-L61) orders levels once globally by the proportion of the second class. Check for the same issue.

Inspect supervised screening, sampling probabilities, fitted reference values, and residual targets as well. Even label-free imputation, binning, and vocabulary construction may use information about input distributions unavailable at deployment.

For prediction on a new entity, exclude every row for that entity from the bag. Under independent row draws with replacement, entity $g$ has per-draw probability $P_g=\sum_{i\in g}p_i$ and an expected $B(1-P_g)^m$ eligible trees. With $n$ uniform draws and a fixed $r$ rows per entity of interest, the probability that one tree excludes that entire entity is $(1-r/n)^n\le e^{-r}$, approaching the bound as $n$ grows. For $r=10$, even 1,000 trees yield fewer than $0.046$ eligible trees in expectation. Hold out entire groups instead. For future predictions on existing entities, retain history available at the time and exclude later arrivals and labels. Ordinary row sampling cannot enforce both restrictions. Choose group or time splits to match deployment and distinguish interpolation from extrapolation as in [Roberts et al. (2017)](https://doi.org/10.1111/ecog.02881).

### 7.5 Move from forest diagnostics to independent evaluation

**Separate tree count from training sample composition.** Fix the training data and assume independent, identically distributed trees. Conditional on excluding $i$, let a tree's scalar prediction for $i$ have mean $\mu_{-i}$ and variance $\sigma^2_{-i}$. Given $K_i=k>0$, the selected $k$ trees follow this conditional distribution. Thus

$$
\mathbb E\!\left[(y_i-\widehat s_i^{\mathrm{OOB}})^2\mid K_i=k\right]
=(y_i-\mu_{-i})^2+\frac{\sigma^2_{-i}}{k}.
$$

This also holds for squared loss on binary positive probabilities. Adding trees can reduce the second term, yet the conditional mean after excluding $i$ may differ from the full forest's limiting prediction. More trees for one record provide no additional independent evaluation records. Records share many trees, so treating each tree–OOB row prediction as an independent replicate can distort error intervals.

**OOB error can be high even with complete coverage.** Retain the constant input from §7.4, use labels $(0,0,1,1)$, remove class weights, and increase the forest to 128 trees. The check gave $K=(44,36,46,38)$ and OOB positive probabilities of approximately $(0.585,0.681,0.326,0.342)$. All four classifications were wrong. Conditional on this exactly balanced training sample, excluding a negative leaves $2/3$ positives and excluding a positive leaves $1/3$. Each tree has only a root. As the number of independent trees increases, the two groups' OOB mean probabilities converge to those fractions and the misclassification rate approaches 1. If new labels are independent and equiprobable, any fitted hard decision has expected misclassification rate $1/2$ on a new record. This comparison conditions on the observed training class composition.

[Janitza and Hornung (2018, Figure 1)](https://doi.org/10.1371/journal.pone.0201904) repeated each setting 500 times in a balanced binary simulation with continuous noise features, growing 1,000 trees per fit with subsamples of $\lfloor0.632n\rfloor$ rows without replacement. OOB misclassification exceeded test misclassification at $n=20$. The rates were close at $n=1\,000$. Their sampling mechanism differs from the preceding check with replacement. These results establish neither a general sample size cutoff nor a universal error correction.

**Decide whether to reuse the scores for the intended purpose.** When sampling, coverage, and information separation are adequate, OOB results can diagnose the distribution of errors and stability across tree counts for a fixed procedure. If these scores guide selection of features, minimum leaf support, or the stopping point for forest growth, the selected score already influenced the decision. Evaluate the entire procedure on outer data excluded from selection, as discussed by [Cawley and Talbot (2010)](https://www.jmlr.org/papers/v11/cawley10a.html). Determine row eligibility by entity and time, refit upstream steps within each fold, predict with the full forest, and score once labels have matured.

Before calibrating OOB probabilities or using OOB residuals for local correction, follow [Chapter X §9.2](../fitting/update.md#92-one-forest-can-yield-two-sets-of-out-of-bag-residuals) to check the producing model version, training scope, selection procedure, and label availability time for each input score. For local correction, apply the eligible reference set rules in [Chapter VII §6.3](../neighbors/local.md#63-trace-every-residual-to-a-verifiable-prediction) to exclude the query itself and ineligible neighbors. Follow [Chapter XI §6.3](../predictions/calibration.md#63-verify-transfer-from-partial-fits) to assess transfer after checking class order, score scale, evaluation population and the order of inverse transformations. Compare score distributions and calibration errors for the OOB subforests and the deployed full forest. Small OOB tree counts can make scores much more variable. If the scores do not transfer, refit using a separate calibration set or out-of-fold scores generated under the task's information constraints. Compare delivered loss before and after correction on a further holdout.

## 8. Choose the number of trees from shared errors, stability, and prediction cost

### 8.1 Which sources of variation vanish as the forest grows?

Fix a training set $\mathcal D$ and request $x$. For scalar tree outputs, write $m_{\mathcal D}(x)=\mathbb E_\Theta[h(x)\mid\mathcal D]$ and $v_{\mathcal D}(x)=\operatorname{Var}_\Theta[h(x)\mid\mathcal D]$. If the trees are independent and identically distributed conditional on the training data, with finite variance, then

$$
\operatorname{Var}_\Theta(\bar h_B(x)\mid\mathcal D)=\frac{v_{\mathcal D}(x)}{B}.
$$

When the training set is itself random, the law of total variance gives

$$
\operatorname{Var}_{\mathcal D,\Theta}(\bar h_B(x))
=\operatorname{Var}_{\mathcal D}(m_{\mathcal D}(x))
+\frac{\mathbb E_{\mathcal D}v_{\mathcal D}(x)}{B}.
$$

The first term measures how the infinite forest's prediction varies across training samples. Suppose further that, given $x$, a future response is independent of training and algorithmic randomness and has mean $\mu(x)$ and variance $\sigma^2(x)$. Its expected squared prediction loss includes two additional terms, $\sigma^2(x)$ and $[\mathbb E_{\mathcal D}m_{\mathcal D}(x)-\mu(x)]^2$. Changing seeds on a fixed training set examines only the second term of the variance decomposition. Across requests, many trees can err on the same cases even when they draw random numbers independently for fixed training data and a fixed request.

| Question | Hold fixed | Vary or observe separately |
|---|---|---|
| Are there enough trees to approximate the mean prediction for this training set? | Training data, inputs, hyperparameters, and processing steps | Vary seeds. Compare score variation by request, decisions that cross a threshold, and the worst change in critical groups. |
| Does the finding hold on another eligible training sample? | Target population, training procedure, and a common set of comparable evaluation requests | Resample by independent entity or temporal structure, refit upstream steps, and use several seeds to isolate algorithmic variation. |
| Where might the next response fall? | Information available at prediction time | Estimate the conditional response distribution and check quantile loss and coverage on future or independent samples. |
| What might change in a future period? | Forecast horizon and input cutoff rules | Backtest forward from multiple dates. Report the effects of changing training windows, population shifts, and label delays separately. |

[Wager, Hastie, and Efron (2014)](https://jmlr.org/papers/v15/wager14a.html) study sampling variation in bagged estimates and the effects of finite resampling on variance estimates. Even when the infinitesimal jackknife applies and yields a standard error for the fitted quantity, future response variation still matters. In §6, if each leaf contains equal numbers of zeros and tens, the standard deviation of tree means is zero. Yet the lower 0.1 and 0.9 quantiles of leaf responses are 0 and 10. Sorting tree means cannot recover this range.

### 8.2 Measure individual and shared errors on the same requests

Use requests excluded from fitting. In classification, write $y_i$ as a one-hot vector and use tree probability vectors in common class order. In regression, use scalars. Let $e_{it}=h_t(x_i)-y_i$ and let $\langle\cdot\rangle_i$ denote the average across requests using common normalized evaluation weights. For $B\ge2$, define

$$
A_B=\left\langle\frac1B\sum_t\|e_{it}\|^2\right\rangle_i,\qquad
C_B=\left\langle\frac{\sum_{s\ne t}e_{is}^{\mathsf T}e_{it}}{B(B-1)}\right\rangle_i.
$$

$A_B$ is the mean squared loss of individual trees. $C_B$ averages the inner products of errors from distinct trees on the same request over ordered pairs. Scalar errors contribute a positive product when their signs agree and a negative product when signs differ. This uncentered quantity retains error magnitude and common shifts. It has no normalization by standard deviations and is therefore distinct from a correlation coefficient. Expanding the squared forest error yields the exact identity

$$
L_B=\left\langle\|\bar h_B(x_i)-y_i\|^2\right\rangle_i
=\frac{A_B}{B}+\frac{B-1}{B}C_B
=A_B-\left\langle\frac1B\sum_t\|h_t(x_i)-\bar h_B(x_i)\|^2\right\rangle_i.
$$

**Calculation and interpretation.** Accumulate only $\sum_t e_{it}$ and $\sum_t\|e_{it}\|^2$ per request. The squared norm of the first minus the second gives the numerator of the cross term, eliminating the need to store tree pairs. If randomization raises $A_B$ but lowers $C_B$, individual trees have weakened even though a large forest may improve. If individual trees improve but $C_B$ rises, look for requests on which all trees smooth too aggressively. Report each group's contribution to $C_B$ alongside its event count. Every tree is evaluated against the same observed label, so response noise also raises shared error. Only part of that error may be reducible.

Given fixed training and validation data and conditionally independent, identically distributed trees, $\mathbb E_\Theta C_B$ equals the infinite forest's squared loss on this validation set. $\mathbb E_\Theta(A_B-C_B)$ equals the mean variance of a tree due to randomization, using the trace of the covariance matrix for vectors. Estimate the expected improvement from $B$ to $B'>B$ trees by

$$
(A_B-C_B)\left(\frac1B-\frac1{B'}\right)
$$

Even with infinitely many trees, the estimated remaining expected gain under the current rules is only $(A_B-C_B)/B$. This estimate from the observed forest provides neither an upper confidence bound nor a guarantee that the next, larger subset of trees improves. Recompute the actual metric for quantiles, thresholded misclassification, ranking metrics, or outputs with request-dependent tree weights.

[Probst and Boulesteix (2018, §3.1–3.3 and §4.2)](https://jmlr.org/papers/v18/17-269.html) analyzed the relationship between tree count and expected loss. They studied OOB error curves on 306 OpenML datasets, fitting 2,000 trees per run with the default growth settings of R's `randomForest` across 1,000 seeds per dataset. Misclassification can be nonmonotonic. For example, on a truly positive request, suppose each tree votes independently for the positive class with probability 0.4. One tree is correct with probability 0.4, whereas a three-tree majority is correct with probability only $3(0.4)^2(0.6)+(0.4)^3=0.352$. As the odd number of independent votes increases, the error probability approaches 1 in this example. Examine delivered loss and decision changes near the boundary together.

### 8.3 Recompute predictions on public data using the first $B$ trees of each forest

**Reported study design.** The check used all 1,797 examples, 64 grayscale features, and 10 classes from scikit-learn's [`load_digits`](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_digits.html). [`StratifiedShuffleSplit`](https://scikit-learn.org/1.7/modules/generated/sklearn.model_selection.StratifiedShuffleSplit.html) with `n_splits=1, test_size=0.25, random_state=42` fixed 1,347 rows for training and 450 for validation. It used the original features without reweighting. The split serves only to compare mechanisms and costs on common validation data. The [original University of California, Irvine dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) separates writers. Resplitting the bundled subset by row cannot estimate generalization to new writers. Repeated comparisons also give these data a role in selection.

Each setting used seeds 0 through 5 and one fit of 256 trees per seed. The criterion was `gini` with no depth limit. Other settings followed §1.2 except as shown. After reload, the check accumulated `predict_proba` on the same validation matrix in tree order for the first 16, 64, and 256 trees. Each resulting mean was checked against the corresponding forest output. For the configurations sampling with replacement, sampled indices matched tree by tree. Multiclass Brier loss sums squared probability errors over classes and averages over rows without dividing by class count. The across-seed variance per row uses denominator $S-1$. The stability measure was

$$
J_B=\sqrt{\frac1{n_v}\sum_{i=1}^{n_v}\sum_{k=1}^K
\frac{1}{S-1}\sum_{s=1}^S(\bar p^{(s)}_{ik,B}-\bar p^{(\cdot)}_{ik,B})^2},
$$

Here $S=6$, $n_v=450$, and the superscript dot indicates a mean across seeds. $J_B$ measures variation in Euclidean distance between probability vectors and their across-seed mean. The table gives arithmetic means of validation losses and misclassification rates across runs. Memory includes only bytes in the `nodes` and `values` arrays of each tree's `tree_.__getstate__()`, reported in mebibytes (MiB) as the median across the six seeds.

**Timing the first $B$ trees.** For each $B$, the check made a shallow copy `m2 = copy.copy(m)` of the same reloaded full forest `m`, then set `m2.estimators_ = m.estimators_[:B]` and `m2.n_estimators = B`. A first call to `m2.predict_proba(q)` warmed up prediction and checked agreement with the mean over those trees. With `n_jobs=1` and the same contiguous 450-row `float32` matrix `q`, `time.perf_counter_ns()` measured one complete `m2.predict_proba(q)` call per repetition. The study took the median over 11 repetitions and then the median across six seeds. It excluded deserialization, slicing, shallow copying, and the Python loop used for verification. The copy may retain other fitted state from the full forest. Use it only to verify and time predictions here. OOB results and serialized sizes would be unreliable.

| Forest, 8 candidate columns and minimum leaf size 1 | Trees | Brier loss | Misclassification | $J_B$ | Arrays (MiB) | Milliseconds per batch |
|---|---:|---:|---:|---:|---:|---:|
| RF, with replacement | 16 | 0.14497 | 4.56% | 0.1511 | 0.71 | 0.61 |
| RF, with replacement | 64 | 0.12866 | 3.07% | 0.0748 | 2.85 | 2.35 |
| RF, with replacement | 256 | 0.12443 | 2.89% | 0.0382 | 11.44 | 9.70 |
| ET, with replacement | 16 | 0.15142 | 3.63% | 0.1599 | 1.10 | 0.64 |
| ET, with replacement | 64 | 0.13200 | 2.59% | 0.0781 | 4.38 | 2.56 |
| ET, with replacement | 256 | 0.12765 | 2.22% | 0.0390 | 17.54 | 10.24 |
| ET, all rows | 16 | 0.12155 | 3.48% | 0.1457 | 1.50 | 0.67 |
| ET, all rows | 64 | 0.10542 | 2.04% | 0.0716 | 6.00 | 2.59 |
| ET, all rows | 256 | 0.10332 | 2.15% | 0.0361 | 24.09 | 10.62 |

For ET on all rows, going from 64 to 256 trees roughly halved variation across seeds and reduced Brier loss by about 0.00210, yet misclassification rose slightly. Validation rows misclassified in all six runs increased from 4 to 6, while rows misclassified at least once fell from 14 to 12. Inspect where errors concentrate. Assess probabilities and final actions separately. Among the two forests sampling with replacement, RF had lower probability loss and ET had lower misclassification. Comparing their default configurations directly would also introduce the effect of training on all rows.

### 8.4 Change partitions at comparable prediction cost

The next comparison used the same training, validation, and timing procedures with 256 trees throughout. Here $k$ is the number of candidate columns per node and $l$ is `min_samples_leaf`. The small-leaf rate is the proportion of request–tree pairs reaching leaves with `n_node_samples` at most 2, averaged across six seeds. Fit time is the median duration of the full `fit` call, excluding save and reload.

| Configuration | $k$ | $l$ | $A_B$ | $C_B$ | $L_B$ | Small-leaf rate | Fit time (seconds) | Arrays (MiB) | Milliseconds per batch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF, with replacement | 8 | 1 | 0.48567 | 0.12301 | 0.12443 | 20.13% | 0.366 | 11.44 | 9.70 |
| RF, with replacement | 32 | 1 | 0.40643 | 0.11777 | 0.11890 | 14.15% | 0.904 | 7.84 | 8.89 |
| ET, with replacement | 8 | 1 | 0.52286 | 0.12610 | 0.12765 | 29.14% | 0.226 | 17.54 | 10.24 |
| ET, all rows | 8 | 1 | 0.44638 | 0.10197 | 0.10332 | 24.50% | 0.249 | 24.09 | 10.62 |
| ET, all rows | 16 | 1 | 0.38822 | 0.08903 | 0.09020 | 18.58% | 0.336 | 18.18 | 10.14 |
| ET, all rows | 8 | 3 | 0.39219 | 0.14447 | 0.14543 | 0.00% | 0.216 | 14.78 | 10.18 |

**Why better trees can yield a worse forest.** Increasing minimum leaf size from 1 to 3 for ET on all rows reduced $A_B$ by about 0.054 and raised $C_B$ by about 0.0425. The first term receives weight $1/256$ and the second $255/256$. Across the six seeds, forest losses ranged from 0.10104 to 0.10511 and from 0.14426 to 0.14615, respectively. These ranges give observed extrema on a fixed split. They cannot serve as confidence intervals for the population difference.

**When changing partitions offers more than adding trees.** For ET on all rows with $k=8,l=1$, estimated remaining expected gain beyond 256 trees was $(0.44638-0.10197)/256\approx0.00135$. Switching to $k=16$ reduced measured loss at 256 trees by 0.01312. Training took longer, batch prediction cost was similar, and the arrays were smaller. Even the first 64 trees of that configuration gave loss 0.09359 at 2.48 milliseconds per batch. However, $J_{64}=0.0697$ exceeded the original $J_{256}=0.0361$. If decisions must remain stable after repeated refits, check threshold crossings. More candidates can also worsen decisions. Increasing RF candidates from 8 to 32 raised misclassification from 2.89% to 4.96%.

### 8.5 Set stopping criteria for forest growth

1. **Specify tolerances before fitting.** Define the primary loss, minimum meaningful improvement $\delta$, limits on variation after refitting or decisions crossing the threshold, maximum deterioration in critical groups, and memory and latency budgets. Exclude tree counts that breach hard resource limits first.
2. **Compare nested subsets on selection data.** For each seed, use the first $B,2B,4B$ trees or a prespecified geometric sequence from the same ordered forest. Report loss differences by request, variation across seeds, and leaf support. For quantile forests, rebuild the mixture distribution at each size. With OOB results, report coverage changes separately and fix comparable rows as in §7.
3. **Choose the next step.** Retain the smaller eligible forest if stability meets requirements, estimated remaining gain is small, and observed improvements from larger forests on the actual metric also fall below tolerance. If quality is inadequate but variation is small and shared errors dominate, first change partitions or inputs. If decisions still flip frequently and resources permit, add trees and repeat the checks. A single curve leveling off cannot establish equivalence.
4. **Confirm independently.** Freeze the selection rule, then compare on requests excluded from tuning. Define improvement as old loss minus new loss. Resample whole entities or time blocks chosen for the dependence length, recomputing the full metric each time. A lower interval endpoint above $\delta$ supports improvement exceeding that amount. For a cheaper procedure allowing a loss increase of $\varepsilon$, a lower endpoint above $-\varepsilon$ supports noninferiority. If the interval still admits unacceptable deterioration, retain the existing procedure or obtain more independent evaluation units. Resampling fixed predictions measures only evaluation uncertainty for those predictions. Evaluating the entire retraining process also requires repeating fitting and selection within each outer split.
