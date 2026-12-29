# Fit local slopes or predict a residual

Chapter VII · [§1–2](reference.md) · [§3–4](estimate.md) · **§5–6** · [§7–8](search.md) · [§9–10](refresh.md)

Use §5 for a local trend. Use §6 when neighbors should predict errors left by a particular baseline. Recheck residuals when the baseline changes.

[5. When is a local linear fit worthwhile?](#5-when-is-a-local-linear-fit-worthwhile) · [6. Correct current predictions with historical errors](#6-correct-current-predictions-with-historical-errors)

Reported checks used scikit-learn 1.7.1. The search checks used Faiss 1.10.0 and hnswlib 0.8.0.

## 5. When is a local linear fit worthwhile?

### 5.1 Check whether neighbors lie mostly on one side of the query

Local constant regression represents the response near the query by a weighted mean. With a stable trend along a continuous coordinate and neighbors concentrated on one side, the mean shifts toward the neighbors’ location even for a perfectly linear response. Keep the same neighbors, estimate a local slope, and use it to move the prediction to the query. See [Cleveland and Devlin (1988)](https://doi.org/10.1080/01621459.1988.10478639) and [Fan (1992)](https://doi.org/10.1080/01621459.1992.10476255) on locally weighted regression and boundary behavior.

In this section, $q$ is the number of local regression coordinates. For each query, select $q$ coordinates $z(x)$ for which a local linear trend is meaningful. Write $u_i=z(x_i)-z(x)$. Retrieval can use more fields. For example, categories may restrict eligibility, while arbitrary category codes are poor slope variables. Retain $m$ neighbors with positive weights summing to 1 and solve

$$
\min_{a,\beta}\ \sum_{i=1}^m w_i(Y_i-a-u_i^\top\beta)^2+\lambda\lVert\beta\rVert_2^2,
\qquad \widehat m_\lambda(x)=\widehat a,\quad \lambda\ge 0.
$$

Displacement is zero at the query, so the intercept estimates its conditional mean. Let $\bar u=\sum_i w_i u_i$ and $\bar Y=\sum_i w_iY_i$. The unpenalized intercept satisfies $\widehat a=\bar Y-\bar u^\top\widehat\beta$. If $\bar u=0$, adding slopes cannot change the prediction there. Suppose the true conditional mean in the neighborhood is $a_*+u^\top\beta_*$ and errors have mean zero given the design and weights. The conditional bias of the local constant is exactly $\bar u^\top\beta_*$. Examine held-out errors by the direction and magnitude of the neighborhood offset to see whether a correction can exploit a consistent pattern.

The local linear forests of [Friedberg et al. (2021)](https://doi.org/10.1080/10618600.2020.1831930) use forest-derived weights to fit local models with penalized slopes. The authors also discuss corresponding splitting rules. Here retrieval and weights stay fixed to compare only the local estimation step. If labels help select distances, weights, or regression coordinates, complete those choices within the training portion before evaluating the full procedure.

### 5.2 Can the query value be identified when the slopes are not unique?

Let row $i$ of $D$ be $(1,u_i^\top)$, with $W=\operatorname{diag}(w_i)$, $H=W^{1/2}D$, and $e_0=(1,0,\ldots,0)^\top$. When $\lambda=0$, any two least squares solutions differ by a vector in the null space of $H$. All solutions yield the same prediction at the query if and only if

$$
e_0\in\operatorname{range}(H^\top).
$$

Equivalently, the query coordinates must lie in the affine hull of the positive-weight neighbors. Solve $H^\top b=e_0$ and inspect the residual. If all neighbors lie at original coordinate 1, a line $a_0+\beta z$ identifies only $a_0+\beta$. Querying at 1 gives the weighted mean. Querying at 0 requires an additional convention for $a_0$. Centering at query 0 and taking the minimum-norm solution for two equally weighted records gives $a_0=\beta=\bar Y/2$. This fails to reproduce even a nonzero constant response.

**Compute the effect of each response.** Let $P=[0\ \ I_q]$ and express the slope penalty as $q$ additional rows. Form

$$
M_\lambda=\begin{bmatrix}H\\\sqrt{\lambda}P\end{bmatrix},\qquad
b=(M_\lambda^\top)^+e_0,\qquad
\ell=W^{1/2}b_{1:m}.
$$

The superscript $+$ denotes the Moore–Penrose pseudoinverse. Write $Y=(Y_1,\ldots,Y_m)^\top$. Premultiplying the minimum-norm least squares solution for the augmented response $[Y^\top W^{1/2},0^\top]^\top$ by $e_0^\top$ gives $\widehat m_\lambda=\sum_i\ell_iY_i$. Use the minimum-norm solution for $b$. An arbitrary solution to the transposed system can change predictions on noisy responses. Without a penalty, check estimability first. With $\lambda>0$ and positive weight on the intercept column, the augmented design has full column rank. Slope shrinkage supplies the additional constraint.

When the query value is estimable, the first row of $M_\lambda^\top b=e_0$ guarantees $\sum_i\ell_i=1$. Without a penalty, $\sum_i\ell_i u_i=0$ as well, so the fit reproduces affine functions exactly. For a query inside the affine hull but outside the convex hull, these two conditions force some $\ell_i$ to be negative. Even inside the convex hull, least squares need not yield nonnegative weights. Check the actual $\ell_i$. Signed weights are unsuitable for directly constructing an empirical distribution function, quantiles, or class probabilities.

### 5.3 Measure extrapolation and noise amplification with equivalent weights

Assume $\lambda>0$ or an estimable query value at $\lambda=0$ and verify $\sum_i\ell_i=1$. Suppose the mean function is twice differentiable along segments from the query to each neighbor, with Hessian spectral norm at most $L_2$. Denote the gradient at the query by $g$. For fixed design and weights and errors of conditional mean zero, Taylor expansion gives

$$
\left|\mathbb E[\widehat m_\lambda(x)\mid D,W]-m_*(x)\right|
\le
\left|g^\top\sum_i\ell_i u_i\right|
+\frac{L_2}{2}\sum_i|\ell_i|\lVert u_i\rVert_2^2 .
$$

This assumes the selected coordinates suffice to describe the conditional mean $m_*$ in the neighborhood and the penalty strength is fixed. For an estimable unpenalized fit, the first term vanishes. Negative weights and distant records can still make the second large. If weights depend on the current responses, reassess both the conditional zero-mean assumption and the linear representation.

**Three sensitivity checks**

| Diagnostic | Interpretation with fixed neighborhood and fit settings | Decision |
|---|---|---|
| $V=\sum_i\ell_i^2$ | For independent errors of common variance, conditional estimation variance is $\sigma^2 V$. In general it is $\ell^\top\Sigma\ell$, where $\Sigma$ is the conditional error covariance matrix. | Set a threshold from the acceptable estimation noise. Account separately for noise in a new response. |
| $B=\sum_i\lvert\ell_i\rvert$ | If each response changes by at most $\delta$, the prediction changes by at most $B\delta$. The sum of absolute negative weights is $(B-1)/2$. | Given a bound on label error, assess whether the worst change is acceptable. |
| Predict again after removing an entity or source | Increasing all responses in group $g$ by $\delta$ changes the prediction by $\delta\sum_{i\in g}\ell_i$ at fixed weights. Removing a group can also change rank, weights, and candidates. | First refit on the remaining neighbors, then replenish candidates under the original rule. Record prediction differences, estimability, and changes in fallback separately. |

**Reported prediction outside the response range despite positive fitting weights.** Fix points $(1,0),(2,1)$ with half the fitting weight each. The check solved the transposed augmented system using SciPy 1.15.2 [`lstsq`](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.linalg.lstsq.html), double precision, `lapack_driver="gelsd"`, and `cond=1e-12`. The table rounds the results to their theoretical values.

| Query | $\lambda$ | Equivalent weights $\ell$ | Prediction | $V$ |
|---|---:|---|---:|---:|
| 0 | 0 | $(2,-1)$ | $-1$ | 5 |
| 0 | $1/4$ | $(5/4,-1/4)$ | $-1/4$ | $13/8$ |
| 0 | $1/2$ | $(1,0)$ | 0 | 1 |
| 1.5 | 0 | $(1/2,1/2)$ | $1/2$ | $1/2$ |

Under conditional independence and common variance, the first row has ten times the estimation variance of the equally weighted two-point mean. The penalty gradually shrinks the weights, but the second prediction still lies outside the range. With three equally weighted records at coordinates $(1,1,2)$, query 0, and no penalty, the check gave $\ell=(1,1,-1)$. If the first two records belong to one entity, removing it leaves only coordinate 2 and the original query value ceases to be estimable. Report the fallback rule triggered. An arbitrary pseudoinverse prediction would yield a misleading deletion effect.

### 5.4 Set the penalty and fallback conditions

Fix the distance and neighborhood first. Keep a few coordinates with clear trends and scale $u_i$ using training-period statistics. Record the singular values of the original weighted design, then solve the augmented least squares problem. Avoid explicit inversion. With largest singular value $s_{\max}$, the `cond` above sets a numerical cutoff relative to $s_{\max}$. It cannot establish reliable slopes or replace an estimability check. Inspect changes in the query estimate across truncation, the smallest retained singular value, and $V$ together. The augmented condition number alone can hide directions missing from the original data.

Use the weighted centered covariance $S=\sum_iw_i(u_i-\bar u)(u_i-\bar u)^\top$ to measure local scale. Along a direction with eigenvalue $s>0$, ridge regression retains $s/(s+\lambda)$ of the unpenalized slope. Pick a representative direction worth preserving. Try $\lambda=s/9,s,9s$ to retain roughly 90%, 50%, and 10% of its slope, respectively. Keep the local constant as a comparator. With unnormalized weights totaling $c$, multiply the penalty by $c$ to recover the same objective up to scale. If fitting on $u_i/h$ for $h>0$, the slope penalty in the original displacement units becomes $\lambda h^2$. With query-specific bandwidths, specify whether this change in penalty is intentional.

For a dense design with $m\ge q+1$, direct factorization of the augmented matrix takes about $O((m+q)q^2)$ operations and $O((m+q)q)$ storage per fit. Compute $\ell$ once when multiple responses for the same query share rows, weights, and penalty. If missingness changes the eligible rows, repeat support checks for each output.

**Starting rule.** When an unpenalized estimate is unidentified, first check for new directions within the allowed radius. If widening the radius still leaves it unidentified or noise amplification exceeds budget, compare validated slope shrinkage, a local constant, and a global fallback. Check output range separately for bounded targets and use a bounded estimator if needed. Additional directions can reduce variance while introducing curvature bias from more distant points. Decide whether to retain the rule using observed loss on the affected subset of independent requests.

### 5.5 Does fallback improve the requests it intercepts?

**Reported comparison of three estimators on the same neighbors.** The check used all ten raw input columns from scikit-learn 1.7.1 [`load_diabetes`](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_diabetes.html). A random split assigned 220 rows to fit the standardizer and base model (T), 110 to the neighbor reference set (H) and 112 exclusively to queries (Q). Each query used the 20 exact Euclidean neighbors with equal weights. All ten columns entered the local slopes deliberately to expose the cost of weak directions.

Without a penalty, median $V$ was about 1.031 and mean squared error was 6,903.61, versus 3,368.05 for the local constant alone. At $\lambda=0.25$, median $V$ fell to 0.165. The illustrative threshold $V>0.25$ triggers fallback when estimation variance exceeds that of the mean of four equally weighted observations under independent errors of common variance. The penalized model defines the groups below. Each column reports mean squared error for the corresponding requests.

| Estimation rule | 19 meeting the fallback condition | Remaining 93 | All 112 |
|---|---:|---:|---:|
| Penalized local linear | 4,556.69 | 3,290.86 | 3,505.60 |
| Local constant | 4,755.87 | 3,084.52 | 3,368.05 |
| Switch to the local constant when triggered | 4,755.87 | 3,290.86 | 3,539.39 |

The local constant had lower average loss overall but higher loss on the 19 requests that triggered fallback. Screening on $V$ identified difficult requests. The alternative still needed to perform better on those requests. This static split checks the calculations for estimation, grouping, and fallback only. If it informs coordinate, penalty, or threshold selection, reserve other data to evaluate the selected procedure.

## 6. Correct current predictions with historical errors

### 6.1 Neighbors must explain errors the base model leaves behind

When a global model explains most trends, similar responses may simply reflect similar base predictions. To retain the base model and extract only additional information from neighbors, reassess the relationship between proximity and **base-model errors**. Compare first with the uncorrected model, then with a global or group mean residual. A single intercept correction may suffice for a uniform shift.

On the delivered response scale, let $b(x)$ be the baseline available at prediction time, $r_i=Y_i-b_i$ a historical residual, and $c(x)$ the query correction. Deliver $\widehat y=b(x)+c(x)$. With the same nonnegative normalized weights,

$$
b(x)+\sum_iw_i(Y_i-b_i)
=\sum_iw_iY_i+\left(b(x)-\sum_iw_i b_i\right).
$$

The right side makes the difference auditable record by record. When the baseline is nearly constant across the neighborhood and matches the query baseline, adding the mean residual approximates the direct response mean. If the baseline captures a trend accurately, the second term compensates for the displacement of neighbors along that trend. If the baseline extrapolates poorly, it carries the distortion into the delivered value. Record both terms, particularly for queries whose baseline lies outside the range of neighbor baselines.

Let $e=Y-b(x)$ be the query’s actual error before correction. The reduction in squared loss per request is exactly

$$
G=e^2-(e-c)^2=2ec-c^2.
$$

If the correction uses only information $\mathcal I$ available at delivery, write $\mu_e=\mathbb E[e\mid\mathcal I]$. Then $\mathbb E[G\mid\mathcal I]=c(2\mu_e-c)$. Even a correction in the right direction increases expected squared loss if its magnitude exceeds twice the absolute conditional mean error. Summarize $2ec$ and $c^2$ by neighborhood radius, residual age, baseline value, and base-model version. Identify regions where direction is unstable or magnitude excessive, then inspect within-group variation. Include requests that fall back to the base model in total gain with $c=0$.

For a stable but excessive correction, fit a shrinkage coefficient on a separate selection set. Given previously generated corrections $c_j$, baseline errors $e_j$, and nonnegative evaluation weights $v_j$, minimizing $\sum_jv_j(e_j-\eta c_j)^2$ over $0\le\eta\le1$ yields

$$
\widehat\eta=\operatorname{clip}_{[0,1]}
\frac{\sum_jv_j e_jc_j}{\sum_jv_j c_j^2}.
$$

A zero denominator leaves no evidence for estimating shrinkage. Disable the correction. If one entity accounts for nearly the entire denominator, check group deletion sensitivity first. Gains on the selection set reflect optimization, so verify them on subsequent independent requests. With clipping, calibration, or nonlinear back-transformation, this gain applies only on the scale of addition. Recompute the final loss.

### 6.2 Fix the delivery scale and the point of correction

Given current information and known $b(x)$, conditional means and conditional quantiles are translation equivariant. For example,

$$
Q_\tau(Y\mid\mathcal I)=b(x)+Q_\tau(Y-b(x)\mid\mathcal I).
$$

This identity holds for a given query. Retrieved historical residuals must still represent current base-model errors under those conditions. Matching on only a few coordinates and ignoring relevant baseline levels, forecast horizons, or versions can estimate a quantile of a mixture across conditions.

| Required output | Correction to test | What can change or misrepresent the target |
|---|---|---|
| Conditional mean in original units | Add the local mean or a local linear estimate of the mean of original-scale residuals to the current baseline. | Treating a reduction in mean absolute error as sufficient evidence of better conditional mean estimates |
| Point prediction under absolute loss or a specified quantile | Add the weighted residual median or the weighted residual quantile at the requested level to the current baseline. | Assuming that removing mean bias also corrects tail quantiles |
| Original-scale mean for a positive response | For strictly positive baselines and responses with $r_i=\log Y_i-\log b_i$, estimate $\mathbb E[\exp(r)\mid\mathcal I]$ and multiply by the current baseline. | Using $b(x)\exp(\bar r)$ discards conditional dispersion. |
| Binary probability | Use existing log odds as fixed offsets, fit an intercept correction under local binomial log loss, and apply the inverse link once. | Adding the mean of $Y_i-p_i$ directly to the query probability can violate its bounds. Adding that same difference to log odds changes the scale. |

For the last approach, let $0<p_i<1$, $s_i=\operatorname{logit}(p_i)$, and $\sigma$ denote the logistic function. An unpenalized local intercept $a$ solves $\sum_i w_i[\sigma(s_i+a)-Y_i]=0$. When both classes have positive weight, the left side is continuous and strictly increasing with a unique finite root. If all positive-weight labels are the same, no finite root exists. Add a penalty $\lambda a^2/2$ to shrink the correction toward zero or revert to the baseline probability. Under class-dependent sampling, check the baseline probability’s target population and the local weights to avoid correcting the same sampling shift twice. Recheck calibration and decision thresholds on the complete output.

### 6.3 Trace every residual to a verifiable prediction

**Distinguish two times.** At historical prediction time, features, model, estimated baseline, and all selection steps must respect the information available for that prediction. By the later query that uses the residual, the outcome must have matured, become available, and met the retrieval rules. Keep outcome time separate from availability time. For static out-of-fold experiments, specify the information split simulated. Such scores need not have been served online.

| Source | Residual construction | Checks before reuse |
|---|---|---|
| Logged online predictions | Save the actual base-model output and join labels by request identifier as they arrive. | Had calibration, correction, or fallback already occurred? Saving only the final result generally prevents recovery of the preceding baseline. |
| Independent holdout | Freeze the entire upstream fitting procedure and base model. Score records excluded from that procedure. | Records used to construct the residual collection contribute to fitting the correction and cannot double as independent final evaluation data. |
| Forward prediction | At each historical cutoff, fit with labels then available, predict the next period, and update in actual arrival order. | Check overlapping label windows, available history for the same entity, and processing and publication delays. The earliest period may lack a usable base model. |
| Out-of-fold predictions | Refit preprocessing, feature selection, and the base model in each fold and score its held-out records. | Check for duplicates and shared sources across folds, future information, and hyperparameter selection using the held-out labels through the full dataset. |
| Out-of-bag predictions | Identify trees meeting the exclusions for each row and reconstruct the subforest output with the actual aggregation rule. | Check tree availability, isolation of upstream statistics, and whether covered cases and subforest scores represent the full forest. |

Match isolation to future requests. Hold out whole entities for new-entity prediction. Retain history visible at the time for a known entity’s future outcomes. Mixing both tasks in one random split changes the generalization question. See [Roberts et al. (2017)](https://doi.org/10.1111/ecog.02881). When outcomes guide feature or configuration selection, perform it inside each outer training portion or lock independently selected rules beforehand. See [Cawley and Talbot (2010)](https://www.jmlr.org/papers/v11/cawley10a.html).

**Reported coverage gap at the start of a forward split.** On six ordered records in scikit-learn 1.7.1, `TimeSeriesSplit(n_splits=2)` gave test indices $(2,3)$ and $(4,5)$. Calling `cross_val_predict` with ridge regression raised `ValueError`. The function [checks whether concatenated test indices form a permutation of all row indices](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/model_selection/_validation.py#L1208-L1213). Run one window at a time and mark unscored rows 0 and 1 as missing. With record-specific label delays, restrict training by each row’s availability time. A fixed gap in row counts is insufficient.

**Outer evaluation labels can enter inner residuals.** Suppose two-fold cross-prediction over the full table produces residuals for fold A from a model trained on B and vice versa. When evaluating on A, even retrieving only B residuals lets A labels enter the correction through the B baselines. Seal the outer evaluation records first and generate all reference residuals inside the outer training portion. If the service permits updates during evaluation, replay requests in order, admitting only earlier outcomes that have matured before the next query.

### 6.4 Transfer from an out-of-bag subforest to the full forest

Let $\mathcal T_i$ contain the trees meeting row, duplicate, entity, and time restrictions, and let $K_i$ be their number. For a forest that averages mean predictions with equal weights, save the out-of-bag (OOB) baseline and residual as

$$
b_i^{\mathrm{OOB}}=\frac{1}{K_i}\sum_{t\in\mathcal T_i}f_t(x_i),
\qquad
r_i^{\mathrm{OOB}}=Y_i-b_i^{\mathrm{OOB}},\qquad K_i>0.
$$

For response 8 and eligible tree predictions 5 and 7, the residual is 2. If neither tree qualifies, the residual is missing. Do not fill gaps with in-bag trees or treat placeholder zeros as valid predictions. For other aggregation rules, establish whether leaves store shrunken increments, scores, or probabilities, then recompute using the implementation’s initialization and normalization conventions.

**Reported spurious residual from direct subtraction.** In scikit-learn 1.7.1, fitting `RandomForestRegressor(n_estimators=3, oob_score=True, random_state=0, n_jobs=1)` to one column $(0,1,2,3)$ and responses $(1,2,3,4)$ gave $K=(1,1,1,0)$ from `estimators_samples_` and `oob_prediction_` of $(2,1,2,0)$. [This version warns and replaces zero divisors with 1](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L591-L622). Direct row-wise subtraction would introduce a spurious residual of 4. The three available residuals are $(-1,1,1)$, pending entity and time checks. When retaining old trees after changing sample size, [sample indices reconstructed from current settings](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L684-L701) may change historical exclusions. Verify the original sampling records.

Even with $K_i>0$, target encoding, class weights, initial scores, supervised feature selection, or tree selection based on all data may have exposed $Y_i$ to the subforest. Check other records for the same entity and later labels too. If these paths cannot be isolated, use an independent holdout or out-of-fold scores constructed under the task’s constraints. See [Chapter VI §7.1](../forests/stability.md#71-recover-each-records-out-of-bag-prediction-from-the-sample-indices) for tree-level sampling records and [§§7.3–7.4](../forests/stability.md#73-check-how-default-scores-treat-uncovered-rows) for rows without votes and upstream use of labels.

For transfer, stratify by $K_i$, weight, entity, and baseline score. Compare coverage, mean error, and dispersion between the residual collection and independent requests. Baseline noise from a small number of trees enters the residuals. Excluding a record also changes the subforest’s training distribution. If retrieval uses baseline scores, fluctuations in those scores can change neighbor identities too. First hold neighbors fixed to compare residuals, then let retrieval change with the updated baseline. Weighting by $K_i$ directly changes record contributions and cannot establish that the correction transfers to the full forest.

### 6.5 Retain, rebuild, or disable corrections after a base-model upgrade?

For a fixed response version, changing the historical baseline from $b_i^{(0)}$ to $b_i^{(1)}$ gives

$$
r_i^{(0)}-r_i^{(1)}=b_i^{(1)}-b_i^{(0)}.
$$

If both historical scores meet isolation requirements and the query baseline, neighbors, and normalized weights stay fixed, the delivered value using old residuals minus the rebuilt value equals the weighted mean change in neighbor baselines. Suppose one reference has response 12 and eligible old and new baselines 9 and 11. With a current query baseline of 11, retaining the old residual gives 14, rebuilding gives 12, and disabling correction gives 11. If the new model trained on that historical label, directly rescoring it produces an in-sample error. Rebuild from historical fits respecting the original information restrictions or collect independent errors from the new model.

**Reported reversal in the average product of correction and baseline error.** Reuse the split, standardizer, and neighbor index from §5.5. With `solver="svd"` fixed, reduce the global ridge penalty `alpha` from 1,000 to 10. Both use the [`Ridge` objective based on the sum of squared residuals](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_ridge.py#L1012-L1033) with an unpenalized intercept. Both fit exclusively on the 220 rows in the fitting subset, without seeing labels for the 110 rows in the reference subset. This allows two residual sets on the same historical references under identical rules. Each query takes the mean residual of its 20 neighbors.

| Query base model | Correction source | Mean $2ec$ | Mean $c^2$ | Mean squared error | Mean absolute error |
|---|---|---:|---:|---:|---:|
| Old | Disabled | 0 | 0 | 3,896.80 | 54.29 |
| Old | Old residuals | 1,325.23 | 721.14 | 3,292.71 | 46.98 |
| New | Disabled | 0 | 0 | 3,343.55 | 45.99 |
| New | Old residuals | $-197.65$ | 721.14 | 4,262.34 | 51.56 |
| New | Rebuilt residuals | 96.51 | 143.55 | 3,390.59 | 45.68 |

The old correction reduced the old model’s mean squared loss by about 604.09. Holding the correction fixed while replacing the base model reversed the sign of the cross term and increased mean squared error by about 918.79. Rebuilding restored a positive cross term too small to offset the squared correction. Under squared loss, this replay gives no reason to enable correction. Rebuilt residuals reduced mean absolute error by 0.31 relative to disabling correction, but one split cannot establish an advantage. The comparison isolated baseline changes without simulating actual label delays, drift, or repeated entities.

**Choice before release.** Freeze the new baseline and compare disabled, retained, and validly rebuilt corrections on identical requests. If rebuilding covers only part of the history, isolate version effects on the common references first. Then compare complete procedures with actual coverage and fallback. If support is inadequate, isolation of historical predictions cannot be established, or gains fail to justify cost, deliver the eligible base prediction first. Collect new-version scores and mature labels and reassess against prespecified support requirements. If the baseline itself violates hard constraints, use another validated fallback or block release of the combination.

For a refit ([Chapter X §7.5](../fitting/refit.md#75-record-a-separate-conclusion-for-the-final-fit)) or rollback ([Chapter X §11.5](../fitting/release.md#115-rollback-during-updates-must-account-for-completed-writes)), retain request identifiers, feature snapshots, base-model and preprocessing versions, fitting and selection populations, prediction times and output stages, label revisions and visibility times, fold identifiers or original out-of-bag masks, residual scale, and index version. Use [Chapter XI §10.3](../predictions/replay.md#103-change-the-model-with-calibration-fixed-then-the-calibrator-with-the-model-fixed) to separate a change in the base score from a change in calibration. Then replay the actual sequence from baseline through a single correction, any necessary scale restoration, calibration, and action. If restoration precedes correction, the saved values should establish that addition used matching units.

### 6.6 Interpret evidence from existing systems

[Xie and Huang at Uber (2017)](https://www.uber.com/us/en/blog/elk/) describe a trip prediction system using Elasticsearch, Logstash, and Kibana (ELK). It narrows candidates by city, product, and other conditions, ranks by similarities including space and time, and averages historical responses with weights. Completed trips enter Elasticsearch through Kafka and Logstash. A separate training service selects neighbor counts and regression parameters, and predictions are stored with trips. This supports managing **reference updates, parameter selection, and prediction logging** separately. The stated estimator is a weighted response mean. The report does not describe fitting local slopes online or using a residual collection. [Binaykiya et al. (2022, Figure 1)](https://www.uber.com/us/en/blog/deepeta-how-uber-predicts-arrival-times/) describe DeepETA, which uses a neural network to correct residual errors in a routing engine’s estimated time of arrival. The reports document retrieval and baseline correction separately. Together they provide no performance test of a neighbor-based residual model.

[Wani et al. (2017, Table 3 and §4)](https://doi.org/10.5194/hess-21-4021-2017) provide direct evidence on neighbor-based residual distributions. In a replay for the Brue catchment in the United Kingdom, resampling historical neighbor errors gave 84.42% validation coverage for nominal 90% prediction intervals. The table reports 82.33% for quantile regression and 88.29% for a clustered local error method. Quantile regression used fewer inputs, so these differences cannot be attributed solely to the estimator. Maximum flow reached 15.4 during calibration and 29.9 during validation, both in $\mathrm{m^3/s}$. Reliability deteriorated at high flows. Evaluate residual quantiles separately outside historical support, checking coverage, width, and quantile loss together.
