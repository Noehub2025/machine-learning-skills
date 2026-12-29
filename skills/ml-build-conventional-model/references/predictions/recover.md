# Recover the required quantity

Chapter XI · **§1–3** · [§4](structure.md) · [§5–6](calibration.md) · [§7–8](actions.md) · [§9–10](replay.md)

Identify the model output, class order, score scale and any correction already applied. Reconstruct one delivered prediction in the required units.

[1. Specify the required result for one request](#1-specify-the-required-result-for-one-request) · [2. Identify and reconstruct model scores](#2-identify-and-reconstruct-model-scores) · [3. Recover the target quantity](#3-recover-the-target-quantity)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0.

Generalized linear model (GLM).

**Specify what each request must deliver and which value determines the action. Reconstruct that value from the model actually in use.** For a mean in the original units, check whether the inverse transformation still gives a mean. For a probability, compare stated probabilities with observed event frequencies. For an action, identify requests competing for the same resource and the ones displaced by the choice.

## 1. Specify the required result for one request

### 1.1 Define the request and answer before selecting a score column

Suppose a service needs expected return costs per order submitted. A model estimates return probability among shipped orders. Multiplying even an accurate conditional probability by a fixed return cost can overestimate cost per submission because some orders never ship. If returns require shipment, include the probability of shipment. If the upstream value already gives the joint probability of shipment and return, multiplying again would underestimate costs.

Write a specification that can be checked against an individual historical response. In the outgoing inspection example below, a fixed procedure determines whether a batch meets requirements. Review can reveal that status before release. Independent audits can establish the same outcome for automatically handled batches. The release decision itself does not change whether a batch conforms. These conditions determine which action costs can be reconstructed.

| Item | Specification for this procedure |
|---|---|
| Request and eligibility | Count each eligible batch once at the first release decision. Use only measurements and history available then. Include delayed measurements as missing at that time. |
| Target and label maturity | Predict failure under the required inspection. Assume status is fixed before action. Close audit records after seven days and keep unresolved outcomes unknown. |
| Fitted state | Feature definitions, model version, training cutoff, actual rounds, reference version, primary or fallback path and matching calibrator |
| Interface | Return labeled probabilities in `[pass, fail]` order. The application reads failure probability. Return the action separately and retain the native class for verification. |
| Decision rule | A wrong automatic decision costs 1, a correct one 0 and perfect review 0.20. Prefer automation on a cost tie. If automation is mandatory and class probabilities tie, choose `fail`. Allocate scarce review slots within shifts under §8. |
| Scoring failure | For late measurements use an independently verified fallback. If that also fails requirements, mark the prediction unavailable, apply the permitted exception procedure and include delay, review and failure costs. |

For regression specify the statistic and units. Planning next month's production might require the conditional mean duration per batch in minutes. Minimizing mean absolute error over unrestricted point predictions calls for a conditional median. Resolve any discrepancy before comparing transformations. For ranking, retain eligible candidates and the display cutoff for each query. An item's score may depend on its competitors.

### 1.2 Trace completed transformations and missing evidence

Within retention limits, keep the request identifier, cutoff, fit version, path, earliest accessible score, inputs and outputs of each transformation, decision rule version and reason for the final choice. Add label status, evaluation weight and individual loss when available. For shared capacity, retain competitors and requests on both sides of the cutoff. Keep only what is permitted and needed for reconstruction.

A calibrator fitted directly to population outcomes can convert scores to probabilities and correct sampling bias in one step. A wrapper may already have rearranged crossing quantiles. Inspect the actual call order. Trace displayed rounded probabilities separately from unrounded values used for action.

| Earliest symptom | Discriminating check | Next step |
|---|---|---|
| Original score cannot be reproduced | Fix representation, fitted state and rounds. Compare the earliest value visible to both interfaces. | Restore matching state before fitting a new calibrator. |
| Scores agree but units or output identities differ | Reconstruct one inverse transformation. Match event, reference and horizon. | Correct the transformation or supply missing information. |
| Events and nonevents have similar scores | Inspect both distributions on eligible cases. Find ties that require different actions. | A common mapping preserves ties. Revisit inputs and fitting if separation is necessary. |
| Reported probabilities differ from frequencies | Compare common score ranges, especially near action thresholds and across paths. | Check population changes and support before comparing eligible calibrators. |
| Equal probabilities lead to different actions | Fix the vector and replay costs, thresholds, eligibility, capacity and ties. | Correct execution first. Reselect a rule only under the agreed validation design. |

## 2. Identify and reconstruct model scores

### 2.1 Identify where each score is available

Select a request with independently verifiable intermediate results. Fix raw fields and their availability times, feature and reference versions, fitted state and path. Retain the original candidate set for ranking and the group history available at that time for group effects. Where permitted, sample the actual feature values used online. [Zinkevich (2025 revision, Google rule 29)](https://developers.google.com/machine-learning/guides/rules-of-ml/) discusses detecting training and serving discrepancies this way. Rebuilding from later revisions of source tables can conceal discrepancies.

At each accessible interface, record the earliest value, transformations already applied and remaining operations. Repeat with a case that varies the quantity under test. An initial logit of zero, exposure of one or an identity calibration map can conceal a missing operation.

| Interface | Establish | Check |
|---|---|---|
| Training objective and validation metric | Initial score, argument and domain of differentiation, metric scale | Reconstruct the prediction before the first update. Determine whether the metric receives raw or transformed values. |
| Native predictor | Selected rounds, individual contributions, offsets, shape, units and class or horizon for each output | Read raw and ordinary outputs on identical rows and rounds. Reconstruct the latter independently. |
| Wrapper or exported scorer | Transformations, class mapping, normalization, ordering corrections and thresholds | Match named outputs to native results. Where possible supply crossing quantiles or permute labeled columns. |
| Online decision | Value returned by the service, value used for action and actual fallback | Match both consumed values to the response. Record numerical discrepancies even if actions agree. |

The **raw score** or margin precedes the output transformation specified by the objective. Its interpretation depends on fitting. A binary logit $s$ is the logarithm of the odds. The corresponding probability is $\sigma(s)=1/(1+\exp(-s))$. A support vector machine's decision score generally lacks this interpretation. Recover $\log[p/(1-p)]$ from $0<p<1$ only after verifying a single logistic transformation and adequate precision. Clipping, rounding, pooling and flat isotonic segments can merge distinct inputs. For class logits $z_j$, softmax gives $p_j=\exp(z_j)/\sum_k\exp(z_k)$. Positive probabilities determine $z_i-z_j=\log(p_i/p_j)$ but leave a common additive constant unidentified. If a mapping needs information that was lost, expose earlier scores or fit a mapping to the available inputs. Defer conversion when evidence is inadequate.

**Custom metrics.** In XGBoost 3.2.0, [`xgboost.train`](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/training.py#L53-L67) no longer accepts `feval`. Use `custom_metric` and recheck callback inputs. With a built-in objective, the metric receives transformed predictions. With custom `obj`, both the [objective](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/core.py#L2466-L2488) and the [metric](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/training.py#L189-L194) receive raw scores. `predict(output_margin=True)` affects that prediction call only. See the [inverse link guidance](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/custom_metric_obj.html#reverse-link-function).

**Reported check with tree updates disabled.** Use the single feature $(0,1,2,3)$, labels $(0,1,0,1)$ and `base_margin` of $\log 3$ on every row. In one round with `objective="binary:logistic"`, `base_score=0.5`, `eta=0` and `nthread=1`, the metric on the same matrix received about $0.75000006$ per row. Adding `obj` returning $\sigma(z)-y$ and $\sigma(z)(1-\sigma(z))$ with all other settings fixed gave about $1.0986123$ to both callbacks. Both `predict(output_margin=True)` calls returned the latter value. A probability metric on the second path must apply $\sigma$ once.

For a custom log link, choose a positive initial mean $m$, supply $\log m$ as the complete row margin and inspect the first callback. For metrics in response units, exponentiate the raw score once in the callback. For native prediction request `output_margin=True` and assign the same inverse transformation to one explicit serving step. Compare with ordinary prediction where available before choosing the caller's interface. [XGBoost model files](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/saving_model.html) do not record the link in a custom Python function. Save the rule and a test input with the model. Revisit selection if the metric used the wrong scale, even after correcting the service.

### 2.2 Reconstruct an ensemble prediction

Inspect the stored value in each reached leaf. Class distributions, individual tree logits and increments to a shared logit require different operations.

| Stored values and rule | Calculation | Expected result |
|---|---|---|
| Equal average of positive class probabilities | Align classes and average $0.51,0.51,0.01$. | $103/300$. At threshold $0.5$ the result is negative although two trees choose positive. |
| Independent logits $0,2$, averaged on the probability scale | $[\sigma(0)+\sigma(2)]/2$ | $0.690399$. Transforming the mean logit instead gives $0.731059$. |
| Three scaled increments $u_t=2/3$ added to $s_0=0$ | $\sigma(s_0+\sum_t u_t)$ | $0.880797$. Dividing the total increment by three gives $0.660756$. |

[scikit-learn 1.7.1 forest classifiers](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L921-L965) use the first rule. Match `classes_` to the class encoding of fitted trees, particularly when a tree's sample lacks a class. For boosting, determine where the learning rate enters each leaf. In the XGBoost 3.2.0 count example below with exact splits, summing exported leaves recovers the change from the initial score. Multiplying by the learning rate again changes the result. Check the converter separately if export moves coefficients outside the trees.

Record rounds **allowed, completed, selected, saved and used** as in [Chapter V §9.2](../boosting/delivery.md#92-distinguish-the-selected-completed-and-deployed-rounds). With ten allowed rounds, five completed and saved, and best index two where zero denotes the first completed round, a wrapper might give $(10,5,3,5,3)$ and the native interface $(10,5,3,5,5)$. In XGBoost 3.2.0 the [Python tree wrapper](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/sklearn.py#L1388-L1401) uses the first `best_iteration + 1` rounds by default when available. The [native interface](https://xgboost.readthedocs.io/en/release_3.2.0/prediction.html#early-stopping) defaults to the full model. For ordinary additive boosting, `iteration_range=(0, 3)` explicitly takes three rounds on either path with the upper bound excluded. Track trees separately when one round builds several trees in parallel or for multiple classes.

Verify that subsequent updates preserved earlier contributions before reconstructing a selected state from a prefix. In XGBoost 3.2.0, [normalization for Dropouts meet Multiple Additive Regression Trees (DART)](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/dart.html) can rescale previously dropped trees in later rounds. Restore the selected checkpoint or equivalent trees, weights and initial state. See [Chapter X §5.4](../fitting/stopping.md#54-what-if-later-rounds-change-earlier-tree-weights) for a reconstruction check. If reconstruction fails, evaluate the available prediction function as a replacement.

**Initial score scale and shape.** XGBoost 3.2.0 can estimate `base_score` from training labels for supported objectives. Since 3.1 it [defaults to a vector intercept](https://xgboost.readthedocs.io/en/release_3.2.0/parameter.html#learning-task-parameters). An explicit constant disables automatic estimation. Check saved values against class columns. A shared intercept cannot be assumed. Row-specific `base_margin` values use raw scores with matching class columns and [replace the global initial value](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/intercept.html).

For `count:poisson`, supply `base_score` on the mean scale and `base_margin` on the log scale. Exponentiate the resulting score. Supply required margins at training, validation and prediction, including after reload. In the check in [Chapter V §9.3](../boosting/delivery.md#93-reconstruct-offsets-and-tree-contributions-after-reload), $\log 2$ plus tree contributions of $\log 3$ gives 6. Omitting the margin with a global mean of one gives 3. Multiplying 6 by two again gives 12, as does correctly changing only the margin to $\log 4$. If the baseline also influences splits, first hold split inputs fixed to isolate the offset. Then regenerate inputs and check the entire procedure.

**Reported reload check.** In XGBoost 3.2.0, `xgb.train` fitted a single `float32` column $(0,1,2,3)$ with labels $(1,1,6,6)$ and margin $\log 2$ per `DMatrix` row. Five rounds used `objective="count:poisson"`, `base_score=1`, `tree_method="exact"`, `max_depth=1`, `eta=0.5`, `seed=7` and `nthread=1`. The test saved the model in JavaScript Object Notation (JSON) and loaded a new `Booster`. At $x=3$, it called `predict` with `iteration_range=(0,n)` and `output_margin` both enabled and disabled, first with the row margin and then without.

| Rounds | Raw score with offset after reload | Mean with offset before and after reload | Mean without offset after reload |
|---:|---:|---:|---:|
| 3 | 1.4461511 | 4.246738 | 2.123369 |
| 5 | 1.6095896 | 5.000758 | 2.500379 |

The first three right leaves contributed about $0.350000+0.254361+0.148643$. Adding $\log 2$ reproduces the three-round score. Without the offset the initial term is $\log 1$, halving the mean. Both identities and reload comparisons passed at absolute and relative tolerances of $10^{-6}$. The test specified both round counts manually. It involved neither early stopping nor refitting. If interfaces disagree, align margins and rounds before investigating precision.

### 2.3 Check labels, decision scores and probabilities

For the [scikit-learn 1.7.1 support vector classifier `SVC`](https://scikit-learn.org/1.7/modules/svm.html#scores-and-probabilities), compare `predict`, `decision_function` and `predict_proba` on the same request. With `probability=True`, internal cross-validation fits a binary probability mapping. Its 0.5 point can differ from the decision boundary. For multiple classes, default labels come from pairwise votes. Probability prediction transforms pairwise raw scores and couples pairwise probabilities into a distribution. The default decision function also converts scores to one-versus-rest form. Check the [binary sign convention](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/svm/_base.py#L538-L547), [wrapper tie rules](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/svm/_base.py#L782-L825) and [libsvm probability procedure](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/svm/src/libsvm/svm.cpp#L2918-L2945). See [Wu, Lin and Weng (2004, §4)](https://jmlr.org/papers/volume5/wu04a/wu04a.pdf#page=6) for coupling.

Return native labels when required. To minimize expected misclassification cost with equal error costs and credible probabilities, take the largest probability and apply the tie rule. For unequal costs, calculate each action's risk. At positive probability $0.4$ with false positive cost $1$, false negative cost $3$ and correct cost zero, predicting positive costs $0.6$ in expectation and predicting negative costs $1.2$. When rules disagree, check the active rule and class mapping first. Assess probability reliability independently. Internal cross-validation alone cannot establish compliance with group, time and selection restrictions.

**Reported cost change at fixed scores.** For integers $-6,-5,\ldots,3$, set the label to 1 for $x\ge0$ and 0 otherwise. With `SVC(kernel="linear", C=1, tol=1e-9, probability=True, random_state=0)`, at $x=-0.49$ the decision score was $0.01$, `predict` returned 1 and the positive probability was about $0.491968$. Under equal costs this probability favors 0. Doubling the cost of a false negative relative to a false positive gives a threshold of $1/3$ and favors 1. Neither the predictor nor the mapping changed.

**Reported interface check on a second sample.** With one `float64` column $0,1,2,3,4,5$, labels $0,0,0,0,1,1$ and scikit-learn 1.7.1 `SVC(kernel="linear", C=1, probability=True, random_state=7)`, the decision function at $x=3.75$ gave $0.25$. The label was 1 and probabilities were $(0.51065229,0.48934771)$ in order $(0,1)$. Maximum probability favors 0. With false negative cost two and false positive cost one, the risks of 0 and 1 are about $0.9787$ and $0.5107$, favoring 1. Six observations reveal interface differences without establishing future reliability.

## 3. Recover the target quantity

### 3.1 Distinguish the log of a mean from the mean of a log

For a request with information $X=x$, determine where training applied the transformation. If the score estimates $\log E[Y\mid x]$, exponentiation gives the fitted conditional mean. If it estimates $m(x)=E[\log Y\mid x]$ for $Y>0$, write $\epsilon=\log Y-m(x)$. When the expectations exist,

$$
E[Y\mid x]=\exp(m(x))\,E[\exp(\epsilon)\mid x].
$$

The second factor matters. If $\log Y$ takes $-\log 2$ and $\log 2$ with equal probability, its mean is zero but the original mean is $1.25$. A constant response of one also has mean log response zero. The score alone cannot distinguish these cases.

[Chapter II §7.2](../targets/scale.md#72-what-else-do-you-need-to-recover-the-mean-from-a-log-scale-fit) covers estimation of this factor. For conditionally normal errors of mean zero and variance $v(x)$, use $\exp(v(x)/2)$. Under transformed linear regression with independent, identically distributed errors, [Duan (1983, §3)](https://doi.org/10.1080/01621459.1983.10478017) estimates a common factor by averaging exponentiated fitted residuals. For an interpolating predictor this gives one regardless of the correction needed on new cases.

**Check the factor independently.** Freeze $\hat m$. On eligible independent observations inspect $Y_i/\exp(\hat m(x_i))$ by fitted value, group and other predictors of dispersion. This ratio also reflects systematic error in the actual fit. Share a multiplier only if the conditional mean of the ratio is stable. Otherwise compare conditional correction with direct mean fitting on a separate original-scale sample. [Manning and Mullahy (1999, §II.B)](https://www.nber.org/system/files/working_papers/t0246/t0246.pdf) show how changing residual distributions can invalidate a common correction. For $\log(1+Y)$ recover the mean of $1+Y$ before subtracting one. If a few large residuals dominate, check tail support and uncertainty first.

For a median or other lower quantile, confirm the fitted level. At levels strictly between zero and one, the lower quantile is the smallest value at which cumulative probability reaches the level. Continuous strictly increasing transformations preserve this correspondence under inversion. See [Hosseini (2010, Theorem 3.1)](https://arxiv.org/pdf/1004.0533#page=6). Exponentiate a fitted log median directly. Substituting the conditional log mean for the lower median requires evidence of equality, such as symmetry with a unique median. The symmetric two-point example has lower log median $-\log 2$ and mean zero.

### 3.2 Restore reference values and units

Use the reference version available at the original request. Given known $b$, add $b$ to the conditional mean of $Y-b$. For $b>0$, multiply the conditional mean of $Y/b$ by $b$. Both identities require conditioning on $b$. Apply §3.1 to a mean log ratio. If a log-link mean model already contains offset $\log b$, the inverse link includes the multiplication.

For an hourly rate $r$ and known exposure $e$ hours, proportionality of expected counts to exposure gives expected count $er$. A log-link count model with offset $\log e$ returns the count mean after inversion. Check the interface scale. The [statsmodels 0.15.0 `GLM.predict` interface](https://www.statsmodels.org/v0.15.0/generated/statsmodels.genmod.generalized_linear_model.GLM.predict.html) takes positive exposure in original units and [computes its logarithm](https://www.statsmodels.org/v0.15.0/_modules/statsmodels/genmod/generalized_linear_model.html#GLM.predict). New `exog` causes the interface to ignore training offsets and exposures. Resupply each applicable term once. For unknown future exposure, estimate the conditional expectation of the product or model the total directly. Multiplying two conditional means omits conditional covariance.

**Check proportionality.** Change $b$ while holding other raw inputs fixed and regenerate all derived columns. If proportionality is required, the final mean divided by $b$ must stay constant for positive $b$. A free term that uses a ratio containing $b$ can violate proportionality despite a fixed offset coefficient. Return zero at zero exposure only if the observation process rules out events. For missing, stale or late references, use a separately justified fallback in the same units or return the agreed unavailable status. Retain these requests in evaluation. If a number is mandatory and no valid path exists, the design is infeasible.

**Check incomplete coverage.** For the weekly batch duration comparison in [Chapter I §7.5](../selection/comparison.md#75-apply-the-criteria-to-two-selection-problems), match the information supplied to direct prediction and correction. Restore each weekly model, scheduler version and derived input. For mean absolute error, adding the available estimate to the conditional median residual recovers the conditional median duration. For late estimates, use a verified direct predictor restricted to available fields. Include these requests and unseen variants in next month's comparison. Measure errors in original units and record response times. If the scheduler stops producing estimates, retrain on duration directly or establish a replacement reference from its own history.

### 3.3 Use the group history available at the cutoff

Let $H$ be eligible group history. Fix the fitted population parameters. Let $\eta$ include the fixed part of the score and any offset, $z$ denote the random effects design vector and $b$ now denote the group effects. With inverse link $h$ and conditional distribution $F(db\mid x,H)$, distinguish three predictions.

| Required prediction | Calculation |
|---|---|
| Set group effects to zero | $h(\eta)$ |
| Condition on a specified estimate $\hat b$ | $h(\eta+z^\top\hat b)$ |
| Average the response mean over the conditional distribution of group effects | $\int h(\eta+z^\top b)\,F(db\mid x,H)$ |

Follow [Chapter VIII §4.5](../specialized/groups.md#45-predict-for-established-groups-new-groups-and-groups-with-fresh-history) and replay known groups, new groups and failed history lookups separately. For a known group, reconstruct the conditional distribution from eligible history. Include each new observation once and distinguish a posterior mean from a mode. For a new group, use the distribution conditional on covariates in the target population. Sampling requests can give larger groups more weight. Verify whether the new-group rule applies when a known group's history cannot be retrieved.

For the log link and $b\mid x,H\sim N(m,V)$, the normal exponential moment gives the integrated mean

$$
\exp\!\left(\eta+z^\top m+\tfrac12 z^\top Vz\right).
$$

For a random intercept and slope evaluated at $t$, the variance term is $V_{00}+2tV_{01}+t^2V_{11}$. Use covariance from the distribution being integrated. See [Johnson (2014, Equation 7)](https://doi.org/10.1111/2041-210X.12225). Preserve dependence among multiple group effects on a request. If population parameters are also integrated out, draw them jointly with group effects.

**Numerical check.** Take $\eta=0$, $z=1$ and a normal group effect with conditional mean $\log 2$ and variance $2\log 2$. Using the conditional mean as the point estimate gives $1,2,4$ in table order. Without history, use $N(0,2\log 2)$ with variance as the second parameter. Expect $1,1,2$. Verify both paths after reload.

For a logit link, use numerical quadrature or average probabilities over draws. Increase nodes or draws until predictions and actions stabilize. [Pavlou et al. (2015, Table 1)](https://doi.org/10.1186/s12874-015-0046-6) simulated binary outcomes with training observations from 20 centers. Setting group effects to zero and integrating them gave marginal calibration slopes of $0.788$ and $0.977$ at intraclass correlation $0.30$, and $0.948$ and $0.970$ at $0.05$. This comparison of marginal predictions under a specific simulated structure does not identify a general switching threshold.

### 3.4 Verify sampling and loss weights before recovering probabilities

[Chapter II §5.4](../targets/selection.md#54-when-can-you-recover-binary-probabilities-from-scores-fitted-after-sampling) addresses binary sampling. When tracing changes under [Chapter X §11.1](../fitting/release.md#111-start-at-the-first-dependency-that-changes), identify the sampling and weighting rules used by the actual fit. For mutually exclusive classes, let $p_k(x)$ denote the desired source population posterior, $a_k(x)$ the inclusion probability for class $k$ and $w_k(x)$ its loss weight. Assume $x$ is available at prediction time and these factors capture all changes in relative contribution. At fixed $x$ the expected weighted log loss is proportional to $-\sum_k a_k w_k p_k\log q_k$. Minimization over nonnegative probabilities summing to one normalizes these coefficients. For positive inclusion probabilities and weights, let $d_k=a_kw_k$. Then

$$
q_k^*=\frac{d_k p_k}{\sum_j d_jp_j},
\qquad
p_k=\frac{q_k^*/d_k}{\sum_j q_j^*/d_j}.
$$

For binary probabilities strictly between zero and one, subtract $\log(d_1/d_0)$ from the optimum log odds. Common factors cancel. Inverse retention weights may already cancel sampling. If a calibrator learned target event frequencies directly from sampled-model scores, give it scores in their original form. A second odds correction changes the population represented.

[He et al. (2014, §§6.2–6.3)](https://doi.org/10.1145/2648584.2648589) describe recovering click probabilities after downsampling negatives. Keep all positives and one quarter of negatives with unit loss weights. A sampled probability $1/2$ then corresponds to $1/5$ in the population. Resampling at the same rates recovers $1/2$. Weighting each retained negative by four instead cancels the sampling factor, so an optimum of $1/2$ then represents a population probability of $1/2$. In a region retaining half the negatives, the same unweighted sample score gives $1/3$. A common log-odds adjustment requires a common effective odds multiplier.

These identities assume an unrestricted population optimum. [Caplin, Martin and Marx (2022, Proposition 2 and Corollary 1)](https://arxiv.org/pdf/2205.04613#page=7) give binary weighting and invertibility conditions. [Fithian and Hastie (2014, §2.2)](https://doi.org/10.1214/14-AOS1220) explain why an intercept adjustment can fail under logistic misspecification. Verify on independent target observations by event rate, score range and decision boundary. For unknown inclusion rates, unsupported classes, a different loss or incompatible rules within one fit, recover the missing design facts, fit and verify a mapping with representative labels or revise fitting. Changes planned for future training leave current scores unchanged. If only evaluation sampling changes, review evaluation weights and uncertainty.

### 3.5 Distinguish class prior shift from training selection

For a fixed score vector $S$, write $r_k(S)=P_s(Y=k\mid S)$ in source population $s$. If the conditional distribution of scores within each class remains unchanged in target population $t$ and every target class has source support, Bayes' rule gives

$$
P_t(Y=k\mid S)=
\frac{r_k(S)\,\pi_{t,k}/\pi_{s,k}}
{\sum_j r_j(S)\,\pi_{t,j}/\pi_{s,j}},
$$

Here $\pi_{u,k}$ is the proportion of class $k$ in population $u$. This recovers the posterior given retained scores. Recovering a posterior given all original features requires sufficient information about those features. Match prior ratios to the populations actually represented at input and output. Exclude changes already absorbed by calibration. See [Alexandari et al. (2020, §2.2)](https://proceedings.mlr.press/v119/alexandari20a/alexandari20a.pdf#page=3).

**Check identifiability.** A constant predictor gives the same score distribution in every class. Any class mix can generate those unlabeled scores. Sufficient conditions for consistency of maximum likelihood under label shift include source calibration of the complete probability vector and linearly independent class-conditional score distributions. See [Garg et al. (2020, Proposition 1 and Theorems 1–2)](https://proceedings.neurips.cc/paper/2020/file/219e052492f4008818b8adb6366c7ed6-Paper.pdf). With weak discrimination, test sensitivity to small perturbations and verify prevalence independently. After labels mature, check within-class distribution stability. Changes in routing or eligibility within a class also require this check before adjusting priors. The fraction predicted positive alone cannot justify adjustment.
