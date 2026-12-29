# Correct a reference or fit directly

Chapter II · [§1–2](estimand.md) · [§3–4](contributions.md) · [§5](selection.md) · [§6–7](scale.md) · **§8–10**

Compare on the same information. Specify what to do when the reference is missing. Use §§9–10 to check and document a selected objective.

[8. Decide whether to predict directly or correct a reference estimate](#8-decide-whether-to-predict-directly-or-correct-a-reference-estimate) · [9. Verify the objective before committing to full training](#9-verify-the-objective-before-committing-to-full-training) · [10. Record the training objective and conditions for reassessment](#10-record-the-training-objective-and-conditions-for-reassessment)

Mean absolute error (MAE).

## 8. Decide whether to predict directly or correct a reference estimate

### 8.1 Hold available information fixed across candidates

Let $b$ denote the reference estimate actually available when the request arrives, and $Z$ the remaining eligible inputs. For requests with a reference, set $X=(Z,b)$. First measure how well $b$ performs without adjustment. Then let the direct and correction models use the same $X$. Otherwise, access to additional information may explain an apparent gain, obscuring the value of the correction itself.

| Approach | Fit and final prediction | Conditions and main limitations |
|---|---|---|
| Keep the reference estimate | No fit. Report $b$. | The reference already meets requirements and the evidence for adding a model is insufficient. |
| Predict directly | Fit $Y$ and report $f(Z,b)$. | The model determines how much to rely on $b$ as an ordinary feature. To eliminate the upstream dependency, also fit $f_0(Z)$ separately. |
| Add a correction | Fit $Y-b$ and report $b+h(Z,b)$. | Errors vary mainly in original units, or the reference trend needs to be preserved. Check that corrected predictions stay within the permissible range. |
| Multiply by a correction | For positive references, fit a ratio and report $b\,r(Z,b)$. | Relative bias is fairly stable and the denominator has a reliable positive lower bound. Derive training weights from the final loss. |
| Fix an offset on the link scale | Fit the original response subject to $g(\mu)=o(b)+h(Z,b)$. | You have grounds for fixing the coefficient of the reference term on this scale. Supply an offset with the same meaning at prediction time and apply the correct inverse link. |

These designs can overlap. With an identity link, an offset can implement an additive prediction. With a log link, it can implement a multiplicative mean model. Specify both which prediction functions the model can represent and the scale on which it penalizes errors.

### 8.2 When is an additive correction just a reparameterization?

Suppose the scoring rule uses a residual loss $L(y-\widehat y)$. For an additive prediction,

$$
L\{y-[b+h(X)]\}=L\{(y-b)-h(X)\}.
$$

This identity holds for squared, absolute, quantile, and Huber residual losses. With the same eligible information, conditional means and quantiles also shift by the known $b$. If you must clip the final result to be nonnegative, score the clipped output. The identity above describes the prediction before clipping.

Compare a linear direct model $f(Z,b)=a(Z)+\alpha b$ with an additive correction $b+h(Z,b)=b+a(Z)+\beta b$. Then $\alpha=1+\beta$. If the two specifications allow the same $a$, the reference coefficients are unrestricted, and you translate penalties and constraints equivalently, both can yield precisely the same set of optimal predictions.

If instead you apply the same zero-centered quadratic penalty to the coefficient estimated in each fit, the direct model penalizes $\alpha^2$ and the correction model penalizes $(\alpha-1)^2$. The first shrinks the reference coefficient toward 0 and the second toward 1. Excluding $b$ from $h$ fixes the coefficient at 1 given $Z$, a stronger restriction. If $h$ is a tree with constant leaf values, $b+h$ can still follow variation in $b$ within each leaf. These differences can change which form best suits the data.

If you suspect only a common bias in the reference, test a constant correction first. Use the weighted mean of the training residuals for squared loss and their weighted median for absolute loss. If this simple correction removes most of the bias, a more complex correction must demonstrate additional value at the same prediction times.

### 8.3 How multiplicative correction reweights errors in original units

Suppose $b>0$. Write $v=y/b$ and let the final prediction be $br$. For a positively homogeneous residual loss satisfying $L(cu)=c^kL(u)$ for $c>0$,

$$
L(y-br)=b^kL(v-r).
$$

To reproduce each original-scale loss when fitting ratios, convert the weights accordingly. Let $a_i$ denote the intended record weight.

| Original-scale objective | Equivalent data term on the ratio scale | Consequence of fitting ratios with equal weights |
|---|---|---|
| Squared error | $a_i b_i^2(v_i-r_i)^2$ | Implicit factor $1/b_i^2$ on original-scale squared error |
| Absolute error | $a_i b_i\lvert v_i-r_i\rvert$ | Implicit factor $1/b_i$ on original-scale absolute error |
| Quantile loss | $a_i b_i\rho_\tau(v_i-r_i)$ | The same absolute deviation in a given direction has more influence at smaller reference values. |
| Poisson mean loss | $a_i b_i d(v_i,r_i)$ up to a model-independent term | The relative contributions of different ranges of $b_i$ change (§6.3). |
| Half the Tweedie or Gamma unit deviance from §7.3 | $a_i b_i^{2-\xi}L_\xi(v_i,r_i)$ | The implicit factor is $b_i^{\xi-2}$, which equals 1 for Gamma deviance. |

The last column assumes the $a_i$ are equal or retained separately. To obtain the last row, substitute $t=bz$ in the integral in §7.3. This gives $L_\xi(y,br)=b^{2-\xi}L_\xi(y/b,r)$. Here $b$ is the known reference value. Keep it distinct from the predicted mean that changes during model fitting.

Because $b$ is positive and known given $X$, you can convert ideal conditional means and quantiles by multiplying or dividing by $b$. **Equal weighting on the ratio scale can still change the fit because the same parameters typically approximate relationships across many different reference values.** Omitting $b$ from the inputs when fitting ratios changes the conditioning information as well.

Huber loss with a fixed threshold has no single degree of homogeneity. If threshold $k$ must retain its meaning in original units, then $H_k(y-br)=b^2H_{k/b}(v-r)$. For varying $b$, an implementation supporting just one global threshold cannot reproduce this transformation exactly through sample weights alone. You can compute the loss directly on the original scale instead.

### 8.4 Choose between a fixed offset and a ratio response

If $b>0$ is an existing mean estimate and you want to preserve its multiplicative form through a log link, use

$$
\log\mu(X)=\log b+h(X),\qquad \mu(X)=b\exp\{h(X)\}.
$$

The coefficient on $\log b$ is fixed at 1. If $h$ can also use $\log b$, the overall effect may still vary with $b$. To guarantee that the mean is proportional to $b$ conditional on other information, let the correction depend only on $Z$ and verify that derived columns do not reintroduce $b$. Under Poisson mean loss, fitting counts with offset $\log b$ and fitting $Y/b$ with weight $b$ give equivalent data terms up to a constant. Applying squared loss directly to $\log(Y/b)$ targets the conditional mean of the log ratio and excludes zero responses. Use §7 to assess whether you can recover the original-scale mean.

If $b=0$, any finite multiplicative correction gives zero. Justify this constraint only if the task definition guarantees a zero outcome in that case. If $b$ can be tiny, negative, or a missing-value placeholder, compare direct prediction on the original scale with additive correction first. Flooring the denominator changes the meaning of the reference and the weighting of errors. Test it as a separate candidate.

[Hu et al. (Uber, 2022, DeeprETA, §3–5, Equations 3 and 13–14, and §6.2)](https://arxiv.org/abs/2206.02127) used a routing engine's time estimate as an input and predicted a correction. Their asymmetric Huber loss applied to the final error in travel time. They evaluated MAE, median absolute error, and the 95th percentile of absolute error separately. The transferable lessons are to retain a useful upstream estimate, define training errors according to the costs of use, and check tail performance separately. Reporting the 95th percentile of absolute error does not imply fitting the conditional 0.95 quantile of travel time. This system also provides no general reason to prefer residual learning for a particular conventional model.

### 8.5 Evaluate late or missing references

Keep the reference generation time, version, and actual availability time in historical records. If an upstream learner supplies the reference prediction used to define the correction target, exclude the predicted record's outcome from that upstream fit. Prefer values saved at the original prediction time. When reconstruction is necessary, generate eligible predictions using historical information cutoffs and data partitions. If the reference comes from a later revision of the upstream system, specify which version the comparison evaluates.

| Reference status when a request arrives | Feasible response | Evidence to report separately |
|---|---|---|
| Available within the time limit | Compare keeping the reference, direct prediction with access to it, and corrected prediction. | Final errors on the same requests, added latency, and update costs |
| Missing, late, or incompatible on some requests | Use a model independent of the reference or another permitted response for those requests. | Coverage, quality on fallback requests, and end-to-end latency including the wait and fallback |
| Unavailable for all requests | Eliminate direct and correction models that depend on it. Refit on the remaining inputs. | Whether the output and quality requirements remain achievable, and which missing information is irreplaceable |

A predictor with the reference column removed can still use the reference to route requests or produce a backup. To measure dependence on the entire source, disable all such uses and test failures as well as normal requests. Keep the same backup for a comparison of predictor inputs alone and describe that narrower claim.

If references go missing mostly on difficult requests, assess the fallback on the population it actually serves. Choose between training the fallback on all observations and training it only on the missing-reference subset. Consider the size of that subset and how closely its conditional relationships resemble those in the full sample. Do not fill historical inputs with references that arrived later.

> **Review example. Predicting batch duration with weekly updates**
>
> Predict before work begins. Evaluate all eligible batches starting in the next calendar month. Weight batches equally and score the absolute difference between actual and predicted durations. The scheduling system provides a reference duration $b$. Define a *variant* as a combination of product specification and process route. Mark a batch as an unseen variant if its combination did not occur in the training window for that prediction.
>
> When $b$ is available, compare $b$, direct median regression, and residual median regression using the same information. If $b>0$ and you fit a duration ratio, weight the absolute ratio error by $b$ to preserve MAE in the original units. When $b$ is late, include waiting time and use a prediction independent of $b$ after timeout. If the upstream system will stop supplying $b$, evaluate a complete alternative that relies only on the remaining inputs.
>
> At each weekly update, group historical batches by start time. Build a comparator from periods with complete follow-up and final durations. Selecting only completed batches from recent periods favors short durations. Report the share of unfinished batches in each period. To use unfinished records, retain follow-up times and completion indicators as in §5.2 and choose an objective for right-censored data. Elapsed time cannot stand in for final duration. Reproduce the model and reference versions actually in effect for each week's predictions.
>
> Once outcomes for the full month's batches are final, sum the absolute errors of the predictions actually delivered and divide by the total number of batches. Report counts and MAE separately for unseen variants and fallback requests, along with update time and prediction latency. If weekly batch counts differ, a simple average of weekly MAEs gives low-volume weeks disproportionate influence. This example specifies the comparison. The choice still depends on independent results for the same requests.

## 9. Verify the objective before committing to full training

### 9.1 Check the implementation on small problems with analytic solutions

On the same labels, check constant predictions first, then predictions for a few known inputs, and finally the full candidate model. Constant predictions verify the meaning of the loss and weights. Known inputs let you check response transformations and reconstruction. Use the full model to assess actual gains. If either of the first two checks fails, trace the data and formulas first.

| Check | Independently calculable result | Inspect first if the implementation disagrees |
|---|---|---|
| Squared loss with only an unpenalized intercept | $\sum_i w_i y_i/\sum_i w_i$ | Sample filters, label units, and whether intercept and weights took effect |
| Tweedie or Gamma regression with a log link and only an unpenalized intercept | For observations in the required domain and a positive weighted mean, the response-scale prediction is the weighted arithmetic mean. The intercept is its logarithm. | Accidental log transformation of the response, zeros passed to a Gamma model, or duplicate weighting |
| Constant quantile prediction | In the weighted empirical distribution, the fraction strictly below the prediction is at most $\tau$ and the fraction at or below it is at least $\tau$. | Direction of underprediction and overprediction, ties, quantile level, and interpolation |
| Binary log loss with only an unpenalized intercept | If each class has positive total weight, the probability is $\sum_i w_i y_i/\sum_i w_i$. | Class order, automatic class weights, and whether the output is a probability or a raw score |
| Common rate with count prediction $e_i r$, positive exposure, and no additional weights or penalties | Poisson count loss yields $\sum_i n_i/\sum_i e_i$. Squared count loss yields $\sum_i e_i n_i/\sum_i e_i^2$. Check the boundary when the total count is zero. | Duplicate exposure, inconsistent units, or failure to supply new exposure at prediction time |
| Additive correction with fixed reference values | Verify $\widehat y_i=b_i+\widehat h_i$ for each record, then recompute errors from the original response. | Reference omitted or added twice, wrong reference version, or additional clipping |
| Offline and online predictions for the same request | With matching versions of inputs, model, and postprocessing, the final units and class identities agree and numerical values match within the agreed tolerance. | Input snapshots, order of inverse transformations, sampling shift, fallback, and output format |

**Arithmetic checks.** Suppose the positive probability before sampling is $0.02$. Retain all positives and a fraction $0.1$ of negatives, then give positives five times the weight of negatives. Under the conditions in §5.4, the ideal training probability is $0.1/(0.1+0.098)\approx0.50505$. The inverse transformation should recover $0.02$. Correcting for sampling alone leaves the effect of class weighting in the output. These numbers check the order of operations. They are illustrative and give no estimate of an actual event rate.

Now take $y=4$, $b=2$, and $r=1.5$. Absolute error is 1 in original units and 0.5 on the ratio scale, requiring a multiplier of 2. Squared error is 1 in original squared units and 0.25 on the ratio scale, requiring a multiplier of 4. For this record, a single multiplier cannot recover both original losses.

### 9.2 Check the statistical interpretation on independent predictions

**Independent evaluation must also represent the target population.** Prefer an independent sample drawn according to the target definition, with final labels. If the evaluation set was also sampled, compute group proportions, residual means, and count totals using its own sampling design and the target unit of contribution. Training class weights that encode misclassification costs are generally inappropriate for checking probabilities in the original population. The empirical summaries below assume representative, equally weighted records.

After constant-only checks pass, assess the conditional relationships. Let $a(X)$ be the delivered prediction. Prespecify a region $B$ using information available at prediction time or the predictions themselves. Examine the following necessary conditions as applicable.

| Claimed output | Check within region $B$ | Also report |
|---|---|---|
| Conditional mean | $\mathbb E[Y-a(X)\mid B]=0$ | A mean-consistent score, cumulative error, and group bias |
| Conditional quantile | $P(Y<a(X)\mid B)\le\tau\le P(Y\le a(X)\mid B)$ | Average quantile loss at that level and both coverage proportions |
| Multiple quantiles delivered together | Check adjacent levels within each request. Measure the share of requests with any crossing and the largest inversion. | Loss and coverage at each level and the final weighted metric, before and after correction |
| Ordinal category probabilities | Exceedance probabilities lie in $[0,1]$ and do not increase with category. Differenced class probabilities are nonnegative and sum to 1. | Observed exceedance frequencies at each boundary, errors in categories crossed, and actual decision cost |
| Event probability | Compare event rates and average predicted probabilities among requests with similar predicted risks. | Log or Brier loss, event counts, and costs in the decision range |
| Rate per unit of exposure | Compare $\sum_{i\in B} n_i$ with $\sum_{i\in B}e_i\widehat r_i$. | Count errors, total exposure, and bias by exposure level |
| Conditional prediction with fallback | Check the corresponding target separately for primary and fallback predictions. | Share of requests using each path and the original metric recomputed over all requests |

The table assumes $P(B)>0$ and existence of the required moments. For finite samples, report each group's denominator, independent sources, and uncertainty. Frequent ties in the labels and scarce tail events can make diagnostics imprecise. Satisfying these relationships in groups formed solely by predicted value cannot establish correctness conditional on all inputs. See [Gneiting and Resin (2023, §2)](https://doi.org/10.1214/23-EJS2180) on regression diagnostics and conditional calibration.

**Attribute changes only as far as the comparison supports.** Hold inputs, eligible labels, data partitions, and output definitions fixed. To estimate the effect of changing the loss at a given configuration, also match the regularization and stopping settings where their meanings agree. Then compare the complete procedures after selecting appropriate regularization and stopping rules for each loss. If you change the representation, training window, and recovery method together, the evidence may favor a complete candidate without identifying any one loss as superior.

If the available supervision cannot identify the target, a required denominator is unavailable at prediction time, or recovery relies on unverifiable distributional assumptions, further capacity tuning is unlikely to help. State which additional labels, conditioning information, or comparison design you need. If you have verified the target and recovery procedure and errors persist only under the restricted function class, investigate representation, capacity, or fitting.

## 10. Record the training objective and conditions for reassessment

Before implementation, you should be able to trace any eligible record to its contribution to training and any prediction to the statistic it represents. Use the following table for review.

| Record | What a reviewer must be able to verify |
|---|---|
| Unit of prediction and population | Who receives the prediction and when, whether requests, entities, or periods are scored, and how the target and training populations differ |
| Conditioning information and supervision | Permitted inputs, lead time, outcome window, when labels become final, unknown items, and inclusion rules |
| Prediction target | Statistic, units, domain, quantile levels and ordering constraints, class order, cost matrix, and selection rule for nonunique optima |
| Individual contribution | Formula converting the original outcome to the training response, individual loss, weight sources, inclusion rates, within-group denominators, and global normalization |
| Actual optimization problem | Function class, link function, output domain, fixed offset, penalty scale, and its relationship to sample weights |
| Prediction recovery | Order of operations from raw score to final output, additional distributional information, exposure or reference required, and what to do when unavailable |
| Evaluation weights | Sampling design for the evaluation population, contributions within and across groups, aggregation order, final denominator, and differences from training weights |
| Verification evidence | Constant solutions, record-level arithmetic checks, independent results, key subgroups, comparable alternatives, and label and output versions |
| Conditions for revision | Which discrepancy would invalidate the current interpretation, which independent evidence is missing, and which fitted quantities require reestimation |

When misclassification costs change, check the action rule first. When sampling probabilities, the reference version, exposure definition, or target population change, rederive the affected training terms and recovery formulas. If the required statistic changes, return to §1 and check whether the supervision supports it. Reuse the existing fitted state and evaluation conclusions only while their underlying assumptions and evidence still hold.

Once you have specified the target, consult [Chapter III](../inputs/availability.md) for input semantics and structural constraints. [Chapter IV](../linear/fit.md) covers linear and generalized linear models, [Chapter V](../boosting/updates.md) gradient-boosted trees, [Chapter VI](../forests/fit.md) random forests, [Chapter VII](../neighbors/reference.md) neighbor-based predictors, and [Chapter VIII](../specialized/selection.md) specialized models. [Chapter X](../fitting/selection.md) discusses the order of fitting, refitting, and updating. [Chapter XI](../predictions/recover.md) addresses final prediction and calibration. If the checks reveal bias of uncertain origin, follow the diagnostic guidance in [Chapter XII §1.3](../diagnosis/triage.md#13-find-the-first-comparison-by-symptom).

**Before settling on the training objective, answer four questions.**

1. Why is a record eligible for training, and how much loss does it contribute?
2. What quantity should the model fit in the ideal population, and what can it fit under the current restrictions?
3. What must you know to turn the fitted result into the required answer?
4. What observation would force you to abandon or revise this interpretation?
