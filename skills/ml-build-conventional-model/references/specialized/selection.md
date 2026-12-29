# Justify a specialized estimator

Chapter VIII · **§1** · [§2](additive.md) · [§3](factors.md) · [§4](groups.md) · [§5](kernels.md) · [§6](rules.md) · [§7](review.md)

Identify a specific limitation of the closest core model. Check the required inputs and the cases on which additional structure should matter.

**Before choosing a specialized model, identify the requests on which the current method fails. Specify which observations the new structure lets those requests draw on, or which predictions it rules out.** These decisions determine what to compare and what evidence would justify dropping the more complex model.

For example, two familiar field values may never have appeared together. An explicit cross has no direct observations for this combination. A low-rank model can estimate its effect from other combinations. That evidence disappears if one value has no history at all. The matrix completion study in §3.5 uses public images of handwritten digits. Adding eight-dimensional factors reduced root mean squared error (RMSE) from 4.23 to 3.23 for unseen pixel positions in familiar images. On entirely new images, setting the new image parameters to zero increased error from 4.32 to 4.86. Changing how the model handles new images can reverse the overall choice while leaving every prediction for familiar images unchanged.

## 1. When to change the model structure

### 1.1 Express the unresolved problem as a testable requirement

Start with one actual prediction request. Establish the prediction time, visible raw fields, and labels available by then. Specify the required output, such as a conditional mean, a class probability, or an action that minimizes expected cost. List the evaluation units and weights separately. Record each training observation's loss weight and explain whether it corrects for sampling, represents multiplicity or exposure, or encodes cost. When a specialized implementation lacks support for these weights, check for an equivalent transformation. Exclude it if it cannot recover the required estimand. Sampling a group uniformly and then a record uniformly within that group usually targets a different quantity from uniform sampling over all records. For decisions, specify the permitted actions and mandatory exceptions.

Apply constraints to the **complete prediction procedure**. Let $x$ denote raw input, $H_t$ the history available at time $t$, and $z=\phi(x,H_t)$ the representation. The model produces a score $s=f(z)$. An inverse link, calibration, fallback, or rules may convert it to a delivered value $a$. If two raw fields must never interact, first inspect $\phi$ for their ratio, joint encoding, or grouped statistics. Specify whether the restriction applies to $s$ or $a$. If there is a budget for acquiring fields, inspect which fields a fallback actually reads. Checking fitted coefficients or tree input columns alone cannot establish compliance.

**Rule out information gaps first.** Any deterministic predictor returns the same value for identical visible inputs and histories. No tree depth can enforce opposite mandatory actions on two such records. Different observed responses alone warrant measuring conditional variation and remaining systematic patterns. They do not establish a contradiction. Check whether encoding merged distinct values, history was truncated, or labels had yet to mature before changing the model.

### 1.2 Hold simpler methods to the same requirements

Choose a deployable alternative reasonably adjusted for the current errors. Establish what information each method may use before comparing how it uses that information. A current method that violates a new hard constraint can still help estimate the cost of compliance. Use a feasible comparison when deciding whether to switch.

| Observation | Comparison to test the explanation | Finding that changes the next step |
| --- | --- | --- |
| Residuals curve with one field | Give its main effect more flexibility while holding other inputs fixed | Defer interactions if the conditional residual pattern disappears |
| Errors are large for rare combinations | Count each value separately, their co-occurrences, and their connections to other values | Improve information sharing and fallback first if errors concentrate on entirely new values |
| Predictions are stable for large groups and erratic for small ones | Fix the shared prediction. Compare no correction, group means, and shrunken means on the same residuals | If matching penalties makes the results identical, any further value must come from parameter estimation, other structure, or update capabilities |
| Changing the similarity model reduced error | Compare estimation rules on the same representation and similarity. Separately change the scaling with the estimator fixed. | If scaling alone matches the gain, keep the rescaled baseline as the comparator. Check whether the new estimator adds value at that scale before attributing the gain. |
| A small tree exceeds the error limit | Verify a feasible tree by hand or calculate search bounds on a small candidate set | A feasible tree refutes insufficient capacity. A claim of infeasibility requires a valid lower bound |

**Match the comparison to the decision.** To choose a procedure, compare feasible alternatives on the same requests. Give each suitable parameters, stopping rules and fallbacks. Reuse a project comparison that already answers this question. A gain for the whole procedure can justify a switch without identifying its cause.

If the recommendation depends on a specific explanation, use the table to choose a comparison that separates it from a plausible alternative. Hold the sample, representation, loss units and unrelated settings fixed where possible. A fixed setting can disadvantage one method, so use that result only for the question it isolates ([Chapter I §7.3](../selection/comparison.md#73-match-the-comparison-to-the-question)).

### 1.3 Reproduce the evidence available when the request arrives

Split data to match future use. Learn vocabularies, knots, candidate interactions, group variances, distance scales, and pruning paths within each fitting set. Observations used for selection cannot provide independent confirmation. For an existing group's next record, use its history up to the prediction time. For the first record of a new group, hold out the entire group. Reproduce both paths if both occur and keep requests that have no match or require fallback. Check whether holding out groups removes entire ranges of values from training. If deployment only requires interpolation, this test also evaluates extrapolation. See [Roberts et al. (2017)](https://doi.org/10.1111/ecog.02881).

For additive losses, partition target requests into mutually exclusive, exhaustive strata $s$ with target shares $\pi_s$. Let $A$ be the comparator and $B$ the candidate. Let $\ell_{Ai},\ell_{Bi}$ denote their losses on the same request and $v_i$ the nonnegative within-stratum evaluation weight. When each target stratum contains observations with positive weight, estimate the mean improvement as

$$
\widehat\Delta=\sum_s\pi_s\widehat\Delta_s,\qquad
\widehat\Delta_s=
\frac{\sum_{i\in s}v_i(\ell_{Ai}-\ell_{Bi})}{\sum_{i\in s}v_i}.
$$

Positive values favor $B$. Once $\pi_s$ sets the proportions, avoid weighting strata again by their validation counts. If a target stratum lacks independent observations, report the covered population and its share separately. Where bounds on the missing stratum's loss difference are available, multiply them by its target share and include them in overall bounds. For RMSE, pool squared errors across strata first and take the square root separately for each method. Ranking metrics and tail latency usually require reconstructing the target sample or load and recomputing the statistic.

Fix stratification criteria before changing candidates. Methods may deem different requests adequately supported. First compare both on the same requests. Then report performance when neither falls back, when only one does, and when both do. This exposes the effect of changing coverage.
