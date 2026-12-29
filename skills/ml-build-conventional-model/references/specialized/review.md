# Decide whether to retain a specialist

Chapter VIII · [§1](selection.md) · [§2](additive.md) · [§3](factors.md) · [§4](groups.md) · [§5](kernels.md) · [§6](rules.md) · **§7**

Compare the delivered quantity with that of the simpler method. Check unsupported cases, update cost and what would overturn the choice.

## 7. When to retain the simpler method and when to switch

### 7.1 Check whether two implementations estimate the same quantity

Restrict the more complex model to a case the simpler method can reproduce exactly. If they still disagree, inspect the data and objectives first. Once they agree, release one additional degree of flexibility at a time where testing is worthwhile.

**Four implementations of within-group similarity.** Fix the shared prediction and fit group corrections on equally weighted residuals $r_i$ available by a common cutoff. With $n_g$ and $\kappa>0$ from §4.2, let $S_g=\sum_{i:g_i=g}r_i$. Use the same-group kernel from §5, $K_{ij}=\mathbf 1\{g_i=g_j\}$. This kernel is positive semidefinite because it is the inner product of group indicators. With no additional intercept, summed squared loss, and regularization coefficient $\kappa$, kernel ridge solves $(K+\kappa I)c=r$. Summing equations for group $g$ gives

$$
(n_g+\kappa)\sum_{i:g_i=g}c_i=S_g.
$$

For a query in the group, the kernel prediction equals the sum of the group's coefficients. Four paths should therefore agree in point prediction.

| Path | Conditions for agreement | Group correction |
| --- | --- | --- |
| Smoothed historical residuals | Shrink toward zero with weight $\kappa$ at the center and unit weight for each historical record | $S_g/(n_g+\kappa)$ |
| Ridge regression on group indicators | One coefficient per group, penalty $\kappa$ times the sum of squared group coefficients, shared component fixed | $S_g/(n_g+\kappa)$ |
| Gaussian random intercept | Fix common parameters and variances with error to between-group variance ratio $\kappa$. Take the conditional mean | $S_g/(n_g+\kappa)$ |
| Same-group kernel ridge | Similarity one within groups and zero otherwise, using the summed objective above | $S_g/(n_g+\kappa)$ |

**Reported check.** With within-group residuals $(3,5,7)$, $n_g=3,S_g=15$. At $\kappa=2$ all four methods should give 3. Fitting `Ridge(alpha=2., fit_intercept=False)` on one column of three ones and `KernelRidge(alpha=2., kernel="precomputed")` on a three-by-three matrix of ones gave 3 for a query in the same group. Direct normalization over group records gives 5. For an entirely new group, all four methods give a zero correction. The normalized group average then has zero denominator and needs a fallback. This special case requires only counts and residual sums by group. An $n\times n$ kernel matrix offers no computational advantage.

This check aligns point estimates on the additive scale only. Jointly estimating slopes, choosing variances from data, introducing cross-group similarity, or requesting an original-scale mean integrated over unknown effects introduces new questions. Identify the additional quantity of practical value and verify it with the appropriate calculation in §4.5 or §5.3.

### 7.2 State what evidence would overturn the decision to switch

Check mandatory conditions first. Low overall average loss cannot compensate for violations of monotonicity, permitted interactions, mandatory actions, or execution budgets. If all candidates fail, document what the evidence establishes. Proving infeasibility for a specified set of cut points calls for a different next step from failing to find a feasible tree in one greedy search. If the obstacle is the information available to the model or the allocation of work across predictors, use `ml-design-approach` to compare changes to the complete solution. Keep a change of predictor on the same inputs here.

Use the paired improvement in §1.3 and the switching criteria in [Chapter I §7.4](../selection/comparison.md#74-decide-from-practical-differences-and-uncertainty). Use the project's validation plan for the proposed claim. If the plan does not resolve the dependence structure, interval validity or multiple comparisons, use `ml-design-validation` before applying the switching criteria. If small groups drive the gain, check whether it survives resampling whole independent groups and restoring their target shares. If the gain depends on a period, check sensitivity to block length or use forward comparisons under drift. See [Field and Welsh (2007)](https://doi.org/10.1111/j.1467-9868.2007.00593.x) and [Künsch (1989)](https://doi.org/10.1214/aos/1176347265). With several sources of dependence, check that the units preserve the main correlations. Repeat fitting and selection when the claim covers future retraining.

Include preprocessing, indexing, fallback and updates under the same load. If the evidence straddles the decision threshold, identify the strata with too few independent observations or the steps most sensitive to retraining. The numerical checks in §§2–6 test mechanisms and implementations. They cannot establish whether switching helps on new requests.

**Check whether target composition could reverse the choice.** With two strata, suppose one share $\pi$ is known only to lie in $[\pi_-,\pi_+]$ and conditional loss differences within strata stay fixed. Overall improvement is affine in $\pi$. Evaluating both endpoints identifies the least favorable mix. If only one endpoint qualifies, check which prediction path accounts for the loss in the affected stratum. Reassess fallback if it is the path at issue, or limit the scope of use. The calculation omits estimation error in conditional losses. Changing the fallback for new images in §3.5 changed those losses themselves, requiring a new line.

### 7.3 What to recheck after updates

| Structure | State to save with the model | Changes requiring a new comparison | First checks |
| --- | --- | --- | --- |
| Additive curves and interactions | Bases, knots and periods, penalties, centering distribution, term tables, interaction list, and initial values | Changed ranges, field permissions, interactions, or binning | Recompute the total term by term. Check curve stability, shape constraints on raw variables, and actual field costs |
| Low-rank interactions | Field and value mappings, hash settings, normalization, factors, main effects, new-value prediction rules, and optimizer state needed to resume training | Vocabulary growth, changed pairing patterns, higher share of new values | Separate predictions for familiar pairs, unseen pairs, and entirely new values. Check contributions from prohibited field pairs |
| Group effects | Shared parameters, covariance, group identities, history cutoff, and statistics needed for conditional distributions | Shared model refit, changed group definitions or within-group design | Verify paths for established groups, new groups, and newly available history. Check the order of inverse linking and integration |
| Kernel models | Coordinate transformations, kernel parameters, training references and coefficients, or landmarks or random mappings with linear coefficients. Save class order and calibrator separately | Rescaling, landmark replacement, regularization changes, or a new approximation dimension | Cross-kernel row and column order, raw scores, final actions, and measured scoring cost |
| Limited rule sets | Raw field types, exact cut points, paths, leaf outputs, missing directions, precedence, and default actions | Runtime conversion, encoding changes, inserted exceptions, tree replacement, or pruning | Values adjacent to boundaries, coverage and overlap, longest path, and every mandatory action |

Leave a decision a reviewer can verify. Name the current feasible comparator, unresolved errors or limits, observations supporting the new structure, the request stratum most likely to reverse the conclusion, and fallback conditions. Restore the representation, model, and output rules from the same version and replay the same raw requests. If results change, locate the first difference by tracing inputs, fitted state, scores, output processing, and actual actions in order.

For ranking among candidates or consistency across outputs, decide which records can be compared and which outputs require joint estimation as in [Chapter IX](../ranking/objective.md). See [Chapter X](../fitting/selection.md) for fitting, retraining, and update state, and [Chapter XI](../predictions/recover.md) for calibration, retransformation to the original scale, and decision rules. If insufficient information, fitting failure, and execution discrepancies remain difficult to distinguish, continue with the diagnostics in [Chapter XII §1.3](../diagnosis/triage.md#13-find-the-first-comparison-by-symptom).
