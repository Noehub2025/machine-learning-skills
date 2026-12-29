# Fit robust and quantile regressions

Chapter IV · [§1–2](fit.md) · [§3](penalty.md) · [§4](response.md) · [§5](classes.md) · **§6** · [§7–8](solver.md) · [§9–10](updates.md)

Use §6.1 for the Huber threshold and §6.2 for quantile loss and its penalty range. Check the penalty against the implemented objective before attributing an error to the loss.

Reported checks used scikit-learn 1.7.1. The ordinal check used a direct SciPy fit. The statsmodels 0.15.0 and Vowpal Wabbit notes use source or documentation.

## 6. Implement robust and quantile regression in a solver

### 6.1 Determine the scale of the Huber threshold

Let $r_i=y_i-o_i-d_i^\top\theta$. For a fixed threshold $k>0$, Huber loss and its derivative with respect to the residual are

$$
H_k(r)=
\begin{cases}
r^2/2,&\lvert r\rvert\le k,\\
k\lvert r\rvert-k^2/2,&\lvert r\rvert>k ,
\end{cases}
\qquad
\psi_k(r)=\max(-k,\min(k,r)).
$$

A free unpenalized intercept requires $\sum_i w_i\psi_k(r_i)=0$. Limiting the influence of large residuals changes the conditional location being estimated. In an asymmetric distribution, it generally differs from both mean and median. If large amounts are genuine and must count toward the total, evaluate the robust fit against the original mean objective. Inspect errors on large observed amounts to quantify their contribution. To assess mean bias, form groups using predictors available at prediction time. Selecting cases by high observed outcomes can make even a correct conditional mean appear too low. See [Huber (1964)](https://doi.org/10.1214/aoms/1177703732).

For fixed $k$, use iterative weighted fitting with working weights $w_i\psi_k(r_i)/r_i$, taking $w_i$ at $r_i=0$. The weights change with the model. Preserve the original loss and penalty scales. If updating scale at each step, specify the scale equation or joint objective. Arbitrary changes to the threshold may fail to minimize a single function.

In version 1.7.1, [scikit-learn `HuberRegressor`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.HuberRegressor.html) estimates a positive scale $\sigma$ jointly with the coefficients. With the definition of $H$ above, the [implementation](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_huber.py#L60-L126) minimizes

$$
J(a,\beta,\sigma)=
\sum_i w_i\left[\sigma+2\sigma H_\epsilon(r_i/\sigma)\right]
+\alpha\lVert\beta\rVert_2^2.
$$

The transition in original units is $\epsilon\sigma$. Start with `epsilon=1.35` and inspect errors across ranges. On independent observations, calculate the fraction with $\lvert y-\hat y\rvert>\epsilon\hat\sigma$ using the fitted `scale_`. The attribute `outliers_` refers to the fit data. If the application specifies a threshold in original units, consider a fixed-threshold implementation, such as [`SGDRegressor`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.SGDRegressor.html) with `loss="huber"` and `epsilon` in response units. Account for differences in penalties, iterations and threshold definitions.

Increase $\epsilon$ if the fit clips many valid residuals in an important range and larger errors there dominate the target loss. Try a smaller value above 1 if a few extreme responses destabilize the fit. Refit the scale each time, check the actual transition $\epsilon\hat\sigma$ and rule out the degeneracy below before interpreting the change.

**Choose the slope penalty separately from the clipping threshold.** For the summed objective above, start with the intercept and scale fitted at zero slopes. With a stable interior scale and no residual at the transition, fix both temporarily. For column $j$, the data curvature is $2\sum_{i:\lvert r_i\rvert<\epsilon\sigma} w_i x_{ij}^2/\sigma$ and the penalty curvature is $2\alpha$. Use half a representative positive data curvature as the middle trial for $\alpha$, with one tenth and ten times that value as alternatives. This sets a local scale for the search. Refit the intercept, slopes and scale together for each trial. Recompute the range if $\epsilon$ changes materially. For a mean loss or a fixed threshold, use the curvature and penalty units of that objective.

If the scale reaches its lower bound or the quadratic region gives no information about a required slope, check degeneracy and support before using this rule. With stable fits, prefer stronger shrinkage when it improves held-out performance across independent sources. Weaken it if systematic errors in supported regions decline on held-out data without undue variability. Keep $\epsilon$ fixed for this comparison.

When the lower bound on the scale is inactive, differentiation with respect to $\sigma$ gives the following condition at the optimum.

$$
\sum_i w_i\min\{(r_i/\sigma)^2,\epsilon^2\}=W.
$$

**Detect scale degeneracy.** For fixed candidate coefficients and offsets, let $f_0=W^{-1}\sum_{i:r_i=0}w_i$ be the weight fraction of exactly zero residuals. Their contributions to the left side above are always zero. Each remaining term contributes at most $w_i\epsilon^2$, so

$$
\frac{1}{W}\frac{\partial J}{\partial\sigma}
=1-\frac1W\sum_i w_i\min\{(r_i/\sigma)^2,\epsilon^2\}
\ \ge\ 1-(1-f_0)\epsilon^2 .
$$

For a finite sample, set $f_\star=1-1/\epsilon^2$. With the default $\epsilon=1.35$, $f_\star=329/729\approx45.13\%$. If at least one positive-weight record has a nonzero residual, the normalized derivative initially equals its lower bound as scale increases. It increases strictly after the first nonzero residual enters the quadratic region and tends to 1. If all positive-weight records fit exactly, the normalized derivative equals 1 everywhere.

| Condition for fixed residuals | Consequence for the scale | Numerical check |
|---|---|---|
| $f_0>f_\star$ | The objective increases strictly with $\sigma$. With a positive lower bound, the optimal scale is that bound. | Check for a nonnegative derivative at the lower bound and check coefficient optimality separately. |
| $f_0=f_\star$ | The objective attains its minimum throughout $0<\sigma\le\min_{i:w_i>0,\,r_i\ne0}\lvert r_i\rvert/\epsilon$. | Intersect this interval with the permitted range. If several values remain, different starting points can legitimately yield different scales. |
| $f_0<f_\star$ | A unique stationary point exists for $\sigma>0$. | Compare it with the implementation's lower bound. Tiny nonzero residuals can also put the optimum close to the bound. |

These criteria apply to the current coefficients. In a joint fit, changing coefficients can change which records fit exactly. Neither the frequency of zero responses nor the fraction of residuals within an arbitrary tolerance of zero can replace $f_0$. Recompute the scale derivative and check the [lower bound in the 1.7.1 source](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_huber.py#L317-L338), approximately $2.22\times10^{-15}$ in double precision. If many records fit exactly, examine duplicates, label discretization and degrees of freedom. Convexity of the joint objective follows from the perspective transformation of a convex function. See [Combettes and Müller (2018)](https://arxiv.org/abs/1805.06098v2).

**Reported check around the critical value.** With a single column of ones and $y=(-2,0,2)$, the settings were `fit_intercept=False`, `alpha=0`, `epsilon=1.35`, `tol=1e-11` and `max_iter=10000`. Weights $(1,1,1)$, $(200,329,200)$ and $(1,2,1)$ all gave a zero coefficient. The scales were about $1.63299$, $1$ and $2.24\times10^{-15}$, respectively. The middle case lies exactly at the critical value, with the initial scale 1 in the flat interval. Keeping the third set of weights and changing to $y=(1,0,1)$ puts half the weight on zero responses. The fitted coefficient and scale were both approximately 0.5, with no zero residuals.

**Reported check of weights and penalties.** Take $x=(-1,-1,1,1)$ and $y=(-3,-1,1,3)$ with a free intercept and unit weights. Set $\epsilon=2,\ \alpha=2\sqrt2$, `tol=1e-11` and `max_iter=10000`. At $a=0,\beta=1$, residuals are $(-2,0,0,2)$, the scale equation gives $\sigma=\sqrt2$ and the data gradient for the slope is $-4\sqrt2$, exactly canceling the penalty gradient. The reported slope was about 1.000000 and the scale about 1.414214. Multiplying every weight by four at fixed $\alpha$ gave a slope of about 1.687465. Multiplying $\alpha$ by four as well restored the original value.

For a change of response units alone, $y'=cy$, $c>0$, rescale the offsets, intercept, slopes and scale together. The data term scales by $c$ and the squared slopes by $c^2$, so $\alpha'=\alpha/c$ provided the lower bound on $\sigma$ also scales by $c$ or is inactive in both fits. This conversion differs from the record weight conversion in §3.2.

**Check high-leverage observations.** The Huber derivative in the residual is bounded, but each contribution to the slope gradient still contains $x_i$. A point with extreme features can pull the line toward itself and end up with a small residual. Inspect extreme design rows and high-weight observations as well as large residuals. Compare key predictions after omitting or downweighting entire sources. For rare but valid regions, report the cost of errors separately. Sparse coverage alone does not make those observations anomalous.

### 6.2 Handle nondifferentiable points in quantile regression

**First fit.** Specify the target quantile $\tau$ (0.5 for a median). With scaled predictors, use a free intercept and [weighted mean pinball loss with an absolute slope penalty](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.QuantileRegressor.html). For the first penalty see **Choose a penalty range** below. Use the same fitted scales and restore any offset when predicting. Use the optimality check for tied residuals or a disputed solution.

For $0<\tau<1$, define quantile loss (pinball loss) as $\rho_\tau(r)=r(\tau-\mathbf1\{r<0\})$. With an $L_1$ penalty, quantile regression can be written as a linear program. Introduce $u_i,v_i\ge0$ with $r_i=u_i-v_i$ and write $\beta=\beta^+-\beta^-$, $\beta^\pm\ge0$. Solve

$$
\begin{aligned}
\min\quad&
\frac1W\sum_i w_i\bigl[\tau u_i+(1-\tau)v_i\bigr]
+\alpha\sum_j(\beta_j^++\beta_j^-)\\
\text{subject to}\quad&
y_i-o_i=a+x_i^\top(\beta^+-\beta^-)+u_i-v_i .
\end{aligned}
$$

The free intercept $a$ can take any real value. If a solver makes all variables nonnegative by default, explicitly free the intercept or split it into two unpenalized nonnegative variables. Additional linear coefficient constraints can enter the same program. See [Koenker and Bassett (1978)](https://doi.org/10.2307/1913643).

**Check optimality independently.** Let $s_i$ be a subgradient of the loss with respect to the residual. It equals $\tau$ for a positive residual and $\tau-1$ for a negative residual. At zero it can take any value in $[\tau-1,\tau]$. Let $z_j$ be a subgradient of $\lvert\beta_j\rvert$, equal to the sign at nonzero coefficients and any value in $[-1,1]$ at zero. With a free unpenalized intercept and no additional constraints, optimality requires a single set of $s_i,z_j$ satisfying

$$
\sum_i w_i s_i=0,\qquad
X^\top(w\odot s)/W=\alpha z .
$$

Here $\odot$ denotes elementwise multiplication. Fix the candidate solution and treat subgradients for zero residuals and zero coefficients as unknowns. Test the joint feasibility of the equalities and intervals. Different choices of $s$ for different columns cannot establish joint optimality. If using a numerical tolerance for zero, report its scale and sensitivity.

The intercept condition provides only a range for weighted empirical coverage,

$$
\sum_{i:r_i<0}w_i\ \le\ \tau W\ \le\ \sum_{i:r_i\le0}w_i .
$$

With many ties, the fraction at or below the prediction need not equal $\tau$ exactly. Even if overall training coverage satisfies the condition, evaluate coverage and loss on independent predictions by period, important input range and target level.

**Choose a penalty range.** For this objective with unconstrained slopes, start with the intercept at a weighted $\tau$-quantile of $y_i-o_i$. Use one common subgradient vector $s$ satisfying the intercept equation above. For all zero residuals with positive weight, choose one common subgradient value that balances the weighted sum. Then

$$
\alpha_0=\frac{\lVert X^\top(w\odot s)\rVert_\infty}{W}
$$

suffices for zero slopes. The exact threshold is the minimum over all feasible vectors $s$, including those with different subgradients at tied observations. For $\alpha_0>0$, try $1, 0.1, 0.01, 0.001$ times this bound as in §3.4. If every slope stays at zero, check whether ties make this bound loose before extending the range. If $\alpha_0=0$, an intercept alone already minimizes the training loss. A different unpenalized optimum can still give different predictions.

**Check support before removing the penalty.** Within each training fold, examine the independent sources that cover the relevant predictor ranges. Count observations and distinct sources on each side of the fitted quantile and at ties. Check how much weight the largest sources carry. Include $\alpha=0$ as a comparator when the slopes needed for prediction have adequate variation in those ranges and the fit is tractable. Check the stability of predictions across development folds and, when the optimum is nonunique, across admissible solutions. If a few sources determine the tail, treat the unpenalized result as a sensitivity check.

**Choose the next adjustment from held-out predictions.** Compare the same requests in the original outcome units. Check pinball loss and both sides of the coverage inequality in each important group. Allow for sampling uncertainty.

| Observation | Next decision |
|---|---|
| Weaker penalties reduce held-out loss across supported ranges and coverage remains acceptable. | Extend the search toward zero if the weakest setting still improves. Keep the unpenalized fit only if the comparison supports it. |
| Training loss falls as the penalty weakens, but predictions become unstable across folds and held-out loss rises. | Test stronger shrinkage on the same folds. Keep it if it stabilizes predictions without hiding a required tail difference. |
| One source or period accounts for most tail cases, and omitting it reverses the preferred setting. | Check sample support and label completeness before tuning further. Report which tail comparisons remain unresolved. Extra shrinkage cannot supply missing outcomes. |
| A well-supported region shows the same directional coverage error across the penalty range. | Check the target, offsets and feature representation. Compare a justified change in the functional form on those requests before extending the penalty range. |

**Reported check.** A single column of ones was fitted with `QuantileRegressor(quantile=0.5, alpha=0, fit_intercept=False, solver="highs")`. For $y=(1,3,9)$ and $w=(1,1,3)$ the result was 9. With equal weights and $y=(1,3,9,20)$, every value in $[3,9]$ is optimal. The reported fit returned 9. If the downstream process requires the lower median, specify and implement that tie-breaking rule explicitly. The solver may return either endpoint.

### 6.3 When to change the solver or objective

| Problem | First action | Recheck |
|---|---|---|
| The robust threshold must be controlled in original units. | Use a fixed threshold or explicitly convert the shared scale to the transition point in original units. | Target location, scale equation and high-leverage observations |
| A large quantile linear program exceeds memory. | Use sparse constraint matrices. Estimate the cost of additional variables and factorization. Compare specialized first-order or approximate methods if necessary. | Compare objective values on the original quantile loss, coverage and elapsed time. Quantify any approximation from smoothing. |
| Independently fitted quantiles cross. | Impose order constraints over the required domain or rearrange the outputs by a specified rule. | For affine quantile functions, order on the constrained design rows extends to their convex hull. It need not hold across the full input domain. See [Chapter IX §§11.2–11.3](../outputs/constraints.md#112-specify-the-domain-before-requiring-a-training-guarantee) for the domain of the guarantee and joint fitting, and [Chapter XI §4.4](../predictions/structure.md#44-correct-quantile-and-ordinal-outputs) for output correction. |
| Robust loss improves errors on common requests but underestimates totals. | Retain the mean model on the original scale and a tail comparison. | Recheck the required statistic. Median absolute error alone cannot select a model for a mean. |

At $\tau=0.5$, $\rho_{0.5}(r)=\lvert r\rvert/2$. Without a penalty it has the same minimizers as absolute error. Replacing mean pinball loss by mean absolute error requires doubling the coefficient of the same penalty to preserve the tradeoff. Changing only the validation metric to absolute error leaves a fixed training objective and its gradients unchanged, although the selected hyperparameters or stopping point may change.
