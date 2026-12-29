# Convert a penalty for refitting

Chapter X · [§1–2](selection.md) · [§3](stages.md) · **§4** · [§5–6](stopping.md) · [§7](refit.md) · [§8–9](update.md) · [§10–12](release.md)

Choose which objective or support threshold to preserve before converting weights. Check whether features and the feasible set also changed.

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. The LightGBM and CatBoost comparisons use source or documentation.

## 4. Which regularization strength should a refit preserve?

### 4.1 Express a candidate as a rule that depends on the training data

Suppose a candidate minimizes the following objective on training subset $F$.

$$
J_F(\theta)=\frac{1}{Z_F}\sum_{i\in F}w_{Fi}\ell_i(\theta)
+\lambda_F P_F(\theta),\qquad Z_F>0.
$$

Here $Z_F$ is the implementation’s denominator and $P_F$ the penalty in the fold’s feature coordinates. Let $W_F=\sum_{i\in F}w_{Fi}>0$. Multiplying by $Z_F/W_F$ shows that the penalty relative to weighted mean loss is $\lambda_F Z_F/W_F$. If the library places a hyperparameter before the loss, first rewrite the objective with that factor absorbed into the penalty coefficient. Simplify separately for outputs normalized by column. Once relative column weights change, a single global multiplier cannot restore them all.

A candidate can therefore specify a fixed software parameter or a rule that derives it from the fold’s training data. For binary logistic regression, let $W$ include the actual class multipliers and compare objectives on the scale of mean log loss plus $\lambda_2\lVert\beta\rVert_2^2/2$. In scikit-learn 1.7.1 with `lbfgs`, a quadratic penalty, and an unpenalized intercept, the [weight sum](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_logistic.py#L360-L372) and [solver parameter](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_logistic.py#L451-L458) give

$$
\lambda_2=\frac{1}{CW}.
$$

| Rule | Training weight 60 | Training weight 80 | Final weight 120 |
|---|---:|---:|---:|
| Fixed $C=1$, entries give $\lambda_2$ | $1/60$ | $1/80$ | $1/120$ |
| Fixed $\lambda_2=1/80$, entries give $C$ | $4/3$ | $1$ | $2/3$ |

The rules coincide in a fold with $W=80$. Elsewhere they specify different fitting rules and can produce different functions. Searching the same $C$ in every fold and then choosing one fold’s $W$ as a conversion reference for the refit changes the evaluated procedure. To preserve the mean-loss scale, construct the grid in $\lambda_2$, convert to $C$ inside each fit using **the effective weight sum actually received by that fit**, and recompute on the final training data. Validation weights, request counts, and effective sample sizes adjusted for dependence cannot substitute for the optimizer’s denominator.

### 4.2 Hold the empirical distribution fixed to isolate weight scaling

**Check the conversion before adding records.** Multiply the weights of the same rows by a common factor. Hold the transformation, constraints and sample composition fixed. Use [Chapter IV §3.2](../linear/penalty.md#32-compare-implementations-on-a-common-loss-scale) for the estimator's penalty conversion. Verify that the refit call applies it using the effective weight of the rows it receives. Only then change the training sample (§4.3).

**Measured check. Increasing total weight from 80 to 120.** Two rows have feature values $-1,1$ and labels $0,1$. Fit without an intercept, assigning each row weight $W/2$. Let $\sigma$ be the logistic function and $b$ the slope. Both losses equal $\log(1+\exp(-b))$. Stationarity requires $b/(CW)=\sigma(-b)$. The left side strictly increases and the right side strictly decreases, giving a unique solution.

| $W$ | $C$ | Slope | Positive-class probability at $x=1$ |
|---:|---:|---:|---:|
| 80 | 1 | 3.183453 | 0.960207 |
| 120 | 1 | 3.503963 | 0.970800 |
| 120 | $2/3$ | 3.183453 | 0.960207 |

For the [Ridge](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_ridge.py#L164-L172) and [Lasso](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_coordinate_descent.py#L1014-L1039) checks, set responses to $(-2,2)$ and increase each weight from 1 to 3. With `Ridge(solver="svd", fit_intercept=False)` the solution is $2W/(W+\alpha)$. At fixed $\alpha=2$ the observed slope increased from 1 to 1.5. Setting $\alpha=6$ restored 1. With `Lasso(alpha=1, fit_intercept=False, tol=1e-12)` both slopes were 1. For discrepancies confined to one fitting call, check weight routing and library normalization first. With nonunique solutions, check objective values and feasibility, then compare predictions on the intended inputs. The coefficients need not agree in every coordinate.

### 4.3 Distinguish algebraic equivalence from a statistically appropriate refit rule

Multiplying all weights by a constant can amount to a change of accounting units. Adding independent observations can supply new information. Section 4.2 tests whether the refit preserves the intended penalty. Deciding whether more evidence warrants less shrinkage requires additional statistical assumptions.

Consider a fixed design matrix $X$, no intercept or a known intercept, independent Gaussian noise $\varepsilon\sim N(0,\sigma^2I)$, and a prior $\beta\sim N(0,\tau^2 I)$ independent of the noise. Given $y=X\beta+\varepsilon$, multiplying the negative log posterior by $2\sigma^2$ and dropping constants gives

$$
\lVert y-X\beta\rVert_2^2+\frac{\sigma^2}{\tau^2}\lVert\beta\rVert_2^2.
$$

The Gaussian posterior has identical mean and mode. Under this model, prediction by the posterior mean under squared loss with fixed prior and noise assumptions corresponds to a fixed **sum-scale** ridge parameter $\alpha=\sigma^2/\tau^2$. Increasing the number of genuinely independent observations from $n$ to $n'$ multiplies the mean-loss coefficient by $n/n'$. Duplicating records creates no independent noise and cannot justify this interpretation.

[Liu and Dobriban (2020, preprint version 3, p. 6)](https://arxiv.org/abs/1910.02373v3) analyze this sample-size issue in a particular high-dimensional random-effects ridge model. If $p/n\to\gamma>0$, the aspect ratio for training subsets in balanced $K$-fold cross-validation tends to $\gamma K/(K-1)$. In that model the asymptotically optimal mean-loss penalty is proportional to the aspect ratio. The authors propose multiplying the cross-validated strength by $(K-1)/K$. This result does not transfer directly to arbitrary dependence structures, logistic regression, or tree depth. In particular, adding older records by expanding a time window may change the target distribution.

**Decision order.** Remove artificial differences from changes in units first. When information changes, define the rules to compare in advance, whether a fixed parameter, a fixed relative penalty, or a sample-size-dependent rule. Compare them on common outer requests. If historical results support only one, start with it. If independent information cannot distinguish them, state exactly what the refit preserves and leave the optimum for the new sample size open.

### 4.4 Reestimating features can change both the penalty and the feasible set

Let $z_j=(x_j-\mu_j)/s_j$ and $z'_j=(x_j-\mu'_j)/s'_j$ be old and new coordinates with positive scales. With a free intercept, unchanged field meanings, and no changes to clipping or imputation, the original linear score has an exact representation in the new coordinates.

$$
b'=b+\sum_j\beta_j\frac{\mu'_j-\mu_j}{s_j},
\qquad
\beta'_j=\beta_j\frac{s'_j}{s_j}.
$$

The old penalty $\lambda\sum_j\beta_j^2$ becomes $\lambda\sum_j(s_j/s'_j)^2(\beta'_j)^2$. When scale ratios differ across columns, a single penalty adjustment generally cannot suffice. Under $x'=10x$, the original $3+2x$ becomes $3+0.2x'$. With only that slope penalized, set $\lambda'=100\lambda$. An additional unchanged penalized column would require the original penalty while the first requires a factor of 100. Keep the old transformation, use coordinate-specific penalties, or evaluate a uniform penalty in the new coordinates as a new candidate.

More generally, if $\theta=T\theta'$, transform $A\theta\le d$ into $AT\theta'\le d$. Equivalence also requires that the new parameters span the original feasible functions. Check this explicitly with an absent or penalized intercept, a changed reference category in one-hot encoding, or merged categories. Even with equivalent functions and constraints, one ordinary gradient descent step in the new coordinates maps back to $-\eta TT^\top\nabla_\theta J$, where $\eta$ is the step size and $J$ the original objective. Identical optimization trajectories generally require transforming the step size or preconditioner as well.

### 4.5 Relative penalties and support thresholds in trees

Use [Chapter V §2.1](../boosting/updates.md#21-identify-how-gradient-and-curvature-limit-leaf-values) for the leaf update and [§2.4](../boosting/updates.md#24-rescale-penalties-and-thresholds-when-weights-change) for the conversion of penalties, split gains and support thresholds. When only weight units change, verify that the converted settings reproduce the original update on the same leaf. A minimum row count stays fixed.

This is a [local calculation for second-order boosting](https://doi.org/10.1145/2939672.2939785). Before applying it to [XGBoost tree parameters](https://xgboost.readthedocs.io/en/release_3.2.0/parameter.html#parameters-for-tree-booster), verify the leaf update used by the objective, the parameter units, and whether candidate splits remain fixed. Weights can affect binning, sampling, category statistics, and default initialization. New rows can introduce new cut points. Start with a weight-scaling comparison on identical records, then allow candidates to change, and finally compare the intended refit. Section 7 illustrates why rescaling thresholds by row count alone cannot guarantee unchanged predictions.
