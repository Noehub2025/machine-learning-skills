# Choose and rescale regularization

Chapter IV · [§1–2](fit.md) · **§3** · [§4](response.md) · [§5](classes.md) · [§6](robust.md) · [§7–8](solver.md) · [§9–10](updates.md)

Use §3.1 for the penalty type. For a weight change, use the relevant estimator row and normalization in §3.2. For a scale change use §3.3. For a first range use §3.4. For a standard [binary logistic fit](classes.md#first-fit-for-a-binary-probability) the starting rule already includes the conversion.

Reported checks used scikit-learn 1.7.1. The ordinal check used a direct SciPy fit. The statsmodels 0.15.0 and Vowpal Wabbit notes use source or documentation.

Generalized linear model (GLM). Singular value decomposition (SVD).

## 3. Convert regularization strength to the actual objective

### 3.1 Choose the form of shrinkage before its strength

For a single output, use the following convention to compare models.

$$
F(a,\beta)=
\frac{1}{W}\sum_i w_i L(y_i,\eta_i)
+\lambda_1\sum_j\lvert\beta_j\rvert
+\frac{\lambda_2}{2}\sum_j\beta_j^2.
$$

Initially assume a free, unpenalized intercept. Use $L=(y-\eta)^2/2$ for squared loss, half the unit deviance for GLM means and negative log-likelihood for logistic regression. When converting between implementations, include the factor $1/2$, the denominator and the treatment of the intercept.

**Ridge regression.** For weighted squared loss after centering, set $A=SX_c/\sqrt W$ and $b=S(y-o-\overline{y-o}_w\mathbf1)/\sqrt W$, where the bar denotes the weighted mean. If $A=U\Sigma V^\top$ is the compact SVD, then for $\lambda_1=0,\lambda_2>0$,

$$
\hat\beta=V\operatorname{diag}\left(\frac{\sigma_j}{\sigma_j^2+\lambda_2}\right)U^\top b .
$$

Relative to unpenalized least squares, ridge multiplies each component of the weighted, centered, offset-adjusted fitted vector $A\hat\beta$ along a left singular vector by $\sigma_j^2/(\sigma_j^2+\lambda_2)$. Directions with smaller singular values shrink more. If many correlated fields each carry a little signal, ridge can reduce estimation variability along these directions. If the task depends on a small difference between two columns, validate that contrast separately to see whether shrinkage erases the signal. See [Hoerl and Kennard (1970)](https://doi.org/10.1080/00401706.1970.10488634).

**Lasso and elastic net.** The least absolute shrinkage and selection operator (lasso) uses an $L_1$ penalty. Elastic net adds a quadratic term. For squared loss, hold the intercept and all other coefficients fixed. Write $r_i^{(-j)}=y_i-o_i-a-\sum_{k\ne j}x_{ik}\beta_k$. Define

$$
t_j=\frac{1}{W}\sum_i w_i x_{ij}r_i^{(-j)},\quad
v_j=\frac{1}{W}\sum_i w_i x_{ij}^2,\quad
\mathcal S(t,c)=\operatorname{sign}(t)\max(\lvert t\rvert-c,0).
$$

When $v_j+\lambda_2>0$, the exact coordinate update is

$$
\beta_j\leftarrow\frac{\mathcal S(t_j,\lambda_1)}{v_j+\lambda_2}.
$$

The $L_1$ term can set coordinates exactly to zero. The quadratic penalty further limits the size of the remaining coefficients. For a nonquadratic loss such as logistic loss, a local quadratic approximation makes this update exact only for the current approximate subproblem. See [Friedman, Hastie and Tibshirani (2010, §§2–3)](https://www.jstatsoft.org/article/view/v033i01).

| Requirement | Penalty to try first | When to reconsider |
|---|---|---|
| Stable predictions with correlated predictors retained | Ridge, $\lambda_1=0$ | If many weak variables make acquisition costly, check whether whole fields can be dropped. |
| Sparse coefficients with interchangeable redundant variables | Lasso, $\lambda_2=0$ | Resample independent sources. Inspect selected variables, signs and delivered predictions. Unstable selection weakens individual interpretations. |
| Sparsity with correlated variables sharing contributions | Elastic net with both strengths positive | At comparable validation quality, compare active column counts, stability within correlated groups and actual operating costs. |
| Drop whole groups of columns by field | Group lasso | Trace each raw field through main effects, derived columns and interactions. Verify that dropping a group eliminates the need to collect the field. |
| Retain a nonlinear effect while limiting local variation | Difference penalty on spline coefficients | Check knot spacing, unpenalized directions and extrapolation rules. |

For two identical columns, the quadratic penalty is smallest when the coefficients share the total effect equally. Under $L_1$ alone, every split without a sign reversal gives the same sum of absolute values. This partly explains how elastic net treats correlated columns. High correlation does not generally guarantee joint selection of an entire group. See [Tibshirani (1996)](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x), [Zou and Hastie (2005)](https://doi.org/10.1111/j.1467-9868.2005.00503.x) and [Tibshirani (2013) on uniqueness of lasso solutions](https://arxiv.org/abs/1206.0313).

**Translate sparsity into actual savings.** A single raw field can generate thousands of coordinates. One remaining nonzero coefficient may still incur the full cost of collecting that field. If prediction continues to construct every column and multiply by dense coefficients, fewer nonzeros may leave latency unchanged. Identify work that can be eliminated for each raw field, then measure end-to-end cost after exporting the revised model.

**Group selection and curve smoothing.** For disjoint column groups $\mathcal G$, add $\lambda\sum_{g\in\mathcal G}a_g\lVert\beta_g\rVert_2$ to the mean loss, with $a_g>0$. Hold the other groups fixed and evaluate the gradient of the differentiable mean loss with respect to this group at $\beta_g=0$. If its norm is at most $\lambda a_g$, the zero vector satisfies the optimality condition for this group. A categorical field's indicator columns or a set of spline basis functions can thus drop out together. Nonorthogonal changes of coordinates within a group usually change the penalty. When switching the reference level of a categorical variable, recheck encoding, scaling and group weights. If an interaction depends on two fields, simple disjoint groups cannot represent both acquisition costs. See [Yuan and Lin (2006)](https://doi.org/10.1111/j.1467-9868.2005.00532.x).

To limit local variation in a B-spline curve with equally spaced knots, order the coefficients $b_1,\ldots,b_m$ by basis function and apply the second-difference penalty of [Eilers and Marx (1996)](https://doi.org/10.1214/ss/1038425655),

$$
\lambda_s\sum_{j=3}^m(b_j-2b_{j-1}+b_{j-2})^2 .
$$

The penalty vanishes when coefficients are affine functions of their index. A nonzero trend can therefore survive even a large $\lambda_s$. Check these unpenalized directions for overlap with the intercept and linear main effects. The [scikit-learn 1.7 linear model module](https://scikit-learn.org/1.7/api/sklearn.linear_model.html) has no group lasso interface for arbitrary groups of fields. `MultiTaskLasso` groups coefficients across outputs for each input column. For a single output, use a solver that supports group norms for field selection. With squared loss, a difference penalty can be expressed as an augmented least squares problem.

### 3.2 Compare implementations on a common loss scale

Suppose all effective weights are multiplied by $c>0$ with the response and representation unchanged. The last column below preserves the relative contributions of the data term and penalty. Write $P_\rho=\rho\lVert\beta\rVert_1+(1-\rho)\lVert\beta\rVert_2^2/2$, where $\rho$ is the mixing fraction.

| scikit-learn 1.7.1 implementation | Equivalent objective or convention | Setting after multiplying weights by $c$ |
|---|---|---|
| [`Ridge`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_ridge.py#L167-L172) | $\sum_i w_i r_i^2+\alpha\lVert\beta\rVert_2^2$, with $r_i=y_i-\eta_i$ | $\alpha'=c\alpha$ |
| [`Lasso` and `ElasticNet`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_coordinate_descent.py#L1014-L1039) | $\sum_i w_i r_i^2/(2W)+\alpha P_\rho$, with $\rho=1$ for lasso | Keep $\alpha$ and $\rho$. |
| [Binary `LogisticRegression` with `lbfgs` and a quadratic penalty](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_logistic.py#L450-L458) | $\sum_i w_i L_i/W+\lVert\beta\rVert_2^2/(2CW)$, with class weights included in $w_i$ | $C'=C/c$ |
| [`PoissonRegressor`, `GammaRegressor` and `TweedieRegressor`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_glm/glm.py#L232-L263) | Weighted mean of half the unit deviance plus $\alpha\lVert\beta\rVert_2^2/2$ | Keep $\alpha$. |
| [`QuantileRegressor`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_quantile.py#L176-L186) | Weighted mean quantile loss plus $\alpha\lVert\beta\rVert_1$ | Keep $\alpha$. |
| [`HuberRegressor`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_huber.py#L57-L126) | Weighted sum of losses with a shared scale plus $\alpha\lVert\beta\rVert_2^2$ (§6.1) | $\alpha'=c\alpha$ |
| [Binary `LinearSVC` with squared hinge loss and a quadratic penalty](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.LinearSVC.html) | $\lVert\beta\rVert_2^2/2+C\sum_i w_i L_i$, plus a penalty on the synthetic feature if fitting an intercept | $C'=C/c$ |

For example, the $\lambda_2$ in §3.1 equals $\alpha/W$ for `Ridge` and $1/(CW)$ for the binary logistic regression above. As the training window grows, convert using the new $W$ if the design requires constant shrinkage on the mean-loss scale. To weaken relative shrinkage as evidence accumulates, keep the penalty fixed in the sum-loss objective. For changes in the training population, compare the two rules across folds before refitting ([Chapter X §4.1](../fitting/penalties.md#41-express-a-candidate-as-a-rule-that-depends-on-the-training-data)).

**Reported two-point check of sum versus mean.** Take $x=(-1,1)$ and $y=(-2,2)$ with a free intercept. `Ridge` used `alpha=2`, `solver="lsqr"` and `tol=1e-12`. `Lasso` and `ElasticNet` used `alpha=1`, cyclic coordinate descent, `tol=1e-11` and `max_iter=10000`, with `l1_ratio=0.5` for elastic net. Dense arrays and compressed sparse row (CSR) matrices gave identical results.

| Weights and settings | Ridge slope | Lasso slope | Elastic net slope |
|---|---|---|---|
| $(1,1)$ | 1 | 1 | 1 |
| $(4,4)$, unchanged settings | 1.6 | 1 | 1 |
| $(4,4)$, only ridge `alpha` changed to 8 | 1 | 1 | 1 |

Every intercept was zero. With weight $w$ on each record, the ridge slope is $4w/(2w+\alpha)$. If results still differ after conversion, check for a second normalization of the weights outside the estimator, a penalized intercept or unequal optimization accuracy. Changing only some weights changes the relative contributions within the data term. One regularization parameter generally cannot reverse that change.

### 3.3 Choose units, encoding and penalties together

For $z_j=(x_j-c_j)/s_j$ with $s_j>0$, preserving the score requires standardized coefficients $\gamma_j=s_j\beta_j$ and intercept $a'=a+\sum_j c_j\beta_j$. A uniform penalty on $\gamma_j$ multiplies the absolute-value penalty on the original coefficient by $s_j$ and the quadratic penalty by $s_j^2$. With different scales across columns, one global parameter usually cannot recover the original problem.

**Unit check.** Under $x'=10x$, the fixed model $3+2x$ becomes $3+0.2x'$ exactly. Preserving $\lambda\beta^2$ during a refit requires a quadratic penalty strength of $100\lambda$ on the new coefficient. An unchanged column still needs its original strength. If the software accepts only a global strength, restore the original units at input or choose a solver that supports per-column penalties.

For numeric columns, try standardizing on the training data. For sparse indicators, start with an encoding that preserves zeros and inspect shrinkage and variability separately for extremely rare columns. With full one-hot encoding, an unpenalized intercept and equal quadratic penalties on all levels, effects shrink toward a common center. Dropping one column shifts the shrinkage target to the chosen reference. Keep this choice fixed when comparing solvers. [Chapter III §6](../inputs/encoding.md#6-anticipate-how-representation-changes-affect-fitting-and-prediction) derives the effects of representation changes on fitting and prediction.

### 3.4 Set the initial search range from the problem scale

For a differentiable mean loss, first fit all unpenalized terms with offsets fixed and penalized slopes at zero. Let $g_j^0$ denote the gradient with respect to each penalized slope there. Assume a finite optimum for this restricted problem, a convex loss, otherwise unconstrained slopes, $\lambda_1=\alpha\rho$, $\lambda_2=\alpha(1-\rho)$ with $\alpha\ge0$ and $0<\rho\le1$. The smallest $\alpha$ for which all penalized slopes can be zero at an optimum is

$$
\alpha_{\max}=\max_j\lvert g_j^0\rvert/\rho .
$$

At zero the absolute-value penalty supplies any subgradient in $[-\alpha\rho,\alpha\rho]$, while the quadratic penalty has zero gradient. Adjust for individual penalty factors where applicable. One-sided constraints change the condition. Resolve any separation among the unpenalized terms first.

**Initial search.** With scaled continuous inputs, use pure ridge as a dense comparator. For sparsity, try $\rho=0.5,1$, calculate $\alpha_{\max}$ separately for each and fit from strong to weak at $1,10^{-1},10^{-2},10^{-3}$ times that value. If $\alpha_{\max}=0$, the zero slopes already satisfy stationarity. Skip the multiplicative search. For pure ridge under squared loss, estimate a squared singular value $\sigma_j^2$ of $A=SX_c/\sqrt W$ for a relevant direction if feasible. Try $0.1,1,10$ times that value for $\lambda_2$ and check how much of the direction remains. On large matrices, a typical nonzero weighted second moment of a centered column gives a rough scale. Expand in either direction according to the validation curve. For logistic regression, use the weighted curvature at the unpenalized starting fit. Convert to software parameters using §3.2.

These are exploratory settings. Extend the grid past an endpoint if it gives the best result and tuning performance is still improving toward that end. If several settings agree within project tolerances, compare coefficient stability, errors in important subgroups and deployment cost. If both strong and weak penalties miss the same regions systematically, examine the representation and objective first. Exclude validation records from the estimation of scales, basis functions and unpenalized terms in each training fold.

### 3.5 Keep validation data separate along a regularization path

Within a training fold, use the solution at one penalty strength to initialize the next. These warm starts can save computation if every candidate meets its stopping criteria. Estimate preprocessing and model parameters from that fold's training records alone. Fixed mappings can be reused, and equivalent analytic leave-one-out calculations can share a matrix factorization. The table gives scikit-learn 1.7.1 behavior when neither splits nor scoring are specified.

| Interface | Splits and selection | Implementation details |
|---|---|---|
| [`RidgeCV`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_ridge.py#L2547-L2577) | `cv=None` computes leave-one-out errors efficiently by SVD or eigendecomposition. The default score is negative mean squared error. | With explicit splits, `scoring=None` switches to $R^2$. Hold the scorer fixed when comparing splits. |
| [`LassoCV` and `ElasticNetCV`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_coordinate_descent.py#L1756-L1788) | Ordinary fivefold cross-validation with [warm starts along each fold's $\alpha$ path](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_coordinate_descent.py#L647-L703). Selection uses the [arithmetic mean of fold mean squared errors](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_coordinate_descent.py#L1823-L1855). | Automatic grids use all $X,y$ supplied to `fit`. Equal weighting of folds can select a different strength from pooling all validation records. |
| [`LogisticRegressionCV`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_logistic.py#L1511-L1578) | Stratified fivefold cross-validation with accuracy by default. Solvers such as `lbfgs` support warm starts along the $C$ path. `liblinear` does not. | Choose a probability score explicitly when delivering probabilities. In this release, [`class_weight="balanced"`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_logistic.py#L2016-L2024) uses the labels of the entire `fit` call to compute class weights in advance. |

**Determine which records can be fitted together.** Ordinary and stratified fivefold splits [both omit shuffling by default](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/model_selection/_split.py#L2729-L2738). Even after sorting by time, ordinary fivefold training can include future records for early validation folds. Hold out entire entities when predicting new entities. Use rolling splits by prediction time for future predictions and check that training labels were available by each cutoff. When both restrictions apply, verify the training and validation indices for every fold.

**Fit learned transformations inside each training fold.** To isolate preprocessing, class weights and candidate ranges strictly, predefine the candidate grid and eligible index pairs. Use [`GridSearchCV`](https://scikit-learn.org/1.7/modules/generated/sklearn.model_selection.GridSearchCV.html) on a complete `Pipeline` containing preprocessing and an ordinary estimator. To hold the penalty fixed on the mean-loss scale, convert parameters using each training fold's $W$. Fit folds individually if a fixed $C$ grid cannot express this conversion. With `refit=True`, the search fits the selected configuration again on every row passed to it. Keep any rows reserved for calibration or independent assessment outside that call.

**Choose the fit to deliver.** Follow [Chapter X §7.1](../fitting/refit.md#71-choose-which-fitted-model-or-models-to-deliver) to retain a selected fit, pool eligible rows for a refit, repeat selection with a new stopping set, or retain the fold models. If automatic refitting would implement a different rule, set `refit=False` and retain or reproduce the required fits separately. If you pool rows, decide whether to retain $C$ or recompute it from the new $W$ to preserve the mean-loss penalty. Check whether the calibration procedure still applies ([Chapter XI §6.2](../predictions/calibration.md#62-specify-which-fitted-objects-handle-each-new-request)) and assess the complete procedure on separate data.

**Reported check.** For $x_i=i$, $y_i=i\bmod 2$, $i=0,\ldots,11$, the comparison used the same three stratified folds without shuffling, $C\in\{0.1,1\}$, `lbfgs`, negative log loss as the score, `max_iter=1000`, one process, no pipeline caching and a refit after selection. Logging row counts in `StandardScaler.fit` showed one call with 12 rows when the scaler preceded `LogisticRegressionCV`. Features from inner validation folds had entered standardization. Searching the complete pipeline with a scaler and `LogisticRegression` produced six calls with eight rows each, then one final call with 12.
