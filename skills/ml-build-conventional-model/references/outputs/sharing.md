# Share structure across outputs

Chapter IX · [§1–2](../ranking/objective.md) · [§3](../ranking/observation.md) · [§4–5](../ranking/fit.md) · [§6–7](supervision.md) · **§8** · [§9–10](dependence.md) · [§11–12](constraints.md)

Compare separate fits with specific shared features, directions or splits. Check each required output as well as the aggregate.

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. LightGBM 4.6.0, CatBoost 1.2.8 and XGBoost 3.4.0 comparisons concern particular source operations.

Central processing unit (CPU).

## 8. Which outputs warrant joint estimation?

**Start with separate fits. If other columns' labels can change an estimate, locate the step responsible and ask whether it can improve the delivered prediction.** Estimating conditional means or marginal probabilities separately permits conditionally dependent responses. For example, with jointly observed outputs, weighted squared loss, and given inputs $x$,

$$
\mathbb E\!\left[\sum_j\lambda_j(Y_j-a_j)^2\mid x\right]
=\sum_j\lambda_j\left\{\operatorname{Var}(Y_j\mid x)+
[\mathbb E(Y_j\mid x)-a_j]^2\right\}.
$$

With $\lambda_j>0$ for all columns and separately selectable actions, the optimal action requires only each conditional mean. This holds even with perfectly correlated errors. Whether joint estimation improves finite-sample predictions depends on whether different responses provide evidence about **the same unknown quantity**. With joint costs or hard action constraints, check the statistics required under §6 separately.

| Shared property | Minimal comparison | What other outputs can supply | First failure to check |
|---|---|---|---|
| Same design or kernel matrix | Multicolumn ridge or kernel ridge with fixed parameters | Reusable matrix factorization with separate column estimates | Confusing computation savings with predictive gain |
| Few useful inputs, possibly different effect sizes | Columnwise least absolute shrinkage and selection operator (Lasso) versus a multitask group penalty | Evidence about which inputs to retain | Weak effects unique to a few columns shrink away, or strong effects retain unrelated coefficients |
| Several input directions explain all responses | Full-rank and reduced-rank regression | Estimates of a common predictive subspace | Losing low-variance directions with high decision value |
| Similar useful thresholds and partitions | Separate, grouped, and fully shared trees | Joint selection of split locations | Units or task frequency dominate splits, leaving some outputs without suitable leaves |
| Earlier states change later distributions | Separate predictions and chains from §9 | Conditional distributions or features built from earlier predictions | Training uses states unavailable at request time |

### 8.1 Locate sharing by perturbing one output

Keep the design of shared coefficients, partitions and neighborhoods here. If the proposed change couples independent predictors or changes the information each stage learns from, use `ml-design-approach` to compare the complete alternatives. For a shared neural encoder that must learn jointly with the outputs, use `ml-build-deep-learning` to design the encoder and its updates.

Hold training data, input transforms, weights, random state, and hyperparameters fixed except for one or more observed responses in column $k$. Compare fitted parameters in column $j\ne k$ and raw predictions on a fixed check set. Restore automatic tuning, cross-column calibration, and output corrections one at a time. Record the first divergence. For parallel reductions or approximate solvers, measure variation on repeated identical inputs first. A perturbation may have no effect simply because it leaves the chosen split, active set, or optimal parameter unchanged.

**Kernel ridge regression.** Use the same positive semidefinite kernel and training rows, unit weights, no intercept, and a common fixed penalty $\alpha>0$. Minimize summed squared errors across outputs plus $\alpha$ times the sum of squared function norms in the kernel space. Write $Y$ for the response matrix, $K$ for the training Gram matrix, and $k_x$ for the column of kernel values between training rows and $x$. A solution satisfies

$$
(K+\alpha I)C=Y,\qquad
\widehat f_j(x)=k_x^\top (K+\alpha I)^{-1}Y_{\cdot j}.
$$

Changing any other response column leaves $\widehat f_j$ unchanged. Factor the left matrix once to solve for multiple right-hand sides. Distinct $\alpha_j$ preserve separability but can require different left matrices. With different observation masks, take kernel submatrices over each observed set. Filling unknown responses with zero to retain a common matrix would change the fit. In scikit-learn 1.7.1, [`KernelRidge.fit`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/kernel_ridge.py#L197-L216) calls a [kernel matrix solver](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_ridge.py#L223-L278) with separate branches for common and differing penalties.

**Reported check.** Let

$$
K=\begin{pmatrix}2&1\\1&2\end{pmatrix},\quad
K(K+I)^{-1}=\frac18\begin{pmatrix}5&1\\1&5\end{pmatrix}.
$$

Run `KernelRidge(kernel="precomputed", alpha=1).fit(K,Y).predict(K)`, first with $Y=I_2$, then with the first row's second entry changed to 2. The first predicted column stayed $(5,1)^\top/8$ while the second changed from $(1,5)^\top/8$ to $(11,7)^\top/8$. Selecting a common $\alpha$ to minimize summed validation losses would allow the second column to affect the first through that choice. Report changes at fixed penalty and after retuning separately.

Correlated errors alone need not yield a gain from joint estimation. Consider unpenalized multivariate linear regression with a common full-column-rank design $X$, independent rows, and the same positive definite error covariance $\Sigma$ across outputs for each row. Generalized least squares gives $X^\top(Y-XB)\Sigma^{-1}=0$ for coefficient matrix $B$. Right multiplication by $\Sigma$ recovers the normal equations for columnwise least squares. Covariance across outputs still affects joint uncertainty. This cancellation may fail with different training rows, different design matrices, or a penalty linking columns.

### 8.2 Select features jointly, estimate shared directions, or pool coefficients directly

These assumptions differ in strength. A field can help two outputs with opposite signs. Share selection while estimating slopes separately to retain that possibility. Before constraining coefficient differences directly, align response direction, units, and scale.

**Joint input selection.** Let $X$ have $n$ rows and $p$ columns. Assume complete responses and centering on the training data. One multitask Lasso objective is

$$
\min_B\ \frac{\|Y-XB\|_F^2}{2n}
+\alpha\sum_{k=1}^p\|B_{k\cdot}\|_2.
$$

Set $R_{-k}=Y-\sum_{h\ne k}X_{\cdot h}B_{h\cdot}$ and $z_k=X_{\cdot k}^\top R_{-k}/n$. If $X_{\cdot k}^\top X_{\cdot k}/n=1$, the row subproblem minimizes $\|b-z_k\|_2^2/2+\alpha\|b\|_2$. A nonzero solution points along $z_k$ with length $(\|z_k\|_2-\alpha)_+$, where $u_+=\max(u,0)$. Columnwise Lasso instead compares each component's absolute value separately with $\alpha$. This gives a direct diagnostic. A component below its individual threshold can retain a shrunken coefficient because other columns lift the row above threshold. This might preserve a weak effect supported by shared signal or retain noise.

**First penalty range.** Under this centered, unweighted objective with unconstrained coefficients, all rows of $B$ can be zero at an optimum when $\alpha\ge\alpha_{\max}=\max_k\lVert X_{\cdot k}^\top Y\rVert_2/n$. This follows from the row condition at $B=0$. Fix response units and input scaling before computing the threshold within each training fold. For a positive threshold, use the fractions in [Chapter IV §3.4](../linear/penalty.md#34-set-the-initial-search-range-from-the-problem-scale). Compute separate thresholds for independent fits. With the same denominator and row penalty, multiplying column $j$ of $Y$ by $c_j$ multiplies its contribution to the gradient vector by $c_j$. Weighting its squared loss by $v_j$ instead multiplies that component by $v_j$. Recompute the row norms after either change. With cell masks, different denominators or unpenalized terms, first fit the unpenalized terms on eligible responses and use the gradient of the actual loss there.

If the joint penalty removes fields needed by a critical output, compare weaker shrinkage and separate selection. When a few large responses keep noisy fields active, check the intended scales and compare stronger shrinkage against the independent fits. Judge each output in its delivery units.

**Reported check.** Take $X=(-1,1)^\top$ and both responses $0.8X$. With `alpha=1, fit_intercept=False` in scikit-learn 1.7.1, `Lasso` returned 0 for both, while [`MultiTaskLasso`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_coordinate_descent.py#L2740-L2757) returned $0.8-1/\sqrt 2\approx0.092893$ for both. Equal $\alpha$ isolates penalty behavior here. Tune each model separately for selection. The returned `coef_` has outputs as rows and features as columns, corresponding to $B^\top$. This version's multitask [fit interface](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_coordinate_descent.py#L2641-L2705) has no cell mask or sample weight argument. If each column requires normalization on a different observed set, implement the objective in §7 before applying the corresponding optimality conditions.

[Obozinski, Wainwright, and Jordan (2011)](https://doi.org/10.1214/09-AOS776) study recovery of nonzero rows under particular random designs and noise. Evaluate predictive risk, raw field acquisition cost, and benefit to weak tasks separately. When a field expands to multiple encoded columns, the objective selects each encoded column separately. To save acquisition cost, remove every dependency on the field across outputs. Group its encoded columns and coefficients in a single penalty group, or remove all derived inputs explicitly and refit. Check interactions and fallback paths too. For partial sharing, write $B$ as a sum of a row-sparse shared component and an elementwise sparse task-specific component, with separate penalties. See [Jalali et al. (2010)](https://proceedings.neurips.cc/paper/2010/hash/00e26af6ac3b1c1c49d7c3d79c60d000-Abstract.html). Interpreting these components as established operational mechanisms would require further identification evidence.

**Shared directions.** With many relatively dense inputs, outputs may depend on a few common linear combinations. Reduced-rank regression restricts $\operatorname{rank}(B)\le r$. Let $P_X$ denote orthogonal projection onto the column space of $X$. For complete, equally weighted squared loss without further penalties,

$$
\|Y-XB\|_F^2=\|(I-P_X)Y\|_F^2+\|P_XY-XB\|_F^2.
$$

A singular value decomposition of $P_XY$ truncated to its first $r$ terms gives an optimal fitted matrix. It stays in the column space of $X$, so a pseudoinverse of $X$ yields one coefficient solution. Tied singular values at the cutoff can give nonunique directions. Compute projected values using an orthogonal–triangular (QR) factorization or singular value decomposition to avoid forming the $n\times n$ projection matrix. Principal component analysis of $Y$ alone can retain high-variance directions that $X$ cannot predict. Missing cells, nonuniform weights, and other losses generally invalidate this closed form. See [Izenman (1975)](https://doi.org/10.1016/0047-259X(75)90042-1).

**Reported check.** Set $X=I_2$, no intercept, $Y=\operatorname{diag}(2,c)$, and allow only rank one. Use NumPy `linalg.lstsq` for the full-rank fit and `linalg.svd` to truncate fitted values. The fitted matrix was $\operatorname{diag}(2,0)$ at $c=1$ and $\operatorname{diag}(0,3)$ at $c=3$. Even after restoring column two's prediction to its original units, column one went from an exact fit to zero. The rank constraint transmitted a change in column two's units to column one, unlike fixed kernel ridge in §8.1. For each candidate rank below, record which outputs exceed their loss tolerances on held-out requests. Total energy explained by the leading singular values alone cannot protect critical outputs on smaller scales.

With the same complete rows, unpenalized squared loss and common design, unrestricted least squares gives the same fitted columns as separate least squares. Use that result once. Retain separately tuned models as an additional comparison if they use different predictors, penalties or eligible histories. Compare rank one with the unrestricted fit when $\operatorname{rank}(P_XY)>1$. Increase the rank, for example by doubling it up to $\operatorname{rank}(P_XY)$, if omitted directions explain repeatable errors on held-out development requests. Inspect each important output in its original units. Stop increasing rank when the added direction gives no useful gain. If a shared direction sacrifices a required output, compare a separate fit for that output before accepting lower average loss. If that output still fails its requirement at affordable ranks, separate it and reassess sharing among the remaining outputs (§8.5).

**Partial pooling of slopes.** When two corresponding slopes should be close after rescaling, penalize their difference. Let $u_1,u_2$ be independent-fit scalar estimates with positive curvatures $h_1,h_2$. For exact quadratic losses, minimize

$$
\frac12\sum_{j=1}^2 h_j(b_j-u_j)^2+\frac{\rho}{2}(b_1-b_2)^2,\qquad \rho\ge0.
$$

The two stationarity equations give

$$
b_1-u_1=\frac{\rho h_2}{h_1h_2+\rho(h_1+h_2)}(u_2-u_1).
$$

The denominator choice in §7 thus controls how much information each column borrows. For the same mean square of the design column, curvatures grow with sample counts when fitting error sums and can be equal when fitting mean squared errors. At $h_1=1,h_2=9,\rho=1$, column one moves $9/19$ of the gap toward column two, which moves only $1/19$ toward column one. Normalizing both curvatures to 1 gives $1/3$ in each direction. If $u_j$ are independent and unbiased with variances $v_j$ and true parameters $\theta_j$, and column one moves a fixed fraction $a$, its change in mean squared error relative to separate estimation is

$$
-2av_1+a^2[v_1+v_2+(\theta_2-\theta_1)^2].
$$

For fixed $a>0$ under these conditions, column one improves only if $a[v_1+v_2+(\theta_2-\theta_1)^2]<2v_1$. A more precise second column alone offers no guarantee. With estimates from the same records, add $2a(1-a)\operatorname{Cov}(u_1,u_2)$ to the difference. This calculation indicates what to measure. Avoid choosing $\rho$ by treating one noisy coefficient difference as the true parameter difference.

For these two quadratic losses, $\rho=h_1h_2/(h_1+h_2)$ halves the difference between the fitted slopes relative to independent fits. Compare this trial setting with the two extremes of independent fits ($\rho=0$) and one common slope. Recalculate the curvatures if the loss denominator changes. Increase pooling only if it stabilizes the less precise estimate without unacceptable loss elsewhere. Reduce it or separate the slopes when errors move systematically in opposite directions. In a multivariate fit, correlations between slopes can change this calculation.

### 8.3 Output units determine split weights in shared partitions

A multi-output squared-error tree can send all outputs down one path and estimate their means separately within a leaf. Suppose $d$ outputs are complete, row weights $w_i$ apply equally across columns, node $A$ has total weight $W_A$, and its children are $L,R$. For impurity equal to the average weighted variance across outputs, the within-node reduction is

$$
\Delta_A=\frac{W_LW_R}{W_A^2d}\sum_{j=1}^d(\bar y_{Lj}-\bar y_{Rj})^2 .
$$

For a tree-wide decrease threshold, multiply by $W_A/W_{\mathrm{root}}$ as well. Multiplying column $j$ by $c$ multiplies its score contribution by $c^2$. To split by a weighted sum of output squared errors with $\lambda_j>0$, multiply columns by $\sqrt{d\lambda_j}$ before fitting and divide predictions back afterward. Omit a common multiplier if only split order matters. With minimum impurity decrease or cost-complexity pruning thresholds, even this multiplier can alter the tree. Standardizing outputs weights original-scale squared errors by inverse training variance, so check near-constant columns first. This conversion requires common row weights and squared loss. A column scale cannot replace column-specific node statistics when denominators differ and masks vary across rows.

**Reported check.** Use the four combinations $(x_1,x_2)\in\{0,1\}^2$ with equally weighted responses $(2x_1,cx_2)$. In scikit-learn 1.7.1, `DecisionTreeRegressor(max_depth=1, random_state=0)` split by [multi-output mean squared impurity](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_criterion.pyx#L1073-L1119).

| $c$ | Decrease on $x_1$ | Decrease on $x_2$ | Observed split | Predictions restored to units of $(2x_1,x_2)$ |
|---|---|---|---|---|
| 1 | $1/2$ | $1/8$ | $x_1$ | $(2x_1,1/2)$ |
| 3 | $1/2$ | $9/8$ | $x_2$ | $(1,x_2)$ |

Column one's training data were identical. Changing only column two's units moved column one from exact predictions to a constant 1. To share only input reading and configuration, try [columnwise fitting with `MultiOutputRegressor`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/multioutput.py#L273-L285). Explicit separate models are easier to check for different masks, features, monotonic directions, or hyperparameters. Supplying `monotonic_cst=[1,0]` to the two-output tree above raised [`ValueError`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_classes.py#L394-L400). Exclude this option before training under a hard monotonicity requirement in this version.

**Reported check of whether one boosting call shares splits.** Use the same four inputs in order $(0,0),(0,1),(1,0),(1,1)$ with responses $(2x_1,cx_2)$. XGBoost 3.2.0 [`multi_strategy`](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/multioutput.html) offers separate trees per output, `one_output_per_tree`, or vector leaves, `multi_output_tree`. Vector leaves route all outputs down the same path with separate component updates in each leaf. Support remains experimental in this version.

Use `float32` inputs and responses with `xgb.DMatrix` and `xgb.train` for one CPU round. Set `objective="reg:squarederror", tree_method="hist", max_depth=1, eta=1, base_score=0, reg_lambda=1, reg_alpha=0, gamma=0, min_child_weight=1, nthread=1, seed=0` without row or column subsampling. At zero initial scores, the negative gradient sum in node $A$ for column $j$ equals response sum $S_{Aj}$ and the second derivative sum equals row count $n_A$. The [leaf and score formulas](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/param.h#L232-L307) give component update $S_{Aj}/(n_A+1)$. The vector tree uses [summed child scores minus parent scores across components](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/hist/evaluate_splits.h#L504-L558), on the scale of `loss_changes` in JavaScript Object Notation (JSON), without a factor of $1/2$. Both possible splits give two children with two rows each. Hence

$$
G=\sum_j\left(\frac{S_{Lj}^2+S_{Rj}^2}{3}-\frac{S_{Aj}^2}{5}\right),\qquad
G(x_1)=\frac{32-2c^2}{15},\quad G(x_2)=\frac{8c^2-8}{15}.
$$

| Strategy | $c$ | Observed split in one round | Root gain | Prediction vector after restoring column two's units |
|---|---:|---|---|---|
| Separate trees | 1 or 3 | Two trees split on $x_1,x_2$ respectively | $32/15,8c^2/15$ respectively | $(4x_1/3,2x_2/3)$ |
| Vector leaves | 1 | One tree splits on $x_1$ | $2$ | $(4x_1/3,1/3)$ |
| Vector leaves | 3 | One tree splits on $x_2$ | $64/15$ | $(2/3,2x_2/3)$ |

Each additional leaf incurs regularization for every output component. At $c=1$, splitting on $x_1$ leaves identical child means for column two, yet its gain contribution is $2/3-4/5=-2/15$. Raising only [`gamma`](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/hist/expand_entry.h#L198-L216) to 2.05 still permits a separate tree to split for column one. The vector tree retains the root and predicts $(4/5,2/5)$ for all four rows. Setting `reg_lambda=0` then restores gain 4 and a split for the vector tree. Recalculate leaf penalties and split thresholds when switching.

Saving each model as JSON and reloading preserved predictions element by element for all four rows. Changing the first row's second response to NaN triggered [label validation](https://github.com/dmlc/xgboost/blob/v3.2.0/src/data/data.cc#L563-L569) during `DMatrix` construction. With different observed rows by column, filter and fit separately or check CatBoost `MultiRMSEWithMissingValues` in §7.5. Shared vector outputs alone cannot establish that ordinary `MultiRMSE` ignores missing responses.

**Another source of dependence in multilabel classification trees.** In scikit-learn 1.7.1, `DecisionTreeClassifier` accepts one class weight dictionary per output. It [multiplies column weights together](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/utils/class_weight.py#L203-L231) and [then by sample weights](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_classes.py#L361-L368), producing one row weight vector used by all outputs. With three identical inputs, labels $(0,0),(0,1),(1,1)$, `class_weight=[{0:1,1:3},{0:1,1:2}]`, and `random_state=0`, observed root weight was $1+2+6=9$ and positive probabilities were $6/9,8/9$. Applying each column's own weights separately would give $3/5,4/5$. Even in a single fixed leaf, another column can change a probability. For independent task cost adjustments, check root and leaf denominators before choosing separate fits or moving costs into the decision rule.

### 8.4 Account for trees per output, total trees, and memory

**Reported check of predicting the central four pixels from known pixels.** Use the 1,797 images of size $8\times8$ from scikit-learn 1.7.1 [`load_digits`](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_digits.html). Flatten in row order with zero-based indices. Use columns 27, 28, 35, and 36 as upper left, upper right, lower left, and lower right responses respectively. The remaining 60 columns are inputs. Retain grayscale values 0 through 16. Digit class serves only for stratified splitting. Training and held-out rows and their order match the kernel classification example in [Chapter VIII §5.7](../specialized/kernels.md#57-separate-bandwidth-estimation-rule-and-approximation-error-on-identical-inputs). Pixel losses here are not numerically comparable to digit classification losses.

Compare four independent forests, two dual-output forests for the upper and lower rows, and one four-output forest. Every forest uses 1,347 rows with four complete columns and identical denominators. Run `ExtraTreesRegressor` on CPU with `n_jobs=1` and `min_samples_leaf=2`, all rows and all input columns eligible, and remaining defaults from this version. Trees convert inputs internally to single precision. Within each run, use the same seed for every forest and repeat for seeds 0 through 4. Compute per-column original-scale mean squared errors over 450 rows. Average equally over columns and runs. Report the summed sizes of node and node-value arrays across all forests, averaged across runs in mebibytes (MiB), excluding objects, working buffers, and copies during loading.

| Grouping | Trees per forest | Total trees | Upper left | Upper right | Lower left | Lower right | Column mean | Arrays (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent | 16 | 64 | 8.26577 | 7.12481 | 8.59682 | 9.26710 | 8.31362 | 4.025 |
| Upper and lower | 32 | 64 | 8.20620 | 7.34283 | 8.65711 | 7.95055 | 8.03917 | 5.190 |
| Fully shared | 64 | 64 | 8.17534 | 6.64951 | 8.46541 | 8.28031 | 7.89264 | 6.549 |
| Independent | 26 | 104 | 7.91188 | 6.76217 | 8.24883 | 8.95675 | 7.96991 | 6.539 |
| Upper and lower | 40 | 80 | 8.13719 | 7.17979 | 8.59144 | 7.89928 | 7.95192 | 6.485 |
| Independent | 64 | 256 | 7.59588 | 6.56545 | 8.15662 | 8.48864 | 7.70165 | 16.094 |
| Fully shared | 256 | 256 | 8.01471 | 6.51027 | 8.17939 | 8.14761 | 7.71300 | 26.206 |

The three comparisons answer different questions.

1. **Limit total trees to 64.** Sharing gives each pixel predictions from more trees. Grouping by upper and lower rows reduced mean loss by 0.27445 relative to separate fits, yet upper right and lower left losses rose by 0.21802 and 0.06029. A reduction of 1.31655 for the lower right alone concealed both declines. Equal tree count need not imply equal latency. Vector leaves are wider and path lengths may change.
2. **Use 64 trees per column.** Full sharing changed the four losses by $(+0.57946,+0.08405,+0.30879,-0.20833)$ relative to separate fitting. Mean absolute differences in predictions on the same rows, averaged over rows and seeds, were $1.00621,0.74203,0.86796,0.91278$ grayscale units. To judge shared splits themselves, start here because the number of trees averaged per output is fixed.
3. **Keep array size near 6.5 MiB.** Comparing 64 shared trees against 26 independent trees per column reduced mean loss by 0.07726. Upper left and lower left losses increased by 0.26346 and 0.21659. Averaging paired differences across five runs and four columns within each image yielded only 239 negative differences out of 450. Treating held-out images as independent and fits as fixed for this calculation, dividing the sample standard deviation of 450 differences by $\sqrt{450}$ gave standard error 0.20462. This conditional estimate excludes training resampling variation and possible dependence among images from one writer. Five seeds do not increase the held-out sample fivefold.

**Change one task's weight only.** With 64 fully shared trees, `scale=(1,1,1,2)` quadruples the relative split weight of the lower right while evaluation remains on the original scale. Lower right loss fell from 8.28031 to 7.87752. The other losses rose to 9.26310, 7.04113, and 9.21716 respectively. Mean loss became 8.34973. Fixed rows, output meanings, and hyperparameters isolate the preference that changed partitions. These results check a mechanism on one split. If they inform grouping, weights, or tree count, reserve independent data for final acceptance.

### 8.5 Locate the step to separate when transfer hurts an output

Negative transfer occurs when introducing other tasks worsens a specified output's performance in the target population. A difference on a fixed evaluation set still requires assessment of sampling variability. Retain at least three kinds of evidence.

- **Available information.** For each column, compare training rows, observations, independent sources, time span, and features available at prediction time under separate and shared fits. When a shared implementation requires complete rows, add a separate fit on that same complete subset. Comparing the two separate fits shows the cost of discarding samples. Comparing separate and shared fits on the same subset addresses the sharing mechanism.
- **Loss contributions.** Fix the affected column's data and evaluation rule. Reconstruct the denominators, weights, and units from §7. Vary the denominator, relative weight, grouping, or rank one at a time. Report paired loss differences, prediction changes, and fallback rates separately for low-coverage groups, long horizons, and common requests. If deterioration appears only after postprocessing, retain the original fit and inspect output correction in §11.
- **Permitted deterioration.** Screen by each column's agreed tolerance before comparing aggregate quality and cost among survivors. Separate columns with distinctive structure first. Compare sharing all remaining columns, grouping them by dependence, and fitting all independently. If maintaining the main task requires greater auxiliary weight, recheck the requirement under longer auxiliary label delays or more missing labels.

[Schmid et al. (2023)](https://doi.org/10.1016/j.csda.2022.107628) compare multivariate tree ensembles directly with separate trees under different splitting and stopping rules. Deployed systems may change sharing and computation together. In an online experiment on YouTube next-video recommendations, [Zhao et al. (2019, §5.2.2, Table 1)](https://doi.org/10.1145/3298689.3346997) compare shared-bottom and multi-gate mixture-of-experts models by multiplication count. At about 3.7 million multiplications for each, a four-expert model improved the watch engagement metric by 0.20% and survey satisfaction by 1.22% relative to the table's shared-bottom baseline. A larger shared-bottom model at about 6.1 million multiplications improved them by 0.10% and 1.89% relative to the same baseline. Comparing those two alternatives alone makes metric priority consequential. The experiment used neural networks. Its comparison design applies here, while effect sizes cannot be transferred to shared trees or other request populations.
