# Set up boosting and check a split

Chapter V · **§1–3** · [§4](partitions.md) · [§5](histogram.md) · [§6](xgboost.md) · [§7](lightgbm.md) · [§8](catboost.md) · [§9–10](delivery.md)

Use §1.3 to choose an implementation. For a known library follow its starting settings. Trace gradients, curvature and split eligibility here only when the loss, weights or leaf calculation are in question.

[1. Identify what each tree should correct](#1-identify-what-each-tree-should-correct) · [2. Reconstruct a split from two observations](#2-reconstruct-a-split-from-two-observations) · [3. Check the effect of a new loss on partitions and leaf estimates](#3-check-the-effect-of-a-new-loss-on-partitions-and-leaf-estimates)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. Checks of XGBoost 3.4.0, LightGBM 4.6.0 and CatBoost 1.2.8 cover selected source computations only.

Universal Binary JavaScript Object Notation (UBJSON).

**Which observations should a tree separate? How far should it move each region's prediction? When should training stop, and which part of the fitted model should make predictions?**

Two implementations trained on one feature with values 0 and 1 can produce identical partitions, leaf values and training probabilities. Yet one sends 0.75 left and the other right. Training loss, depth and leaf count cannot explain the discrepancy. The stored tests are $x<1$ and $x\le0.5$. Section 2 reconstructs the fit and §10 checks the reloaded models.

Trace the first difference through **candidate splits, split scoring, leaf estimation, accumulation across rounds and final output**. If two rows have the same initial score and identical bin indices for all available fields, trees using only those bins cannot distinguish them. Check the representation first. If hand calculations reproduce the raw score but the delivered value differs, check offsets and output transformations. More rounds address neither problem.

## 1. Identify what each tree should correct

### 1.1 Specify each update and the final prediction

Gradient-boosted decision trees (GBDTs) add a function at each round, using the current predictions to determine the next correction. For observation $i$, let $x_i$ denote the available inputs, $y_i$ the response, $w_i\ge0$ the training weight and $F_0(x_i)$ the initial raw score used in the loss. A scalar additive model with constant leaves has the form

$$
F_t(x)=F_{t-1}(x)+\eta_t u_{t,q_t(x)},\qquad
\widehat y(x)=h(F_B(x)).
$$

Here $q_t$ assigns an input to a leaf of tree $t$, $u_{t,j}$ is the correction in leaf $j$ before shrinkage, $\eta_t>0$ is the learning rate and $B$ counts rounds used. The inverse link $h$ can be logistic for binary outcomes or exponential for log means. Specify separately how to restore a reference, calibrate or choose an action. Stored leaf values may already include shrinkage.

Unless otherwise specified, adding trees leaves earlier weights fixed. Algorithms such as [Dropouts meet Multiple Additive Regression Trees (DART)](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/dart.html) can reweight earlier trees. The first $B$ rounds of the final model may then fail to reproduce the model at round $B$. Save the corresponding checkpoint if earlier predictions matter.

Gradient boosting seeks a direction that decreases empirical loss at the current function. Even an exact leaf optimum for a fixed partition leaves two questions. Can greedy search find a useful partition? Does moving in this direction help on future requests? Inspect candidates and search rules for the first and use independent validation for the second. See [Friedman (2001)](https://doi.org/10.1214/aos/1013203451) for stagewise fitting and line searches within leaves.

### 1.2 Choose depth and leaf count from the input structure

With univariate thresholds or category subsets, each leaf represents an intersection of conditions. A constant-leaf tree sums weighted region indicators. With root depth zero and maximum depth $d$, a path tests at most $d$ conditions and a binary tree has at most $2^d$ leaves. Repeated cuts refine a field without introducing another field. Trace ratios and combined categories to all their raw inputs.

| Structure or error pattern | First comparison | Evidence for proceeding |
|---|---|---|
| Smooth trends in a few continuous variables | Linear or spline regression against depth-one boosting | Check shallow trees at repeatable jumps. Examine extrapolation separately if trends must continue. |
| One field's effect depends on another | Decision stumps (one split each) against depth-two trees with inputs and target fixed | Adequate independent support and lower held-out error in the affected combinations |
| Stable behavior over most inputs but local detail matters | Leaf-wise growth under a leaf limit against shallower, more uniform trees | Reproducible local gains on new entities or periods within depth and prediction budgets |
| Many weak signals in sparse, high-dimensional inputs | Keep a regularized linear comparator. Record columns used per round. | If covering common weak signals takes many rounds, compare overall results at a common budget. |
| A positive reference is available | Direct prediction, a fixed offset and a freely fitted reference feature | Check original-scale errors, missing references and any required proportionality. |

**Capacity and search.** With a constant starting score and no cross-features, a sum of stumps stays additive on the raw score scale. At fixed remaining inputs the mixed difference

$$
F(a,b)-F(a',b)-F(a,b')+F(a',b')
$$

is zero. A nonlinear inverse link can make the corresponding probability difference nonzero. Identify the scale of the requirement and check whether derived columns already capture the relationship.

**Reported run with sufficient depth but no split.** For $(0,0),(0,1),(1,0),(1,1)$ with responses $(0,1,1,0)$, the initial least-squares mean is $1/2$. Either first split leaves both means at $1/2$ and has zero gain. A depth-two tree could represent every response, but a search requiring a positive gain cannot reach its second level. With `HistGradientBoostingRegressor`, `max_iter=4`, `max_depth=2`, `max_leaf_nodes=4`, `min_samples_leaf=1`, `learning_rate=1` and `early_stopping=False`, all four trees consisted of a root and every prediction was 0.5. Check for permissible, justified joint features. Compare alternative search strategies or explicit interactions. If random perturbation makes gain positive, verify that the interaction recurs.

**Extrapolation.** Once a numerical value exceeds all relevant thresholds, a finite sum of constant-leaf trees stops changing if other inputs and the initial score stay fixed. More trees only refine available cuts. If a known trend must continue, consider a fixed trend and a tree correction. Check that the correction remains acceptable beyond the boundary. Linear leaves behave differently (§7.4).

### 1.3 Choose an initial configuration that reveals what limits the fit

Specify prediction time, eligible records, label maturity, evaluation unit, delivered quantity and hard constraints. Keep a constant prediction or incumbent as a simple reference and retain the strongest feasible alternative. Examine training curves, curves on data eligible for stopping and errors in the regions that matter.

| Required output | Starting objective | First checks |
|---|---|---|
| Original-scale conditional mean | Squared loss, identity link | Constant solution, group totals and contributions of extreme observations |
| Event probability | Binary log loss with log-odds scores | Class direction, starting probability, population interpretation after weighting and held-out probability quality |
| Probabilities for mutually exclusive classes | Joint multinomial log loss | Class order, trees per round, component scores and probability sum |
| Conditional median or other quantile | Absolute or specified quantile loss | Partition criterion, leaf residual updates, ties, tail support and loss at each level |
| Mean count, rate or continuous amount with zeros | Poisson or appropriate Tweedie objective with log link | Response domain, exposure or offset, working curvature and original-scale errors |

Start with §5 for an existing scikit-learn numerical pipeline, §6 for sparse matrices with per-row raw scores, §7 for concentrating leaves in selected regions and controlling binning and histogram caches, or §8 for recurring unordered categories with potentially useful combinations. The initial values are engineering proposals for identifying constraints. Alternatively, [Holzmüller, Grinsztajn and Steinwart (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2ee1c87245956e3eaa71aaba5f5753eb-Abstract.html) selected defaults for boosting and other methods on 118 datasets and evaluated them on 90 disjoint datasets. Check sample size, feature types, task and search budget before comparing transferred settings with local starting values on identical splits.

Fix the objective, inputs and splits. Disable unnecessary randomization. Start with shallow trees and all rows and columns. If few splits are available, examine the restrictions in §§2–4. Increase the round budget when partitions are adequate and training and validation continue to improve. If validation worsens as training improves, check scoring scale and temporal separation before separately testing fewer leaves, stronger support requirements and a smaller learning rate. Specify evidence against each intervention. A lower leaf count with unchanged subgroup error and variability would weaken the case for further reductions.

## 2. Reconstruct a split from two observations

### 2.1 Identify how gradient and curvature limit leaf values

Suppose the data term sums losses and $\ell(y,F)$ is twice differentiable in $F$ at the current score. Fix the sample and partition and set shrinkage aside. Define

$$
g_i=w_i\frac{\partial\ell(y_i,F_i)}{\partial F_i},\qquad
h_i=w_i\frac{\partial^2\ell(y_i,F_i)}{\partial F_i^2},\qquad
G_j=\sum_{i\in I_j}g_i,\quad H_j=\sum_{i\in I_j}h_i ,
$$

where $F_i=F_{t-1}(x_i)$ and $I_j$ indexes observations in leaf $j$. Assume nonnegative curvature, separability across leaves and a constant update per leaf. Adding penalties $\lambda u^2/2$ and $\alpha\lvert u\rvert$ with $\lambda,\alpha\ge0$ gives the local quadratic approximation

$$
Q_j(u)=G_ju+\tfrac12(H_j+\lambda)u^2+\alpha\lvert u\rvert .
$$

Write $S_\alpha(G)=\operatorname{sign}(G)\max(\lvert G\rvert-\alpha,0)$. When $H_j+\lambda>0$, solving on each half-line and checking the subgradient at zero gives

$$
u_j^*=-\frac{S_\alpha(G_j)}{H_j+\lambda},\qquad
-Q_j(u_j^*)=\frac{S_\alpha(G_j)^2}{2(H_j+\lambda)} .
$$

The update vanishes for $\lvert G_j\rvert\le\alpha$. The penalty $\lambda$ shrinks low-curvature leaves more strongly. Both penalties can alter split rankings. The learning rate scales the update after selection. Even if it leaves the current partition unchanged, it changes subsequent scores and the training trajectory. When $H_j+\lambda=0$, check differentiability, substitute curvature, step limits and how the implementation handles zero curvature before proceeding.

For $h_i>0$, put $z_i=-g_i/h_i$. Up to constants in $u$, the data term is $\sum_{i\in I_j}h_i(z_i-u)^2/2$. This fits a working response with curvature weights. Accumulating $G,H$ generally avoids the loss of precision from very large $z_i$. Under squared loss, the working response is the residual. The two can differ substantially under binary log loss.

### 2.2 Separate split eligibility, ranking and objective reduction

Let parent $P$ split into $L,R$ at a cost $\gamma\ge0$ for one additional leaf. If each leaf can attain its unrestricted optimum, the net decrease in the quadratic objective before shrinkage is

$$
\Delta=\frac12\left[
 \frac{S_\alpha(G_L)^2}{H_L+\lambda}
+\frac{S_\alpha(G_R)^2}{H_R+\lambda}
-\frac{S_\alpha(G_P)^2}{H_P+\lambda}
\right]-\gamma .
$$

Filter splits by counts, curvature, permitted fields, depth and hard constraints before ranking gains. With clipped or coupled leaf values, reevaluate the objective at feasible values or identify the approximation the library actually scores. The derivation extends [Chen and Guestrin (2016, §§2.2–2.3)](https://arxiv.org/abs/1603.02754) with an absolute-value penalty.

**Convert gain thresholds in the correct units.** Distinguish the bracketed value, half that value, the net decrease after complexity costs and the change in actual loss. If the library filters on the bracketed value, a required quadratic decrease above $a$ before complexity costs corresponds to a threshold of $2a$. Check strict versus inclusive comparisons, other corrections and any prior deduction of the threshold. Exported training gain cannot measure loss reduction on independent data.

### 2.3 Verify a binary classification round

For $y\in\{0,1\}$ and log odds $F$, $p=\operatorname{sigmoid}(F)=1/(1+\exp(-F))$. The unweighted negative log likelihood is $\log(1+\exp F)-yF$. Use $\max(F,0)+\log(1+\exp(-\lvert F\rvert))-yF$ to avoid overflow. With weights,

$$
g_i=w_i(p_i-y_i),\qquad h_i=w_ip_i(1-p_i).
$$

Set $x=(0,1)$, $y=(0,1)$, observation weights $(2,1)$ and class weights $(1,2)$ in class order 0, 1. The products are both 2. Start at $F_i=0$ with $\lambda=1$, $\alpha=\gamma=0$ and learning rate $1/2$. Permit single-observation leaves and a minimum child curvature sum no greater than $1/2$ with an inclusive bound.

| Node | Effective weight | Initial probability | $G$ | $H$ | Leaf value before shrinkage |
|---|---:|---:|---:|---:|---:|
| Left, $y=0$ | 2 | 0.5 | 1 | 0.5 | $-2/3$ |
| Right, $y=1$ | 2 | 0.5 | $-1$ | 0.5 | $2/3$ |
| Parent | 4 | 0.5 | 0 | 1 | 0 |

Both children qualify. The quadratic decrease before shrinkage is $\tfrac12(1/1.5+1/1.5)=2/3$. After shrinkage the scores are $(-1/3,1/3)$ and positive-class probabilities are approximately $(0.417430,0.582570)$. The actual weighted log loss changes from $4\log2$ to $4\log(1+\exp(-1/3))$. This change excludes penalties and includes shrinkage.

**Reported runs.** Both fits used one depth-one tree. Unlisted parameters used the defaults in the named versions.

| Implementation and settings | Stored split and gain | Leaves and final scores |
|---|---|---|
| `xgb.train`, `binary:logistic`, `base_score=0.5`, `scale_pos_weight=2`, `DMatrix` row weights $(2,1)$, `max_depth=1`, `min_child_weight=0`, `reg_lambda=1`, `reg_alpha=0`, `gamma=0`, `eta=0.5` | `f0<1`, both leaves with `cover` 0.5, exported gain about 1.333333 | Approximately $-0.333333,0.333333$, consistent with `output_margin=True` |
| `HistGradientBoostingClassifier`, `loss="log_loss"`, `class_weight={0:1,1:2}`, same sample weights, `max_depth=1`, `max_leaf_nodes=2`, `min_samples_leaf=1`, `l2_regularization=1`, `learning_rate=0.5`, `max_iter=1`, early stopping off | $x\le0.5$, root gain about 1.333333 | Initial score zero. Leaf values agree with `decision_function`. |

Both returned the probabilities above. The reported gain is $4/3$ under the [XGBoost 3.2.0 node score](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/param.h#L239-L285) and [scikit-learn 1.7.1 split score](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/splitting.pyx#L1092-L1150). Applying the learning rate again to stored leaves would halve the scores incorrectly. The two splits agree on these training points. Section 10.2 examines the gap between them.

### 2.4 Rescale penalties and thresholds when weights change

Fix scores, partitions, samples and the feasible domain. If derivatives are summed with raw weights, multiplying all weights by $c>0$ multiplies $G,H$ by $c$. For $\alpha=0$ with $\lambda$ unchanged,

$$
u'=-\frac{cG}{cH+\lambda}=-\frac{G}{H+\lambda/c}.
$$

To preserve the update, multiply both $\lambda$ and $\alpha$ by $c$. The quadratic terms and gains scale by $c$. To retain the same screening, also scale the gain and minimum curvature thresholds in their own units. Keep literal row-count thresholds unchanged. Reconsider the derivation if the implementation normalizes weights, adjusts penalties by mean weight or uses weights for binning, sampling or smoothing categories.

| Change from §2.3 | Absolute final score in either leaf | Root gain from both implementations |
|---|---:|---:|
| Original weights, $\lambda=1$ | $1/3$ | $4/3$ |
| Double weights, $\lambda=1$ | $1/2$ | 4 |
| Double weights, $\lambda=2$ | $1/3$ | $8/3$ |

**Reported runs.** The split remained feasible throughout the table. From the first row to the third, the leaves were unchanged, the §2.2 decrease rose from $2/3$ to $4/3$ and exported gain doubled. Setting `min_child_weight=1` in XGBoost prevented the first split but allowed the third because each child's curvature rose from 0.5 to 1. Comparing leaf values alone can miss a topology change.

**Changing relative class weights.** Under positive multipliers $a_1,a_0$, no other selection differences and unrestricted functions, weighted log loss targets $q=a_1p/[a_1p+a_0(1-p)]$ for original conditional probability $p$. Restricted trees can also change partitions and support. Establish how training records enter the objective and check recovery on the target population. If only action costs change and probabilities remain usable, adjust the decision rule first. See [Chapter II §5.4](../targets/selection.md#54-when-can-you-recover-binary-probabilities-from-scores-fitted-after-sampling) on sampling and [Chapter XI §5.1](../predictions/calibration.md#51-match-the-calibration-requirement-to-the-use) on calibration.

### 2.5 Count the updates in a multiclass round

For $K$ mutually exclusive classes, scores $\boldsymbol F_i$, probabilities $\boldsymbol p_i=\operatorname{softmax}(\boldsymbol F_i)$ and true-class unit vector $\boldsymbol e_{y_i}$, multinomial log loss gives

$$
\boldsymbol g_i=w_i(\boldsymbol p_i-\boldsymbol e_{y_i}),\qquad
\boldsymbol H_i=w_i\left[\operatorname{diag}(\boldsymbol p_i)-\boldsymbol p_i\boldsymbol p_i^\top\right].
$$

Off-diagonal entries couple classes. A common additive shift leaves probabilities unchanged. Identify the class curvature and whether classes share partitions. See [Friedman, Hastie and Tibshirani (2000)](https://doi.org/10.1214/aos/1016218223).

| Multiclass configuration | Structure per round | Check |
|---|---|---|
| [scikit-learn 1.7.1](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/_loss/_loss.pyx.tp#L1411-L1454) histogram classification | $K$ scalar trees | Class $k$ uses $w_i p_{ik}(1-p_{ik})$. |
| [XGBoost 3.2.0](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/multiclass_obj.cu#L119-L143) `multi:softprob`, one tree per output | $K$ scalar trees | Uses $2w_i p_{ik}(1-p_{ik})$ with a positive floor. Doubling the diagonal gives a curvature bound because the sum of absolute off-diagonal entries in each row equals its diagonal. |
| LightGBM 4.6.0 `multiclass` | $K$ scalar trees | Multiplies the diagonal by $K/(K-1)$ (§7.2). |
| CatBoost 1.2.8 `MultiClass` | One shared partition with vector leaves | Check dimension, class order and leaf estimation. Do not reconstruct as $K$ independent trees. |

**Reported runs.** Three classes contributed eight rows each, with the class index as the sole input. Both scikit-learn and XGBoost used depth 1, learning rate 0.5 and two rounds. The former used `min_samples_leaf=1`, `l2_regularization=0` and no early stopping. The latter used `base_score=0.5`, `reg_lambda=0` and `min_child_weight=1`. The former stored three predictors per round and the latter six trees in total. In each, softmax after subtracting the row maximum matched the probability interface within absolute tolerance $3\times10^{-6}$. Matching output dimensions cannot justify transferring leaf values or penalties.

## 3. Check the effect of a new loss on partitions and leaf estimates

### 3.1 Derive the update for a fixed leaf

Include applicable offsets in $F_i$. Ignoring penalties and constraints for now, the original loss for a fixed leaf $I$ requires

$$
u_{\mathrm{loss}}\in\operatorname*{arg\,min}_{u}\sum_{i\in I}w_i\ell(y_i,F_i+u).
$$

Distinguish the statistics used to find $I$ from the objective used to estimate its value. Direct minimization, a penalized quadratic step and a fraction of either step can all differ. Let $r_i=y_i-F_i$ and $W_I=\sum_{i\in I}w_i>0$.

| Loss | Derivative with respect to score, omitting $w_i$ | Unpenalized correction minimizing original loss |
|---|---|---|
| Squared $(y-F)^2/2$ | $-r_i$ | $\sum w_i r_i/W_I$ |
| Absolute $\lvert r_i\rvert$ | $-\operatorname{sign}(r_i)$ with a subgradient at zero | Weighted median residual |
| Quantile $\rho_\tau(r)=r(\tau-\mathbf1\{r<0\})$, $0<\tau<1$ | $\mathbf1\{r_i<0\}-\tau$, any value in $[-\tau,1-\tau]$ at zero | Weighted $\tau$ quantile of residuals |
| Binary log loss | $p_i-y_i$ | Solve $\sum w_i\operatorname{sigmoid}(F_i+u)=\sum w_i y_i$. No finite solution if only one class has positive weight. |
| Poisson negative log likelihood, log link | $\exp(F_i)-y_i$ | For positive weighted counts, $u=\log(\sum w_i y_i/\sum w_i\exp F_i)$ |

For squared loss, the unregularized Newton step minimizes the original loss. For Poisson, let $M>0$ and $Y$ be the weighted sums of predictions and observations. The unrestricted Newton step is $(Y-M)/M$. At $Y=3M$ it gives 2, while the exact correction is $\log 3$. At $Y=0$ the step is $-1$ and the original infimum is approached only as $u\to-\infty$. Section 6.1 checks both a curvature adjustment and a step limit. A finite, modified or clipped update need not equal the exact solution.

**Counts and amounts.** For known positive exposure $e_i$ and a proportional mean, use $\log e_i$ as an offset and let trees estimate the log rate. For a weighted rate fit, verify loss, normalization, binning and support. With a Tweedie half-unit deviance, $\mu=\exp F$ and variance power $v$, the unweighted gradient and actual curvature are

$$
g=\mu^{2-v}-y\mu^{1-v},\qquad
h=(2-v)\mu^{2-v}+(v-1)y\mu^{1-v}.
$$

For a mixture of exact zeros and positive amounts, compare $1<v<2$ with a two-part prediction multiplying positivity probability by the conditional mean given positivity. Curvature depends on both $y$ and $\mu$. Multiplying both by $c>0$ adds $\log c$ to the score and scales both derivatives by $c^{2-v}$. Thus for a fixed positive exposure, converting a total to a rate requires a factor $e_i^{2-v}$ on the rate loss to match the total's score derivatives. Ordinary exposure weights coincide with this factor at $v=1$. Recheck thresholds and penalties (§2.4) for summed derivatives with this curvature. Use one held-out loss across powers to avoid comparing training deviances on different scales. See [Boucher and Coulibaly (2025, 2026 revision, §§2.3 and 3)](https://arxiv.org/abs/2502.11788v2) and the [scikit-learn pricing analysis](https://scikit-learn.org/1.7/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html).

**Custom objectives.** First check a single unpenalized leaf in one round, then permit splits. For interfaces accepting derivatives directly, verify three stages.

1. **Scores and initialization.** Record the first $F_i$ received by the callback. Check the scales of the offset, prediction interface and validation metric. Apply the inverse link exactly once. Compare native predictions, explicit raw scores and reloads on identical requests.
2. **Derivatives, weights and support.** Use central differences in smooth regions to check gradients and actual second derivatives. Check the derivation and nonnegativity of surrogate curvature separately. Give one case a large weight to confirm that $G,H$ each include it once. Near zero curvature, inspect differentiability, scale and precision. Negative curvature warrants a convexity review and possibly justified [expected information or a quadratic bound](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/advanced_custom_obj.html). Per-row floors alter leaf values and support tests. Revisit minimum curvature and penalties together.
3. **Splits and outputs.** For the same input pair, check proposed values, clipping, stored leaves and the difference after the inverse link. Verify monotonicity through reestimation and postprocessing. If a callback supplies only derivatives, the tree grower still enforces structural constraints.

**Reported run with different outputs from the same callback.** In XGBoost 3.2.0, `xgb.train` received four zeros and labels $(0,0,0,1)$, one round, depth 1, learning rate 1, `min_child_weight=0`, no penalties, no supplied initial score and no weights. The custom `obj` returned $(p_i-y_i,p_i(1-p_i))$ with $p_i=\operatorname{sigmoid}(F_i)$. All rows shared a leaf.

| Training interface | Starting raw score | `output_margin=True` after one round | Ordinary `predict` |
|---|---:|---:|---:|
| Built-in `binary:logistic` | $\log(1/3)$ | $-1.098612$ | 0.25 |
| `binary:logistic` plus `obj` | 0 | $-1$ | 0.268941 |
| `obj` alone, omitting `objective` | 0.5 | $-1.084908$ | $-1.084908$ |

In the second row, $G=H=1$ gives an update of $-1$. A [custom metric](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/custom_metric_obj.html#reverse-link-function) receives $-1$ while ordinary prediction uses the retained objective's probability transformation. Both outputs in all three cases survived reload in the Universal Binary JSON (UBJSON) format, a binary encoding of JavaScript Object Notation (JSON). This version predicts raw scores before [calling the custom objective](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/core.py#L2466-L2493). [Intercept initialization](https://github.com/dmlc/xgboost/blob/v3.2.0/src/learner.cc#L1185-L1208) then lacks the training matrix and [does not estimate the start from labels](https://github.com/dmlc/xgboost/blob/v3.2.0/src/learner.cc#L450-L465).

With `DMatrix` weights $(1,1,1,3)$ in the second row, ignoring weights in the callback left the value at $-1$ and `cover` at 1. Reading `dtrain.get_weight()` and multiplying both derivatives by weights gave $G=0,H=1.5$, a zero update and probability 0.5. This finding concerns that native callback interface.

### 3.2 Inspect both stages for absolute and quantile losses

Both losses have zero second derivative away from zero residuals. Direct substitution into the unpenalized Newton update gives a zero denominator. Some implementations use constants or sample weights as curvature for partitioning and then reestimate residual quantiles within leaves. Others smooth the objective and use residual-dependent curvature. Minimum curvature, regularization and learning rate play different roles in these implementations.

For candidate correction $u$, use the original weights to check

$$
\sum_{r_i<u}w_i\ \le\ \tau W_I\ \le\ \sum_{r_i\le u}w_i .
$$

The inequalities follow from the left and right derivatives. If a method claims exact minimization of the unpenalized empirical quantile loss, check **before shrinkage**. The optimum may be nonunique. Any point in $[1,3]$ is a median of equally weighted residuals 1 and 3. For interpolated statistics, smooth losses or constrained leaves, check the actual algorithmic commitment.

**Arithmetic check.** For responses $(1,3,9)$ and weights $(1,1,3)$ the optimal mean is $31/5=6.2$ and the median is 9. Starting at 6.2 in a single leaf, the exact median correction is 2.8. A learning rate of 0.1 gives a score of 6.48. If current predictions differ, compute their individual residuals before taking the median.

**Reported run with omitted and explicit unit weights.** For identical inputs, responses $(1,3,9)$ and $\tau=0.6$, the discrete empirical optimum is uniquely 3 at the cumulative threshold $0.6\times3=1.8$.

| Implementation and quantity inspected | No weights supplied | Explicit ones |
|---|---:|---:|
| Initial constant in `HistGradientBoostingRegressor(loss="quantile", quantile=0.6)`, one round, learning rate 1, no early stopping | 4.2 | 3 |
| XGBoost 3.2.0 `reg:quantileerror`, initial score 0, one single-leaf tree, learning rate 1 (§6.2) | 5.4 | 3 |

[scikit-learn constant fitting](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/_loss/loss.py#L620-L640) switches from ordinary to weighted percentiles when given weights. The unweighted routines use different interpolation conventions. Neither attains the empirical optimum here. Small leaves and many ties can amplify the effect on tail predictions. Fix the weight interface and quantile definition before comparing final losses.

Check initialization, split scoring and final update separately. Sections 6.2–6.3 examine XGBoost 3.2.0 reestimation and changes in 3.4.0. Sections 7.2 and 8.4 examine weighted percentiles in LightGBM 4.6.0 and the weights used in CatBoost scalar reestimation.

### 3.3 Measure support in units relevant to the objective

Row count $n_I$, total weight $W_I$, curvature $H_I$ and independent source count can differ substantially. Measure weight concentration with

$$
n_{\mathrm{w}}=\frac{(\sum_{i\in I} w_i)^2}{\sum_{i\in I}w_i^2}
$$

Under independent homoscedastic noise, this is the effective sample size of a fixed weighted mean. Outcome-dependent partitioning and dependence within entities prevent general use for inference on leaf predictions. To describe curvature concentration, substitute nonnegative $h_i$ for the weights, label the quantity explicitly and leave it undefined when the denominator is zero.

| Target or risk | In training | On held-out data |
|---|---|---|
| Event probability | Positive and negative counts, independent event sources, largest weight share and $H_I$ | Errors near 0 and 1, log loss and calibration by group |
| Counts or rates | Exposure, total count, share from one source and all-zero leaves | Aggregate error and bias direction by exposure and prediction |
| High quantiles | Weight below, above and at the estimate, independent entities supporting the upper tail | Quantile loss and frequencies strictly below and at or below the estimate. Check dependence on a few sources. |
| Small groups with large weights | Disagreement between counts and weighted statistics | Refit across independent sources or periods. Check prediction changes, coverage and worst-group cost. |

One hundred unit-weight records contribute curvature 25 at $p_i=0.5$ and about 0.0999 at $p_i=0.999$. A true negative in the latter group still contributes a positive gradient near 1. A few errors can dominate despite a large count. Test stronger curvature requirements, step limits (§6.1) and corrections to erroneous weights separately. Check representation and coverage first for previously unseen entities.

### 3.4 Verify the interpretation of probabilities and quantiles

For log loss training, still assess log or Brier loss, discrimination and observed frequencies in critical ranges on the target population. Class proportions, selection, tree capacity and stopping all affect probabilities. For useful ordering but unreliable probabilities, fit a calibration mapping on eligible held-out or out-of-fold scores and test independently. [Niculescu-Mizil and Caruana (2005)](https://icml.cc/Conferences/2005/proceedings/papers/079_GoodProbabilities_NiculescuMizilCaruana.pdf) examined distortion and calibration using boosting methods that differ from modern log-loss implementations. Do not assume a particular distortion.

For continuous responses check coverage against $\tau$. With point masses report estimates of both $P(Y<\widehat q_\tau)$ and $P(Y\le\widehat q_\tau)$. Inspect periods, critical groups and prediction ranges even with adequate overall coverage. For multiple levels, report the fraction of requests with crossings and the largest violation. Reassess each level after any rearrangement.

**Crossing quantiles.** The [XGBoost 3.4.0 prediction transformation](https://github.com/dmlc/xgboost/blob/v3.4.0/src/objective/quantile_obj.cu#L176-L196) sorts multiple quantile outputs within rows. Inspect raw and transformed outputs separately during migration. Order across levels differs from monotonicity in an input at a fixed level. See [Chapter IX §11.3](../outputs/constraints.md#113-sorting-projection-and-joint-fitting-yield-different-answers) for the loss change under [rearrangement](https://doi.org/10.3982/ECTA7880), alternatives to sorting and the version checks. Use [Chapter XI §4.4](../predictions/structure.md#44-correct-quantile-and-ordinal-outputs) to check per-level loss and coverage after delivery.
