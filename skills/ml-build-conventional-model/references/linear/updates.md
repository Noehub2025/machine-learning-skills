# Update or replace a linear fit

Chapter IV · [§1–2](fit.md) · [§3](penalty.md) · [§4](response.md) · [§5](classes.md) · [§6](robust.md) · [§7–8](solver.md) · **§9–10**

Specify which past observations should still count and which optimizer state must survive. Use §10 to distinguish a training failure from an insufficient model.

[9. Fit in batches, learn incrementally and reuse state](#9-fit-in-batches-learn-incrementally-and-reuse-state) · [10. Locate failures before delivery and decide when to stop](#10-locate-failures-before-delivery-and-decide-when-to-stop)

Reported checks used scikit-learn 1.7.1. The ordinal check used a direct SciPy fit. The statsmodels 0.15.0 and Vowpal Wabbit notes use source or documentation.

Stochastic gradient descent (SGD). Follow the regularized leader (FTRL).

## 9. Fit in batches, learn incrementally and reuse state

### 9.1 Specify what the next batch should change

| Operation | Effect on the objective | What to retain or recompute |
|---|---|---|
| Continue optimization on the original data | Unchanged | For exact continuation, restore all solver state, record order and random state. Passing only coefficients initializes a new run. |
| Read one fixed training set in batches | Intended objective unchanged, but order can affect finite-pass results | Fix the feature definitions, weight denominator, number of passes and learning rate schedule. Check the last incomplete batch. |
| Incorporate newly available eligible labels | Effective sample and relative contributions may change | Record label arrival times, update times, rules for repeated inclusion and cumulative learning rate state. |
| Keep a recent window or downweight old records | Changes | Define how to remove records leaving the window. Gradient steps on new batches alone rarely erase past contributions exactly. |
| Initialize a new problem from an old solution | Objective or parameterization may change | Convert compatible parameters first and reassess feasibility and stopping accuracy. Equivalence to a refit requires evidence. |

Exact updates are sometimes possible for low-dimensional squared loss. Let $M=\sum_i w_i d_i d_i^\top$, $b=\sum_i w_i d_i(y_i-o_i)$ and $P$ be diagonal with 0 for the intercept and 1 for each slope. Under the pure ridge convention of §3.1, the solution satisfies

$$
(M+W\lambda_2 P)\theta=b .
$$

With a fixed design, weight rule and offsets, accumulate $M,b,W$ in batches and subtract contributions as records leave the window. This requires access to the previous contributions of deleted or revised records. For ill-conditioned problems, check for accumulated precision loss after repeated additions and subtractions. Rebuild the factorization when necessary and compare with a batch solution. Storage for $M$ grows quadratically, usually making it impractical for very large vocabularies.

Logistic regression curvature contains $q_i(1-q_i)$, which changes with the parameters. Gradients and Hessians at an old point generally cannot reconstruct the objective exactly at a new one. A local update can be a useful approximation. Compare it with a full fit at the same cutoff. For strict record removal requirements, inspect other dependent state such as vocabularies and historical statistics.

### 9.2 Coordinate the learning rate, batches and regularization

For differentiable record losses, let $\ell_i'$ denote the derivative with respect to the score. Sampling record $i$ with probability $p_i>0$ gives the following unbiased gradient estimate for the weighted mean data term on a fixed training set.

$$
g_i=\frac{w_i}{Wp_i}\ell_i'd_i.
$$

This assumes sampling at the stated probabilities and comparison at the same parameter point. Uniform sampling gives the factor $nw_i/W$. Sampling in proportion to $w_i/W$ and then multiplying the gradient by $w_i$ gives high-weight records extra influence a second time. Stream arrivals may violate the sampling assumption. Specify the actual order and target population.

For a quadratic penalty, an ordinary SGD step is

$$
\theta_{t+1}=\theta_t-\eta_t^{\mathrm{step}}(g_i+\lambda_2P\theta_t).
$$

Here $\eta_t^{\mathrm{step}}$ denotes the learning rate. Libraries may delay shrinkage on sparse coordinates, average parameters or use a separate intercept step. A batch model's `alpha` alone does not determine the effective penalty of a batchwise update. In particular, check whether regularization strength also enters the learning rate formula.

**Choose an initial step.** Fix input scale and order. For unweighted, single-record updates under half squared loss without a penalty, the new residual on that record is $r_i(1-\eta_t^{\mathrm{step}}\lVert d_i\rVert_2^2)$. If $0<\eta_t^{\mathrm{step}}\lVert d_i\rVert_2^2<2$, its nonzero absolute residual decreases. Inspect high-norm records to see whether the initial step is too aggressive. The condition concerns only the current record and cannot establish a decrease in total risk. Include the corresponding weight factor for heavily weighted records.

On an eligible training prefix, compare the reference step with one tenth of that step at fixed order and pass count. If progress remains slow and steady without oscillation, raise the step or add passes. Record cumulative steps when comparing time windows. Under a stationary distribution, compare decaying steps and parameter averaging. Under continuing drift, examine how older parameter values affect recent errors. For fast adaptation, specify the window for comparing old and new predictions.

**Reported order check.** The check used `SGDRegressor(loss="squared_error", penalty=None, fit_intercept=False, shuffle=False, learning_rate="constant", eta0=0.5, random_state=0)`, a constant feature of 1 and a zero initial coefficient. Each `partial_fit` call received one row. Responses in order $(0,2)$ gave a coefficient of 1. Order $(2,0)$ gave 0.5. Verify each step from $\beta_{t+1}=0.5\beta_t+0.5y_t$. Both orders have a batch squared-loss optimum of 1. A single match cannot establish equivalent update rules.

### 9.3 Preserve state in high-dimensional sparse classification

The [`SGDClassifier` interface](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.SGDClassifier.html) requires the complete target class set on the first `partial_fit` call. Each call makes one pass over the supplied records. The caller controls additional passes and stopping. With a dynamic learning rate, `fit` resets the cumulative sample counter and `partial_fit` continues it. Repeated calls to `fit` with `warm_start=True` and successive `partial_fit` calls can follow different paths. See [scikit-learn 1.7 on SGD](https://scikit-learn.org/1.7/modules/sgd.html).

Frequent and rare terms can receive vastly different numbers of updates. Accumulating squared gradients per coordinate allows step sizes to reflect past update magnitudes. See [Duchi, Hazan and Singer (2011)](https://www.jmlr.org/papers/v12/duchi11a.html). For large-scale online logistic regression with $L_1$ regularization, consider the proximal form of Follow the Regularized Leader (FTRL-Proximal). A common formulation uses nonnegative $\lambda_1,\lambda_2$ and a positive base step parameter $\alpha$. Store a corrected gradient accumulator $z_j$ and a squared-gradient accumulator $n_j$ for each coordinate. With smoothing parameter $b_0>0$, the current coefficient is

$$
\beta_j=-\frac{\mathcal S(z_j,\lambda_1)}
{(b_0+\sqrt{n_j})/\alpha+\lambda_2}.
$$

Read the coefficients used by the current request, compute the prediction and obtain the loss gradient $g_j$. Update using the old coefficient,

$$
s_j=\frac{\sqrt{n_j+g_j^2}-\sqrt{n_j}}{\alpha},\qquad
z_j\leftarrow z_j+g_j-s_j\beta_j,\qquad
n_j\leftarrow n_j+g_j^2 .
$$

Here $\alpha$ controls the step size. Several estimators in §3 use the same symbol for a penalty coefficient. With delayed labels, specify whether to compute the gradient from the logged score or from a score recomputed at update time. Identify which feature versions and parameter states are available. Delayed updates can differ from immediate learning in event order.

**Implementation and migration.** The [scikit-learn 1.7 linear model module](https://scikit-learn.org/1.7/api/sklearn.linear_model.html) does not provide FTRL-Proximal. Elastic net in `SGDClassifier` does not create the coordinate state above. [Vowpal Wabbit 9.6.0](https://vowpalwabbit.org/docs/vowpal_wabbit/python/9.6.0/command_line_args.html) provides `--ftrl`, `--ftrl_alpha` and `--ftrl_beta`. Avoid `--predict_only_model` if training must resume, as it saves only prediction information. Replay the same sequence twice, once continuously and once with a save and restore midway. Feed identical labeled records after restoration and compare updated scores step by step. If the state is accessible, also compare $z_j,n_j$ on the affected coordinates.

**Industry measurements of prediction sparsity and training state.** In Google's ad click prediction study, [McMahan et al. (2013, Algorithm 1, Table 1 and §3.1)](https://research.google/pubs/ad-click-prediction-a-view-from-the-trenches/) tuned online gradient descent with feature-count filtering (OGD-Count) for ranking performance close to FTRL-Proximal. At the reported precision, OGD-Count had a 0.0% relative deterioration in $1-\mathrm{AUC}$ and 216% more nonzero coefficients, about 3.16 times the FTRL-Proximal count. The comparisons with regularized dual averaging (RDA) and forward-backward splitting (FOBOS) used a smaller prototype dataset. A single ranking across those comparisons would be misleading.

The study separately compared per-coordinate and global learning rates. With the base learning rate tuned separately for each, the per-coordinate method reduced $1-\mathrm{AUC}$ by 11.2% relative to the global method. This relative change is specific to the dataset and metric. Ranking gains still require separate probability checks. Even when $\beta_j=0$, the state $z_j,n_j$ can affect future learning. Estimating training memory from nonzero coefficients alone omits that state.

### 9.4 Decide which state can be reused

| Change | Reuse for current predictions | Checks before continuing training or refitting |
|---|---|---|
| Units or centering change with an exact conversion | Compare after converting intercept, slopes, offsets and thresholds together. | Convert penalties and constraints. Check steps, accumulated gradients, averaged parameters and curvature history separately. |
| Columns reorder or vocabulary expands | Apply a known permutation consistently. Zero coefficients on valid new coordinates preserve old scores if existing coordinates and normalization are unchanged. | Check library support for changing dimension and extending old state. Regenerate the representation if bucketing or row normalization changes. |
| Target class order changes | Align all coefficients, score columns and decision rules by label. | Check score sign when swapping binary class identities. For new classes, revisit the output space and training support. |
| Sampling or class weights change | Stored scores still reflect the old fitting rule. | A single intercept adjustment may not recover population probabilities after updates across different sampling schemes. |
| Representations become incompatible or structural constraints change | Check whether the old model remains valid on the new request domain. Prevent mixed use if needed. | Rebuild affected coordinates and state. Revalidate independent performance, feasibility and fallbacks. |

Identical predictions can lead to different next steps. For $x'=10x$ under unpenalized squared loss, if current scores agree, the new slope gradient is ten times the old one. To maintain $\beta'=\beta/10$ after an ordinary gradient update, divide the slope step by 100. The unchanged intercept still needs its old step. A shared learning rate generally cannot satisfy both requirements.

**Compare update procedures.** At each historical cutoff, use the same visible records to compare a frozen old model, incremental updates in actual order and a full refit on the specified window. Measure loss on new data, deterioration in older populations, time until new labels affect predictions, training resources and recovery cost. If incremental learning saves fitting time without making updates available sooner, check label maturity, feature versions and release delays first. [Chapter X §11](../fitting/release.md#11-how-to-determine-the-scope-of-a-change-and-verify-rollback) covers fitting order, version changes and rollback.

## 10. Locate failures before delivery and decide when to stop

### 10.1 Minimum checks for a fit

The table follows the order in which failures can first arise. Apply only relevant checks. Correct an upstream definition error before interpreting downstream discrepancies.

| Check | Evidence for acceptance | First action on failure |
|---|---|---|
| Request and design | Independently reconstruct fields, units, column identities, intercept and offset for a fixed request. | Check vocabulary, class order, sparse storage, cutoff for statistics and baseline version. |
| Estimation objective | Constant fits, uniform weight scaling and unit conversions give the expected results. | Expand the actual loss, denominator, penalty and any repeated weighting. |
| Finite solution and stability | Identify estimable contrasts and rule out unresolved separation or boundary degeneracy. | Address redundant columns, empty groups and unconstrained directions. Reparameterize as needed. |
| Optimization accuracy | Show applicable stationarity, duality gap, feasibility or approximate stopping evidence. | Check numerical scales, iteration limits, solver support and constraint conversions. |
| Scores and conversion | Hand calculations, software returns and outputs after reloading agree within predefined tolerances. | Check offsets, rate-to-total conversion, class columns, cutpoints and probability corrections. |
| Structural requirements | Structural reasoning supports hard constraints across the declared domain. Recomputed dependencies, inverse link and fallback paths pass implementation checks. Finite replay can only reveal counterexamples to a general guarantee. | Save a minimal counterexample. Distinguish a missing fit constraint from a violation introduced during prediction. |
| Predictive quality | Independent evaluation covers the required statistic, important groups, periods and unseen inputs. | Choose the next comparison according to where fit fails. Revisit target or input design as needed. |
| Operation and updates | Peak memory, total fitting time, request latency and time until new labels take effect meet budget. | Measure transformation, solving, model loading, scoring, fallback and updates separately. |

**Fix the role of each dataset first.** Verify fold indices and preprocessing fit records as in §3.5. Estimate the representation, scales and model parameters in each training fold. Use eligible validation data to choose the penalty, stopping point and implementation. If combining data for a final refit, recheck $W$, class support, offset values and the stopping rule. Reserve a final evaluation independent of those choices. For repeated entities or temporal dependence, apply the separation and input cutoff rules needed in deployment.

**Retain a prediction that can be checked by hand.** For each delivery path, keep an input permitted for replay or an equivalent synthetic test vector, and document how to calculate the expected value. Use the actual column identities to compute $o+a+\sum_j x_j\beta_j$ term by term. Apply the inverse link, response conversion, calibration and decision rule in order. For multiclass predictions, retain the label of each column. For ordinal models, keep the recovered cutpoints. If the interface already returns means or probabilities, skip the inverse link.

### 10.2 Choose the most informative next comparison

| Symptom | Hold fixed | Compare first | Interpretation |
|---|---|---|---|
| Coefficients and signs fluctuate. | Representation, loss and target domain | Compare accurate solutions on the same requests, then refit across independent sources. | Stable predictions with unstable coefficients limit individual interpretations. If key contrasts also vary, check identifiability and support. |
| The objective barely decreases and the relevant optimality residual remains large. | Data and original meaning of penalties and constraints | Rescale with equivalent parameter conversions or switch to a compatible solver. | If only a change of algorithm succeeds, locate the numerical bottleneck. If coefficients keep growing, revisit boundaries and separation. |
| Huber scale approaches the lower bound. | Fitted coefficients, offsets, weights and $\epsilon$ | Recompute the exact-zero residual weight fraction and scale derivative (§6.1). | Distinguish a boundary optimum, a flat interval and failed optimality before switching to a fixed threshold. |
| The overall mean is correct but some ranges show persistent underprediction. | Record eligibility, loss and evaluation scale | Add specified basis functions, then compare permitted interactions. | If independent error does not improve, check label availability, extrapolation and missing information. |
| Rankings remain stable but probabilities shift overall. | Requests and class identities | Check actual sampling, class weights and raw scores before testing an intercept correction. | Changes in slopes or subgroup calibration exceed what a single constant shift can correct. |
| Tail errors worsen after a loss change. | Training window, available inputs and final evaluation | Align targets on the original scale and compare the delivered mean, robust location and quantile predictions. | If the new loss estimates a different statistic, correct the objective first. |
| Quality declines after an incremental update. | Available data and comparison time | Compare reinitialization, a full refit and an update retaining prior state. | Separate incompatible state, learning rate decay, influence of old observations and insufficient new information. |

### 10.3 Retain, revise or leave the linear model family

1. **Retain the model.** Evidence supports the required relationship, estimation and optimization checks pass, independent comparisons meet project requirements and additional complexity offers too little gain to change the decision. Record permitted version changes and conditions for reassessment.
2. **Adjust the configuration.** If weak directions, high variability, incomplete convergence or computational bottlenecks dominate, change the corresponding penalty, solver, feature scale or update method first. State which objective or numerical approximation changes each time.
3. **Revise the representation.** If the fitting problem is solved but relationships with raw variables show persistent curvature, thresholds or a few conditional differences, compare predefined basis functions and interactions. Recheck constraints and extrapolation.
4. **Reconsider the model family.** With the required constraints in place, the linear design may need too many columns or observations, or the validation gain may fail to justify operating costs. Compare feasible alternatives with the same information, time budget and evaluation unit.
5. **Stop tuning and revisit earlier decisions.** The observations may fail to identify the target statistic, required fields may be unavailable or the representation may merge states that must remain distinct. Penalties and iteration counts cannot restore missing information.

At delivery, retain a model record that identifies the feature and class mappings, the objective and its denominator, penalties and constraints, solver configuration and termination reason, fitted parameters, required incremental state and check values in original units. Use [Chapter X §11.1](../fitting/release.md#111-start-at-the-first-dependency-that-changes) to decide which state remains reusable and [Chapter XI §9.1](../predictions/replay.md#91-replay-the-same-requests-through-each-stage) to check actual outputs, calibration and action rules. If measured results still differ from expectations, follow [Chapter XII §1.3](../diagnosis/triage.md#13-find-the-first-comparison-by-symptom) to find the earliest stage that explains the discrepancy.
