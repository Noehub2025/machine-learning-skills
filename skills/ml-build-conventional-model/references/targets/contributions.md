# Set training contributions and assess the surrogate

Chapter II · [§1–2](estimand.md) · **§3–4** · [§5](selection.md) · [§6–7](scale.md) · [§8–10](correction.md)

For a metric that couples requests, check what improvements the training loss rewards. Specify the contribution of each record, group or period before setting weights.

[3. Decide whether to train directly on the evaluation metric](#3-decide-whether-to-train-directly-on-the-evaluation-metric) · [4. Determine how much each record contributes to training](#4-determine-how-much-each-record-contributes-to-training)

## 3. Decide whether to train directly on the evaluation metric

### 3.1 Write the formula for the entire evaluation set

If the final metric decomposes over the specified units, the individual loss is consistent for the target, and the implementation can solve the problem reliably, start by optimizing the corresponding empirical risk directly. You can also use a trainable loss if, on the same data, the metric differs from it only by a fixed positive factor or a strictly increasing transformation. This equivalence concerns only the data terms being compared. Recheck it when you add regularization, average scores computed separately over several windows, or use different denominators for different candidates.

| Evaluation rule | Feasible starting point | What could change the conclusion? |
|---|---|---|
| Root mean squared error (RMSE) on the same requests with identical weights | Minimize mean squared error. | Averaging group-specific square roots can rank candidates differently from taking a single square root after pooling. |
| Mean absolute error (MAE) in original units | Fit the conditional median on the original scale. | Exponentiating a fitted mean on the log scale generally targets a different quantity. |
| Weighted absolute percentage error (WAPE) | Compare sums of absolute errors for a fixed evaluation set with a nonzero denominator. | Dividing by each group's total before averaging changes the relative weights of groups. |
| Mean absolute percentage error (MAPE) | For strictly positive outcomes, weight absolute errors by the reciprocal of each observed outcome. | How you handle zeros, the frequency of near-zero values, and clipping rules can substantially change the target. |
| High quantile of absolute error | Compare candidates designed to reduce tail errors by computing the error quantile directly on independent data. | Fitting a high quantile of the response and minimizing a high quantile of absolute error address different questions. |
| Binary $F_1$, a lower bound on recall, or precision at fixed capacity | Fit a useful score, then choose a decision threshold or selected set under the actual constraints. | The optimal rule depends on the population, score distribution, capacity, and aggregation rule. |
| Area under the receiver operating characteristic curve (AUC) for binary classification | Use log loss to learn a ranking score, or compare a loss that targets pairwise ordering directly. | Log loss and AUC can rank models differently in finite samples. AUC cannot validate the numerical probabilities. |

Consider two percentage metrics that are easy to confuse. Let $\mathcal E$ be a fixed evaluation set of $n$ records, with predictions $a_i$. For $y_i>0$, omitting the common conversion to percentages,

$$
\mathrm{WAPE}=\frac{\sum_{i\in\mathcal E}\lvert y_i-a_i\rvert}
{\sum_{i\in\mathcal E}y_i},
\qquad
\mathrm{MAPE}=\frac{1}{n}\sum_{i\in\mathcal E}
\frac{\lvert y_i-a_i\rvert}{y_i}.
$$

For the same evaluation set, the denominator on the left is independent of the predictions. The metric on the right charges a higher cost for a given absolute error when the response is small. If $Y>0$ and $\mathbb E[1/Y\mid X=x]$ is finite, the conditional target for MAPE is a median of the distribution reweighted by $1/Y$. This follows from the weighted scoring result in [Gneiting (2011, Theorem 2.7)](https://arxiv.org/abs/0912.0902).

If $Y$ can be zero, replacing the denominator with $\max(Y,c)$ introduces a new weighting function. Specify the units of $c>0$. Dropping zeros changes the evaluation population. For nonnegative counts, decide in advance how to handle a zero WAPE denominator. You might report unscaled absolute error separately or adopt another rule. Avoid pooling scores with different units. For future random batches, distinguish the expectation of a ratio from the ratio of expectations.

### 3.2 Specify what the surrogate should accomplish when predictions interact

**Ranking.** Let $s(X)$ be a score. Draw $X^+$ and $X^-$ independently from the positive and negative class distributions, respectively. The usual binary AUC corresponds to

$$
P\{s(X^+)>s(X^-)\}+\tfrac12P\{s(X^+)=s(X^-)\}.
$$

Any strictly increasing transformation of the score preserves this quantity. The true posterior probability yields an optimal ordering, so pointwise log loss is a reasonable starting point. For certain strongly proper composite losses, [Agarwal (2014, Theorem 13 and Example 2)](https://www.jmlr.org/papers/v15/agarwal14b.html) bounds excess ranking risk in terms of excess surrogate risk. If candidates compete only within queries, define the comparable pairs and weights query by query. A global AUC across queries answers a different question.

**Decisions based on thresholds.** Let $\mathcal R_+$ be the input region classified as positive, and let $\pi>0$ be the prevalence of the positive class. In terms of population confusion rates, the $F_1$ score, the harmonic mean of precision and recall, is

$$
F_1(\mathcal R_+)=\frac{2P(Y=1,X\in \mathcal R_+)}{\pi+P(X\in \mathcal R_+)}.
$$

Suppose you add a region outside $\mathcal R_+$ with probability mass $m>0$ and mean positive-class probability $p_m$. Substitution shows that the current score increases strictly if and only if $p_m>F_1(\mathcal R_+)/2$. Thus, when decisions depend solely on a calibrated binary probability, one optimal threshold is half the optimal score $F_1^\star$. Ties at this threshold admit several treatments. The optimal score is unknown in advance. Halving an existing rule's $F_1$ need not yield an optimal threshold. See [Lipton et al. (2014, Corollary 1)](https://arxiv.org/abs/1402.1892).

Fit the score on training data, select a threshold using the original metric on separate data eligible for decision selection, then evaluate the entire procedure on cases excluded from selection. To compare all distinct threshold rules on a finite selection set, start with no positive predictions and add observations in descending score order, moving tied scores together. Apply the specified rules for empty sets and capacity limits. [Kotłowski and Dembczyński (2017, Table 3 and Theorems 2–3)](https://doi.org/10.1007/s10994-016-5591-7) give theoretical results for related binary metrics, including error terms for the validation sample. If direct optimization of the set-level metric could materially improve decisions, compare an appropriate specialized surrogate, such as the surrogate utility for linear-fractional metrics in [Bao and Sugiyama (2020)](https://proceedings.mlr.press/v108/bao20a.html). Retain the threshold method as a comparator under the same validation budget.

An average of per-entity $F_1$ scores, per-example multilabel $F_1$, and expected $F_1$ over finite batches each require their own analysis.

If the metric determines which candidates compete, or one example has several related outputs, first define the evaluation set, label coverage, and each unit's contribution. For ranking, identify the competing items in [Chapter IX §1.1](../ranking/objective.md#11-establish-which-items-compete). For multiple outputs, check which outcomes the action requires in [Chapter IX §6.1](../outputs/supervision.md#61-define-the-action-before-the-response-matrix). Even if the implementation accepts only rowwise losses, retain the final comparison on the actual sets.

### 3.3 Use industry evidence to specify evaluation rules

[Seeger et al. (2016, §5.2, Figure 3, and Table 2)](https://proceedings.neurips.cc/paper/2016/hash/03255088ed63354a54e0e5ed957e9008-Abstract.html) used forecast paths to estimate quantiles of total demand over a window in the EC-all dataset of 534,884 items. Their P90 risk averaged twice the 0.9 quantile loss across items. With a 21-day lead time and an 84-day span, the P90 risk of LS-feats was 0.86 times that of the reference model NegBin. The ratio measures relative loss. It gives no estimate of coverage. The study excluded out-of-stock days and included only items in stock on at least 80% of the days in the relevant window. Demand unobserved during stockouts remains a separate question.

[Quenneville-Bélair et al. (Amazon, 2023, §§3–4)](https://www.amazon.science/publications/distribution-free-multi-horizon-forecasting-and-vending-system) fixed the lead time, span, and quantile level, then divided the sum of quantile losses by total demand. They aggregated these scores according to downstream use of the different spans and quantile levels. The two studies differ in the constant multiplier on loss, the denominator, and how they weight tasks.

Before adopting a public benchmark, specify **the forecast window, actual denominator, prediction column, treatment of zeros, and aggregation across windows** so others can reproduce the comparison. The [Amazon Forecast evaluation documentation](https://docs.aws.amazon.com/forecast/latest/dg/metrics.html) also records a historical change from the median forecast to the mean forecast for WAPE. Check both the formula and the column the service actually scores.

## 4. Determine how much each record contributes to training

### 4.1 Give equal weight to records, entities, or periods

Suppose there are $G$ nonempty entities. Entity $g$ has $n_g$ records, with $N=\sum_g n_g$ records in total. Write $\ell_{gi}$ for an individual loss and $\bar\ell_g$ for the average loss within entity $g$. Two common objectives are

$$
R_{\rm row}=\frac1N\sum_g\sum_i\ell_{gi}
=\sum_g\frac{n_g}{N}\bar\ell_g,\qquad
R_{\rm entity}=\frac1G\sum_g\bar\ell_g.
$$

The first corresponds to drawing one record uniformly from all records. The second corresponds to drawing an entity uniformly and then drawing one of its records uniformly. If the service handles a randomly arriving request, the greater share of active entities may reflect actual use. For equal influence per entity, give each record coefficient $1/(G n_g)$. For equal influence per day, replace entities with dates and specify how to handle days with no requests.

[McMahan et al. (2017, p. 3, Equation 1 and the decomposition that follows)](https://proceedings.mlr.press/v54/mcmahan17a.html) express a per-example average as a weighted sum of local objectives, with weights proportional to each client's sample size. [Kahan et al. (2023, Table 2)](https://doi.org/10.1093/ije/dyac131) distinguish participant-average and cluster-average estimands in cluster-randomized trials. These results illustrate how weights correspond to statistical units. They do not establish which weighting will improve a particular prediction task.

More generally, let the prespecified group weights be $\pi_g\ge0$ with $\sum_g\pi_g=1$, and let $v_{gi}\ge0$ denote relative weights within each group. One choice is

$$
w_{gi}=\pi_g\frac{v_{gi}}{\sum_jv_{gj}}.
$$

Every group with positive weight must have a positive within-group denominator. Assign zero weight directly to groups with $\pi_g=0$. Global normalization of $v_{gi}$ makes each group's contribution proportional to its sum of within-group weights. If the $v_{gi}$ already correct the sampling design to represent the population, normalizing within each group can undermine that design. Specify which population the sample should represent before choosing an estimator.

**Weights can only change the relative influence of existing loss terms.** Suppose you want to minimize squared error in each entity's total and write $e_{gi}$ for an individual error. Then

$$
\left(\sum_i e_{gi}\right)^2
=\sum_i e_{gi}^2+2\sum_{i<j}e_{gi}e_{gj}.
$$

Fixed row weights generally cannot reproduce the cross terms. Use the entity total as the response, or preserve the groups when computing loss. If you estimate individual means and sum them, evaluate the restricted model's errors on the totals. Reweighting also leaves within-group dependence in place. Preserve that dependence in evaluation.

### 4.2 Distinguish the purposes of a weight parameter

| Source of weight | Intended effect | Check before use |
|---|---|---|
| Frequency | Let one compressed record represent several identical observations. | Are both inputs and responses identical? Equal summed losses need not imply equivalent sampling, leaf counts, or stopping behavior. |
| Target share of an entity or period | Match the deployment population when aggregating. | Does normalization within groups preserve their intended relative contributions? |
| Inclusion probability | Compensate for records observed or retained less often. | What unit enters the sample? Are its inclusion probabilities known? Can any target region have zero probability? |
| Precision | Under a variance model, reduce the influence of noisier observations on parameter estimation. | Are the variance and conditional mean models plausible? Do the weights depend on the outcome itself? |
| Class | Change how much errors in each class contribute to training. | Do you still need probabilities for the original population? Will deployment adjust for the same cost again? |
| Exposure | Relate losses for counts and rates under proportionality. | Verify the response units, link function, and denominator used to convert counts to rates together (§6). |

For a positive weight $w(x)$ depending only on $X$, multiplying the entire conditional risk at fixed $x$ by that constant leaves the unrestricted conditional optimum unchanged. If the same parameters serve several regions, weighting changes the tradeoff among them. Even for a mean target, if the candidate class consists only of constant functions, the optimal constant under weighted squared loss is $\mathbb E[w(X)Y]/\mathbb E[w(X)]$. This equals the original population mean only under additional conditions.

### 4.3 Check how normalization interacts with regularization

Express the library's actual optimization problem in the form used in §1.3. Let $W=\sum_i w_i>0$. Multiply all weights by a common factor $c>0$ and distinguish three cases.

| Objective | Effect of rescaling all weights while holding other parameters fixed |
|---|---|
| $\sum_i w_i\ell_i/W+\lambda\Omega$ | The relative strengths of the data and penalty terms stay constant. |
| $\sum_i w_i\ell_i+\lambda\Omega$ | Equivalent to dividing $\lambda$ by $c$ under the original weights. |
| $\sum_i w_i\ell_i/W+\Omega/(WC)$ | Equivalent to multiplying the inverse regularization strength $C$ by $c$ under the original weights. |

The third row follows the [scikit-learn 1.7 logistic regression documentation, Equation 1](https://scikit-learn.org/1.7/modules/linear_model.html#logistic-regression). Class weights and sample weights multiply observation by observation. Under this convention, if you scale all weights by $c$ for numerical convenience and want to preserve the original penalty strength, divide $C$ by $c$. Other estimators may follow different conventions.

To verify the implementation, hold the data and random state fixed. Check the combined weights for a few records, the group weight totals, and the loss denominator. Then rescale all weights and compensate according to the formula. If results still differ materially, inspect minimum node weights, regularization, stopping tolerances, and random sampling. Even an identical objective need not produce identical parameter trajectories in an iterative solver. For the corresponding linear-model parameters see [Chapter IV §3.2](../linear/penalty.md#32-compare-implementations-on-a-common-loss-scale). For tree updates and split thresholds see [Chapter V §2.4](../boosting/updates.md#24-rescale-penalties-and-thresholds-when-weights-change). When the final fit adds observations, use [Chapter X §4.3](../fitting/penalties.md#43-distinguish-algebraic-equivalence-from-a-statistically-appropriate-refit-rule) to decide whether the same relative penalty is still appropriate.

**Recheck the support required in each node when switching boosted trees to absolute or quantile loss.** Both losses are nondifferentiable at zero residual and have zero second derivative elsewhere. Substituting this derivative directly into a curvature-based split gain formula provides no curvature information to distinguish how much data support the nodes. Implementations can separate split search from leaf estimation or use smooth approximations.

| Built-in single-output regression implementation | Behavior to verify when changing the loss |
|---|---|
| [XGBoost 3.4.0 release notes](https://xgboost.readthedocs.io/en/stable/changes/v3.4.0.html#quantile-regression-and-absolute-error) | This version switched to smooth approximations for estimating leaf values in absolute-error and quantile regression. With smoothing, `min_child_weight` constrains the [sum of second-order statistics in a child node](https://github.com/dmlc/xgboost/blob/v3.4.0/src/tree/param.h#L219-L224). A minimum row count is generally a different constraint. |
| [LightGBM 4.6.0 regression objectives](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/regression_objective.hpp#L217-L568) | During tree construction, the standard central processing unit (CPU) implementation substitutes observation weights for second derivatives, using 1 for unweighted observations. It then reestimates each leaf value from the median or specified quantile of the residuals in the leaf. Here [`min_sum_hessian_in_leaf`](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#min_sum_hessian_in_leaf) constrains the sum of those substitute statistics. |
| [CatBoost 1.2.8 default leaf estimation](https://github.com/catboost/catboost/blob/v1.2.8/catboost/private/libs/options/catboost_options.cpp#L288-L299) | Under standard single-machine CPU settings, `MAE` and `Quantile` default to one `Exact` leaf estimation step for an established partition. This gives no guarantee of a globally optimal split search. The learning rate still scales the update. |

After changing the training objective, inspect the number of observations and total weight in each leaf, and count the observations supporting the target tail. Then assess the learning rate, round limit, and stopping point jointly using validation loss on the original scale. If you change only the evaluation metric, the original objective still determines training gradients. For tree support, see [Chapter V §3.3](../boosting/updates.md#33-measure-support-in-units-relevant-to-the-objective). For the learning rate and stopping rule, see [Chapter V §9.1](../boosting/delivery.md#91-choose-the-learning-rate-round-limit-and-stopping-criterion-together).
