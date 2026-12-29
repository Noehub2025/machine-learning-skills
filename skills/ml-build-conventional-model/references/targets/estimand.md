# Choose the target and loss

Chapter II · **§1–2** · [§3–4](contributions.md) · [§5](selection.md) · [§6–7](scale.md) · [§8–10](correction.md)

Specify the population, aggregation unit and quantity needed at prediction. Choose the loss whose optimum supplies that quantity. Verify the optimum under the proposed model restrictions.

[1. Specify the quantity to estimate](#1-specify-the-quantity-to-estimate) · [2. Choose a loss for the prediction target](#2-choose-a-loss-for-the-prediction-target)

Given the information available at prediction time, the supervision you can obtain, and the final evaluation rule, **what should the model fit, and how much should each observation contribute to training so that you can recover the required prediction?**

Consider three uses of a duration forecast. Planning total labor hours for a batch of jobs may require the conditional expectation of total duration. Scoring each job by absolute error favors the conditional median. Promising a completion time that covers a specified proportion of jobs requires both a coverage level and a definition of the population to which it applies. The same column of historical durations can support all three decisions, yet each calls for a different training objective.

**First define the required prediction as a quantity in the target population.** Check whether the available labels identify it, whether the chosen loss elicits it, and whether sampling, weighting, transformations, or model restrictions change the answer. Revise the design before fitting if any step discards information needed to recover the target.

> **Terminology.** The *response variable* is the random outcome to predict. The *prediction target* is the statistic or decision to report given the specified information. The *training objective* incorporates the response used for fitting, the loss, each observation's contribution, and any regularization terms. The *evaluation metric* scores the delivered predictions. *Risk* means expected loss in a specified population. Lower loss is better throughout this chapter.

## 1. Specify the quantity to estimate

### 1.1 Fix the prediction time and target population

Start with an actual prediction request. Let $t$ be the time when you submit the prediction, $X$ the information both permitted and available then, and $Y$ the outcome over the agreed window. Let $P$ denote the joint distribution of requests and outcomes you intend to serve in deployment. Write the conditional distribution function as $F_x(y)=P(Y\le y\mid X=x)$. All means, probabilities, and quantiles below refer to the specified $P$ and $X$.

Before constructing training labels, complete the following definitions.

| Element | Specify | Reassess if it changes |
|---|---|---|
| Unit of prediction | One request, the state of an entity at a given time, or an outcome for a set | Does one training record correspond to one decision? |
| Target population | All eligible future requests, requests weighted to give each entity equal influence, a particular region, or a particular period | Do the training data cover that population? Do the aggregation weights match? |
| Conditioning information | Input cutoff, available fields, and existing estimates in the versions available at the time | Which unknown factors must the model average over? |
| Outcome window | Start, lead time, span, time zone, endpoint conventions, and assignment of repeated events | Can the same event count twice? Is observation complete? |
| Required output | Original units, permissible values, point prediction or probability, and feasible decisions | Must you transform the score? Are decisions restricted to discrete values? |
| Supervision | Source of labels, when they become final, and which outcomes may never be visible | Which records qualify for this fit? Can they identify the target? |

**Distinguish when the outcome occurs from when the label becomes available.** Suppose the event window is $[t+d,t+d+h)$, with lead time $d$ and span $h$. If the target is whether at least one event occurs, the first irrevocably confirmed event can establish a positive label early. A negative label usually requires the window to close and reporting to finish. If the target is the total number of events, the first event cannot settle the count. At the same fitting cutoff, the two targets may have different sets of eligible labels. Even if some positives are final, the cohort as a whole may still be unsuitable for ordinary binary classification. Including only the confirmed positives from a recent cohort inflates the event rate. See §5.2.

### 1.2 Decide how to aggregate outcomes before taking a statistic

Let $Y_1,\ldots,Y_h$ denote outcomes over the next $h$ periods. If the target is the conditional mean of their sum $S_h=\sum_{j=1}^{h}Y_j$ and each term is integrable, then

$$
\mathbb E[S_h\mid X]=\sum_{j=1}^{h}\mathbb E[Y_j\mid X].
$$

This identity holds even when periods are dependent. Every forecast in the sum must condition on the same information available at the same prediction time. Adding forecasts updated on successive future days cannot reproduce the total forecast due today.

In general, quantiles of the total do not equal sums of marginal quantiles at the same level. Consider two independent periods, each with probability $0.08$ of an outcome of 1 and otherwise an outcome of 0. The lower 0.9 quantile is 0 in each period, yet the probability of a zero total is only $0.92^2=0.8464$. The lower 0.9 quantile of the total is 1. **Fit directly to totals over complete windows, or sum each simulated forecast path across periods before taking the quantile of the totals.** The paths must preserve dependence across periods. Marginal quantiles alone usually lack the required information about the joint distribution.

Similarly, summing absolute errors within an entity generally differs from taking the absolute error of its total. §4 shows which aggregation rules you can implement with row weights.

### 1.3 Distinguish three levels of optimality

For a loss $\ell$, a feasible output set $\mathcal A$, and fixed $X=x$, first ask which answers minimize average loss. Assuming the relevant expectations exist, define

$$
\mathcal T_\ell(x)=
\operatorname*{arg\,min}_{a\in\mathcal A}
\mathbb E_P[\ell(Y,a)\mid X=x].
$$

This is the set of **conditional optima unrestricted by model form**. If the required quantity lies outside this set, even unlimited eligible data and ample model capacity give no reason to expect direct loss minimization to recover it. If the set contains several answers, the loss alone may leave the choice open.

Next fix a candidate function class $\mathcal F$, a nonnegative penalty coefficient $\lambda$, and a penalty function $\Omega$. The restricted population problem under the target distribution is

$$
f_{\mathcal F,\lambda}\in
\operatorname*{arg\,min}_{f\in\mathcal F}
\left\{\mathbb E_P[\ell(Y,f(X))]+\lambda\Omega(f)\right\}.
$$

Finally, on the selected sample $\mathcal D$, training typically seeks to minimize the empirical objective

$$
\widehat R_{\mathcal D}(f)=\frac{1}{B_{\mathcal D}}\sum_{i\in\mathcal D}w_i\ell(y_i,f(x_i))
+\lambda_{\mathcal D}\Omega(f),\qquad f\in\mathcal F.
$$

Here $w_i\ge0$ is the weight of observation $i$, $B_{\mathcal D}>0$ is the implementation's normalizing denominator, and $\lambda_{\mathcal D}$ is the penalty strength expressed on this scale. The fitted function $\widehat f$ also depends on initialization, stopping rules, and numerical precision. If no finite parameter value attains the minimum, as in some unpenalized logistic regressions on perfectly separable data, check for diverging parameters and inspect the stopping rule.

| Discrepancy | First check | Possible revision |
|---|---|---|
| Even the unrestricted population optimum misses the target. | Derive the quantity the loss estimates from conditional expectations or optimality conditions. | Change the response, loss, unit of contribution, or method of recovering the prediction. |
| The ideal target is correct, but the restricted class cannot satisfy requirements in all regions at once. | Hold the target and data fixed. Compare representations, constraints, or penalty strengths. | Change the function class, features, or regularization. |
| The design is feasible, but fitted predictions are unstable or systematically biased. | Inspect actual inclusion, informative events, weight scales, numerical convergence, and the fitted state used for prediction. | Revise sample construction, optimization, or fitting. Obtain additional supervision if necessary. |

**Locate the source of the mismatch first.** If you need the mean but use absolute loss, extra capacity cannot change the statistic that minimizes population loss. If you already use squared loss but can only predict a constant, reconsider the available information or the function class. Once the design can represent the target, inspect the training sample and the solver. A lower training loss establishes improvement only on the criterion computed during training. When the training criterion changes, compare both candidates on the same required output under the same evaluation rule.

## 2. Choose a loss for the prediction target

### 2.1 Work backward from the conditional optimum

A scoring function is *consistent* for a statistic if that statistic minimizes expected loss under the true distribution. It is *strictly consistent* if the set of minimizers coincides with the specified target set. For reports of probability distributions, the usual term is *proper scoring rule*. We use the convention that lower loss is better. See [Gneiting (2011, Definition 2.1 and §3)](https://doi.org/10.1198/jasa.2011.r10138) and the [open manuscript](https://arxiv.org/abs/0912.0902).

| Required quantity | Per-observation loss to consider first | Key conditions |
|---|---|---|
| Conditional mean | Squared loss $(y-a)^2$ | Assume a finite second moment. Large errors exert considerable influence. |
| Conditional median | Absolute loss $\lvert y-a\rvert$ | Medians may be nonunique. Specify permissible values if the output must be an integer. |
| Conditional $\tau$ quantile | Quantile loss $\rho_\tau(y-a)$ | Require $0<\tau<1$. Estimating a tail quantile depends on independent observations in the relevant region. |
| Binary event probability | Log loss or Brier loss | Define the event, time window, denominator, and sampling mechanism. |
| Probabilities of mutually exclusive and exhaustive classes | Multiclass log loss or multiclass Brier loss | Components must be nonnegative and sum to 1. Keep class identities fixed. |
| Ordinal category or probabilities of exceeding category boundaries | Multiclass log loss or a binary probability loss at each ordered boundary | Order alone says nothing about spacing. Use misclassification costs to select the category to report. See §2.5 and §5.5. |
| Conditional mean of a nonnegative response | Poisson loss $a-y\log a$ for $a>0$ | Zero outcomes are admissible. A zero mean requires special treatment at the boundary (§6). |
| Conditional mean of a strictly positive, right-skewed continuous response | Gamma deviance with a log link | Observations and predicted means must be positive. Compare against squared loss on the original scale (§7.3). |
| Conditional mean of a response with genuine zeros and right-skewed continuous positive values | Tweedie deviance with a log link and variance power strictly between 1 and 2 | Fit the mean including zeros. If you also need the probability of zero, verify the distributional assumptions or compare a two-part model (§7.3). |
| Rate per unit of known exposure | Model the expected count with an exposure offset, or fit the rate with exposure weights | Verify proportionality and exposure availability first. |

These choices assume the corresponding risks exist. §2.2 and §2.3 initially allow any real-valued location prediction. With restricted outputs, squared loss favors the feasible value closest to the mean, with ties possible. For asymmetric loss, compare conditional risks for the feasible actions. Simple rounding can be wrong. If you have a working implementation, first verify whether its loss expects a raw score, a mean, or a probability. For example, applying the logistic function before passing a score to a loss that expects log odds changes the optimization problem.

### 2.2 When to use a mean or a quantile

Let $\mu(x)=\mathbb E[Y\mid X=x]$. With a finite second moment,

$$
\mathbb E[(Y-a)^2\mid X=x]
=\operatorname{Var}(Y\mid X=x)+(\mu(x)-a)^2.
$$

The first term is independent of the reported value, so $a=\mu(x)$ uniquely minimizes squared loss. If the workload depends on a sum across many requests, systematic underestimation of large outcomes accumulates. Switching to absolute loss solely because large outcomes are rare may change the prediction target. First verify that the large values are genuine. Then compare losses or distributional assumptions that target the same mean.

For quantiles, write the residual as $u=y-a$ and define the quantile loss

$$
\rho_\tau(u)=\tau\max(u,0)+(1-\tau)\max(-u,0).
$$

With a finite first absolute moment, the left and right derivatives of expected loss with respect to $a$ are $F_x(a^-)-\tau$ and $F_x(a)-\tau$, respectively, where $F_x(a^-)=P(Y<a\mid X=x)$. Convexity gives the optimality condition

$$
P(Y<a\mid X=x)\le\tau\le P(Y\le a\mid X=x).
$$

At $\tau=0.5$, quantile loss equals half the absolute loss and has the same minimizers. For discrete or rounded responses, check both the proportion strictly below the prediction and the proportion at or below it. If a single value carries considerable probability mass, requiring coverage of exactly $\tau$ can make a correct quantile look biased.

**When the output must be unique, specify a rule for choosing among minimizers.** If two values each occur with probability $0.5$, every point in the closed interval between them minimizes expected absolute loss. You can specify the lower quantile $\inf\{a:F_x(a)\ge\tau\}$ in advance. Check the implementation's interpolation, tie handling, and rounding. If you must deliver the smallest value that achieves the desired coverage, minimizing quantile loss alone need not select the left endpoint. Estimate the conditional distribution and take its generalized inverse, or search the ordered candidates for the first value whose cumulative probability reaches the required level. For nonunique sample quantiles and regression solutions, see [Koenker and Bassett (1978, §3, discussion following Theorem 3.1)](https://doi.org/10.2307/1913643).

Suppose underprediction costs $c_u>0$ per unit and overprediction costs $c_o>0$ per unit, with costs linear in each direction. The loss for one prediction is

$$
c_u(y-a)_+ + c_o(a-y)_+
=(c_u+c_o)\rho_\tau(y-a),\qquad
\tau=\frac{c_u}{c_u+c_o},
$$

where $(v)_+=\max(v,0)$. Higher relative costs of underprediction imply higher quantile levels. For request-specific costs, derive the level from the costs known at prediction time. If costs include fixed startup charges, stepwise penalties, or capacity limits shared across requests, write down the feasible actions and their losses before deciding whether a quantile suffices.

**Reporting multiple quantiles.** For the same request, response, and window, $\tau_1<\tau_2$ implies that $\widehat q_{\tau_1}(x)\le\widehat q_{\tau_2}(x)$ should hold. Separate fits can yield crossing quantiles. For example, the 90th percentile (P90) might fall below the median (P50). Use a joint model that guarantees the order over the required input domain, or monotonically rearrange the predictions within each request. Returning several quantiles in a single call provides no guarantee of ordering. See [Chernozhukov, Fernández-Val, and Galichon (2010, §2.1)](https://arxiv.org/abs/0704.3649) and the [XGBoost 3.0 quantile regression example](https://xgboost.readthedocs.io/en/release_3.0.0/python/examples/quantile_regression.html).

You can verify the effect of rearrangement directly. Suppose the lower level has prediction $a$, the higher level has prediction $b$, and $a>b$. Swapping the predictions reduces their summed quantile loss by

$$
\begin{aligned}
&\rho_{\tau_1}(y-a)+\rho_{\tau_2}(y-b)\\
&\quad-\rho_{\tau_1}(y-b)-\rho_{\tau_2}(y-a)
=(\tau_2-\tau_1)(a-b)>0.
\end{aligned}
$$

This identity follows from $\rho_\tau(u)=\tau u+\max(-u,0)$ and assumes equal weights. It guarantees neither a loss reduction at each level nor the same result for a metric with unequal weights. See §9.2 for checks before delivery.

### 2.3 Does a robust loss preserve the mean?

Consider Huber loss when you want smooth treatment of small errors and bounded gradients for large errors. With threshold $k>0$ and residual $u=y-a$, define

$$
H_k(u)=
\begin{cases}
u^2/2,&\lvert u\rvert\le k,\\
k\lvert u\rvert-k^2/2,&\lvert u\rvert> k.
\end{cases}
$$

An optimal location satisfies

$$
\mathbb E[\max(-k,\min(Y-a,k))\mid X=x]=0.
$$

Squared loss requires the unmodified residual to have conditional mean zero. Huber loss imposes this condition on the clipped residual. If the conditional distribution is symmetric about its mean, the mean solves this equation. With a long tail on only one side, clipping can unbalance the positive and negative contributions. A fixed $k$ generally gives no guarantee of targeting the original mean. [Sun, Zhou, and Fan (2017 preprint, Proposition 1)](https://arxiv.org/abs/1706.06991) analyze the relationship between clipping and bias in a particular linear model for adaptive Huber regression.

When you must report the mean, retain a comparator that targets it directly. Use a mean-consistent score such as squared loss on the original scale for the primary comparison. Inspect cumulative bias by prediction level or by fields available at prediction time. You can select high realized outcomes to study how much the tail contributes to loss. Even an exact conditional mean can substantially underpredict on such a retrospectively selected subset.

If $k$ represents operational tolerance for errors, specify its physical units and rescale it whenever you rescale the response. Otherwise, for a sensitivity check, choose $k$ from the absolute residuals of a reference fit on eligible development data. Compare thresholds that clip only the largest errors with thresholds that clip a larger share. Record the fractions clipped on each side. If cumulative bias grows on the more heavily clipped side, try a larger $k$ and recheck the original-scale score against the direct mean model. Capping the upper tail of the labels themselves changes the squared-loss target to the mean of the capped response. Inverse scaling alone cannot recover the lost contribution.

### 2.4 How to assess a loss for probability estimation

Let $Y\in\{0,1\}$, let the true conditional probability be $p=P(Y=1\mid X=x)$, and let $q$ be the reported probability. The binary Brier and log losses are

$$
\ell_{\mathrm B}(y,q)=(y-q)^2,\qquad
\ell_{\log}(y,q)=-y\log q-(1-y)\log(1-q).
$$

For $0<p,q<1$, the excess conditional risks relative to reporting the truth $p$ are

$$
\begin{aligned}
R_{\mathrm B}(q\mid x)-R_{\mathrm B}(p\mid x)&=(q-p)^2,\\
R_{\log}(q\mid x)-R_{\log}(p\mid x)
&=p\log\frac{p}{q}+(1-p)\log\frac{1-p}{1-q}.
\end{aligned}
$$

The second expression is the Kullback–Leibler divergence between two Bernoulli distributions. Both expressions are nonnegative and vanish only at $q=p$. Interpret boundary values by limits. Assigning zero probability to an event that occurs incurs infinite log loss. Log loss penalizes highly confident mistakes heavily, whereas the single-component Brier loss is bounded. Select the metric according to the errors that matter in use. Compare predicted probabilities with observed frequencies in the range where decisions are made.

For $K$ mutually exclusive and exhaustive classes, multiclass log loss is $-\log q_y$ and one form of multiclass Brier loss is $\sum_{k=1}^{K}(q_k-\mathbf 1\{y=k\})^2$. When $K=2$, this Brier loss equals twice the single-component loss above. Before quoting scores, check whether the implementation also divides by the number of classes. See [Gneiting and Raftery (2007, §3, Examples 1 and 3)](https://doi.org/10.1198/016214506000001437).

Strict propriety is a population result. Restrictions on the function class, penalties, sample selection, and estimation error can all impair calibration. Conversely, always reporting the population event rate can pass an overall frequency check while failing to distinguish individual risks. In practice, compare probability losses, reliability within groups, and discrimination.

### 2.5 Choose an encoding and loss for ordinal categories

Let categories run from $1$ to $K$ in ascending order. Determine whether the required output is one category, a probability for each category, or the probability of exceeding a specified category. Knowing only the order leaves open how much it costs to cross each boundary.

| Approach | Quantity estimated | When to use it |
|---|---|---|
| Assign numerical scores and regress on them | Squared loss targets the conditional mean of the scores and absolute loss targets their median. | Distances between scores have a meaningful interpretation, or the loss explicitly counts categories crossed. Consecutive integers impose equal spacing. |
| Estimate mutually exclusive class probabilities | Multiclass log loss targets the full vector of class probabilities. | Decisions may use different cost matrices. Fitting need not exploit the order directly. The decision rule can account for the cost of crossing categories. |
| Estimate cumulative probabilities at ordered boundaries | Estimate $s_k(x)=P(Y>k\mid X=x)$ for $k=1,\ldots,K-1$. | The decision concerns a particular boundary, or you want to share parameters across boundaries. Common slopes require additional justification. |

Set $s_0=1$ and $s_K=0$. The probabilities must satisfy $1=s_0\ge s_1\ge\cdots\ge s_K=0$. Recover the category probabilities as $P(Y=k\mid X=x)=s_{k-1}(x)-s_k(x)$. Independently fitted binary classifiers can violate this order and produce negative differences. Use a cumulative link model with ordered cutpoints or apply an isotonic correction to the cumulative probabilities. Then reassess probability quality at each boundary. A proportional odds model shares covariate slopes across cutpoints. If effects differ substantially across boundaries, compare a model that relaxes this restriction. See [McCullagh (1980)](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x).

If correct classifications cost nothing and all errors incur the same positive cost, report a category with the largest posterior probability. If each boundary crossed costs the same amount, the absolute category error counts incorrectly classified boundaries, and a conditional median category is optimal. If costs differ by direction or boundary, compare expected action costs as in §5.5. [Pedregosa, Bach, and Gramfort (2017, §3)](https://jmlr.org/papers/v18/15-495.html) discuss how surrogate losses in ordinal regression relate to target errors.
