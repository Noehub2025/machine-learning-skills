# Define the output event and observed labels

Chapter IX · [§1–2](../ranking/objective.md) · [§3](../ranking/observation.md) · [§4–5](../ranking/fit.md) · **§6–7** · [§8](sharing.md) · [§9–10](dependence.md) · [§11–12](constraints.md)

For blanks or partial labels start at §7.1, then check §7.2 for identifiability and §7.3 for denominators. Use §6 for dependence required by a joint action or aggregate. A shortlist over incompletely labeled items needs the observation rule before the ranking loss.

[6. Which observations does a set of predictions require?](#6-which-observations-does-a-set-of-predictions-require) · [7. Account for missing labels in the loss and solver](#7-account-for-missing-labels-in-the-loss-and-solver)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. LightGBM 4.6.0, CatBoost 1.2.8 and XGBoost 3.4.0 comparisons concern particular source operations.

## 6. Which observations does a set of predictions require?

### 6.1 Define the action before the response matrix

Let $x$ be the inputs available at decision time for a request. Index training records by $i$. Let $Y_{ij}$ be the true outcome for output $j$. Set $M_{ij}=1$ when this outcome is mature, visible, and applicable to the request at the training cutoff. Record reasons for $M_{ij}=0$ separately. The outcome may be pending, unreported, never submitted for review, permanently unobservable, or undefined under these conditions. In the last case, define the target population for that column first.

**Begin by fitting each column on its own eligible records.** Then ask whether the required output depends on how outcomes occur together, whether available data can estimate that relationship, and whether sharing parameters can improve prediction under the same constraints. The answers can differ.

| Required output | Meaning and training unit | Initial candidate | Easily missed condition |
|---|---|---|---|
| One mutually exclusive class | Exactly one state per row, with exhaustive classes | Estimate a normalized class distribution and choose by cost | One annotated positive label does not establish negatives for all others |
| Labels that can coexist | One judgment per applicable row-label combination | Estimate marginal event probabilities separately and combine under the action rule | Given the same information and applicable set, probabilities sum to the conditional expected number of positives, which can exceed 1 |
| Several distinct responses | Units, missingness, and error costs may vary | Regress by column and evaluate in required units | Sharing computation need not share statistical information |
| Multiple statistics of one outcome | One observed response permits evaluation at all quantile levels | Fit separately and check order, adding joint constraints when needed | Copying the same response does not create independent observations |
| Different horizons or intervals | Each forecast origin has target windows and maturity times | Fit each column directly with its own cutoff | Longer-horizon labels may still be immature for the same request |
| Quantile of a total, probability of simultaneous exceedances, or optimal group action | The decision depends on specific joint information | Check for direct records of the required total or event before joint estimation | Identical marginals can imply different optimal actions under different dependence structures |

The shape of an array returned by a service cannot establish the task. For an $n\times d$ prediction matrix, record each column's identity, eligibility, original unit, class order, time window, evaluation denominator, and action when missing. Match by identity after reloading. Sales during week 3, cumulative sales over weeks 1 through 3, and the probability of an event by the end of week 3 require different relationships across columns.

### 6.2 When do marginals suffice for a joint action?

Let $\mathcal A(x)$ be the feasible actions. Suppose $L(a,Y)=\sum_j c_j(a,Y_j)$, where each term can depend on the **entire action** $a$ but only one random outcome. Then

$$
a^*(x)\in\operatorname*{arg\,min}_{a\in\mathcal A(x)}
\sum_j\mathbb E[c_j(a,Y_j)\mid x].
$$

Marginal distributions suffice for this expectation even with capacity constraints across actions. If selecting item $j$ once yields net gain $b_j$ on success and loss $c_j$ on failure, with marginal success probability $p_j$, its expected gain is $b_jp_j-c_j(1-p_j)$. With equal resource use and at most $K$ selections, take up to $K$ largest positive gains. With unequal resource use, solve the constrained allocation problem separately. Rank directly by $p_j$ only when probability and net gain imply the same ordering. Common $b,c$ and $b+c>0$ suffice. If the action changes outcomes, identify the incremental gain over taking no action.

If benefit depends on at least one success, the relevant probability is that of a union. For $p_1=p_2=0.4$, perfectly coincident successes give 0.4 and mutually exclusive successes give 0.8. Two separately calibrated probabilities cannot distinguish these cases. Conversely, if records already indicate at least one success per occasion, estimate that event directly without reconstructing all combinations.

**Per-example $F_1$ provides an intermediate case.** The $F_1$ score is the harmonic mean of precision and recall. Let $Y_j\in\{0,1\}$ and let $S=\sum_jY_j$ count positive labels in the ground truth. For predicted set $A$ of fixed size $k>0$,

$$
\mathbb E[F_1(A,Y)\mid x]
=\sum_{j\in A}\sum_{s=1}^d
\frac{2}{k+s}P(Y_j=1,S=s\mid x).
$$

If any subset of size $k$ is feasible, take the $k$ largest inner sums. Compare across $k$ and against the empty action. With restrictions on combinations, optimize these weights over eligible subsets. Specify the score when both sets are empty. The required joint information about labels and counts may be much smaller than the full $2^d$ combinations. Marginals $P(Y_j=1\mid x)$ alone generally do not suffice. See [Waegeman et al. (2014)](https://www.jmlr.org/papers/v15/waegeman14a.html) for derivations and algorithms. Macro averaging across columns, micro averaging by pooling cells, and averaging across examples define three evaluations. The per-request decision formula cannot serve all three.

**From multilabel probabilities to actions.** For known additive false positive and false negative costs with no cross-label constraint, begin with cost thresholds. With false positive cost $C_{\rm FP}$, false negative cost $C_{\rm FN}$, zero cost for correct decisions, and a positive sum of error costs, the probability threshold for a positive decision is $C_{\rm FP}/(C_{\rm FP}+C_{\rm FN})$. For $F_1$ or slot-based acceptance, choose the rule by evaluation unit.

| Requirement | Initial rule | Selection and acceptance |
|---|---|---|
| Equally important labels, macro average of per-column $F_1$ | One threshold per column | With independent label decisions, maximize each validation score separately. For rare labels, one or two positives may shift the optimum. Compare a common threshold, grouping by frequency, or shrinkage toward a common threshold |
| Micro $F_1$ over all evaluable cells | One threshold across columns | Align probability scales and sample contributions for the same target population. Pool true positives, false positives, and false negatives at each candidate threshold. Class weighting, negative sampling, and incomplete labeling can shift scores and break comparability |
| Exactly $K$ items per request, maximizing hit count | Take the $K$ eligible labels with highest marginal probabilities | Only within-request comparability is needed. For at most $K$, decide whether to select fewer by action value. Add the top item when none exceeds threshold only under an explicit nonempty requirement. Report false positive cost for those requests separately |
| Per-request $F_1$ or exact match | Compare a joint decision allowing the empty set | Fixed $K$ and a global threshold are baselines. For per-request $F_1$, use the joint distribution of each label and the total number of positive labels. For exact match, compare the probabilities of entire label sets as in §9. |

A global threshold has an analytical reference. Define $F_1$ as a ratio of population confusion counts. Let $A$ denote selected population mass, $T$ true positive mass among those selections, and $P>0$ actual positive mass. Then $F_1=2T/(A+P)$. Adding previously unselected mass $b>0$ with mean event rate $p$ gives $2(T+bp)/(A+b+P)$, which increases the score exactly when $p>F_1/2$. With unrestricted selection and accurate probabilities, the optimal boundary is therefore $F_1^*/2$, with a separate tie rule. Applied by column for macro averaging, $F_{1j}^*$ can vary. This result leaves the optimum unknown and differs from the expectation of a random ratio over finitely many requests. See [Lipton, Elkan, and Narayanaswamy (2014)](https://doi.org/10.1007/978-3-662-44851-9_15) and the [authors' manuscript](https://arxiv.org/abs/1402.1892).

**Worked check.** Two columns apply to all requests with constant true probabilities 0.9 and 0.2. Selecting only the first gives micro $F_1=1.8/2.1=0.85714$ and macro $F_1=(1.8/1.9+0)/2=0.47368$. Selecting both lowers micro $F_1$ to $2.2/3.1=0.70968$ yet raises macro $F_1$ to $(1.8/1.9+0.4/1.2)/2=0.64035$. Maximizing a column's $F_1$ can select a rare label on every request when the predictor cannot discriminate. Report predicted counts, precision, and action capacity together.

Thresholds are part of the fitted state. Select them on validation predictions satisfying entity, time, and annotation eligibility and retain independent final evaluation. Handle equal scores as a group. A fold without positives for a column cannot support a reliable recall threshold. Use a predefined fallback and report inadequate support. When only some cells receive judgments, establish which population counts can be estimated under §7. High annotation frequency should not substitute for business importance.

### 6.3 Which orders of dependence can simultaneous observations identify?

Stratify by target population, period, and relevant conditions. Compute for each stratum

$$
n_j=\sum_i M_{ij},\quad n_{jk}=\sum_i M_{ij}M_{ik},\quad
n_J=\sum_i\prod_{j\in J}M_{ij}.
$$

On each corresponding support set, count independent entities, time coverage, positives, negatives, tail observations, and concentration of actual weights. The matrix $M^\top M$ gives only individual and pairwise observation counts. Even $n_{jk}>0$ does not establish coverage of the current $x$ or independence of joint visibility from outcomes.

**Three-column counterexample.** Let three binary labels be uniform over $000,011,101,110$ in one population and over $001,010,100,111$ in another. Every column has probability $1/2$ of being positive. Each of the four states of any pair has probability $1/4$. Even with all pairwise distributions known exactly, the probability of three simultaneous positives could be 0 or $1/4$. Distinguish the populations by obtaining eligible joint observations of all three columns or recording the event of three positives directly. If constraints on pairwise correlations produce a unique estimate, state the additional assumptions responsible.

A related question is **whether partial observations identify a missing cell**. Consider a noiseless nonzero rank-one structure $Y_{ij}=u_iv_j$. Draw a bipartite graph with rows on the left, outputs on the right, and edges for observations. Observing $(1,1),(1,2),(2,1)$ gives $Y_{22}=Y_{21}Y_{12}/Y_{11}$ if the denominator is nonzero and the rank-one assumption holds. Observing only $(1,1),(2,2)$ leaves two components. Scaling each independently by $u\mapsto cu,v\mapsto v/c$ preserves observations yet can change cross-component predictions. Having labels in every column is insufficient.

With noise or higher rank, connectivity is only an initial screen. Suppose output loadings $v_j\in\mathbb R^r$ are known and the observed loadings in one row span $V$. If the desired $v_k$ lies outside $V$, some $h\perp V$ has $h^\top v_k\ne0$. Changing the row factor to $u_i+h$ leaves all observed predictions fixed and changes the target. Regularization selects a completion that still requires validation under an appropriate holdout pattern. A new row with no $Y_{ij}$ requires available covariates, hierarchical information, or a fallback. If a few outputs are observable before delivery, specify which ones. Outcomes from after the request cannot estimate its row factor at prediction time. See [Yu et al. (2014)](https://proceedings.mlr.press/v32/yu14.html) on low-rank estimation with missing labels and [Chapter VIII §3](../specialized/factors.md#3-can-rare-combinations-borrow-information-from-others) on unseen combinations.

### 6.4 Time boundaries and totals across forecast horizons

Let $t$ be the forecast origin, $A(t,h)$ the time label $h$ becomes available for fitting, and $T$ the training cutoff. Check $A(t,h)\le T$ per cell and use the revision then available. With period observations $Y_{t+h}$, reconstructing $S_{t,H}=\sum_{h=1}^H Y_{t+h}$ from components usually requires $\max_h A(t,h)\le T$. If a separately settled total exists, use its own availability time. Windows at adjacent origins can share future observations, so target cell counts overstate the number of independent units in that case.

| Training approach | Information used at prediction | Error checks |
|---|---|---|
| Direct fit per horizon | Origin features and future conditions known at the origin | Longer horizons typically leave fewer eligible training examples, drawn from earlier forecast origins. Compare common origins separately from all eligible origins |
| Recursive use of one single-step model | Later inputs include earlier predictions or simulations | Roll forward continuously from a real origin without supplying then-unknown outcomes at each step |
| Model shared across horizons | Horizon as a feature or multiple outputs with explicit masks | Check short-horizon dominance, joint missingness across horizons, serial dependence, and shared partitions |
| Direct prediction of the window total | Use features available at the forecast origin. Eligible totals provide training labels only. | Check window endpoints, currency, and units. The total alone cannot recover period distributions |

If each period conditions on the same origin information $\mathcal F_t$, then $\mathbb E[S_{t,H}\mid\mathcal F_t]=\sum_h\mathbb E[Y_{t+h}\mid\mathcal F_t]$ without independence. Giving longer-horizon models additional realized intermediate values during training removes that guarantee for a direct sum. In recursive prediction, plugging an earlier mean into a nonlinear function also differs in general from integrating over earlier outcomes.

**Quantiles of a total under three dependence structures with identical marginals.** Each of two periods takes value 1 with probability 0.08 and 0 otherwise. Define the lower quantile $Q_\tau=\inf\{z:F(z)\ge\tau\}$. Both period-level 0.9 quantiles are 0. Let $u=P(Y_1=1,Y_2=1)$. Nonnegative joint probabilities require $0\le u\le0.08$, with

$$
P(S=0)=0.84+u,\quad P(S=1)=0.16-2u,\quad P(S=2)=u.
$$

| Relationship between periods | $u$ | 0.9 quantile of total | 0.95 quantile of total |
|---|---:|---:|---:|
| Never coincide | 0 | 1 | 1 |
| Independent | 0.0064 | 1 | 1 |
| Always coincide | 0.08 | 0 | 2 |

Changing dependence alone can lower the total's quantile at one level and raise it at another. The boundary at level 0.9 is $u=0.06$. Knowing the marginals and establishing $u<0.06$ suffices at that level without estimating the entire joint distribution. In practice, map the permissible dependence range to possible actions first. If only one action remains, keep the marginal model. For different actions with material costs, prioritize window labels, paired samples, or justified dependence restrictions.

**Industry comparison.** [Madeka et al. (2018, §§7, 8.1 and Table 1)](https://assets.amazon.science/fa/d7/d1049a9144219b2686e51394c0f4/sample-path-generation-for-probabilistic-demand-forecasting.pdf) studied sample paths across horizons using weekly demand for about 60,000 products in the US market, with tests covering 2016 demand and horizons up to 52 weeks. Table 1 compares losses on a random sample of 13,000 products. Setting quantile loss from a multi-horizon quantile recurrent neural network (MQRNN) that directly supplied multi-interval quantiles to 100, the relative quantile losses at the 90th percentile were 122.25 for independent paths and 104.09 for constant-correlation shrinkage. At the 50th percentile the corresponding values were 101.25 and 100.04. This comparison concerns particular ways of constructing paths from multi-interval information. A project with only single-period marginals may lack the information used to reconstruct correlations in the report. Check losses for totals separately by interval length and quantile level.

## 7. Account for missing labels in the loss and solver

### 7.1 Distinguish unobserved outcomes from confirmed negatives

For each output, keep applicability, observation indicator, observed value, collection method, availability time, and sampling unit. A sparse table supports treating an absent label as negative only when the protocol guarantees **exhaustive review of that record over the relevant label set**. Complete annotation of one batch says nothing about another. Separate historical records predating a new label in particular.

| Source | Directly usable supervision | Remaining checks |
|---|---|---|
| Exhaustively annotated positive and negative sets | All applicable cells within coverage | Did label definitions remain consistent across versions? |
| Yes or no judgments on sampled cells | Selected cells with completed judgments | Do selection and completion depend on potential outcomes? Are sampling probabilities recorded? |
| Partial list of positives only | Trustworthy positives on the list | How often can positives go unlisted? Are independent checks or class priors available? |
| Outcomes observable only after an action | Records with that action and mature outcomes | Which quantity is needed without the action? Does the target population have observation support? |
| Target window still open | Cells with complete windows and completed reporting | Do early positives and later negatives use the same maturity rule? |

**Masking all blanks cannot resolve positive-only supervision.** Assume no false positive annotations. Let $S=1$ indicate a labeled positive, $p(x)=P(Y=1\mid x)$, and $c(x)=P(S=1\mid Y=1,x)$. Then $P(S=1\mid x)=c(x)p(x)$. An observed 0.12 could be $0.3\times0.4$ or $0.6\times0.2$. Treating all unlabeled entries as negatives makes the labeling probability the population optimum under a strictly proper loss with unrestricted functions. Fitting binary loss only on labeled entries leaves every training response equal to 1.

For a positive constant $c$ within a label, observed labeling probabilities preserve the true order across examples for that label. Different $c_j$ across labels can still reverse their order on one request. True probabilities $(0.6,0.3)$ and labeling rates $(0.2,0.8)$ give observed probabilities $(0.12,0.24)$. Uniformly choosing one of several positives also makes a positive label's inclusion probability depend on the true number of positives. See [Bekker and Davis (2018)](https://proceedings.mlr.press/v94/bekker18a.html) on feature-dependent selection of positives.

If $c(x)$ is known and strictly positive, let $\ell_y=\ell(f(x),y)$ for fixed prediction $f$. The following cell contribution has conditional expectation equal to the true risk at $x$.

$$
\widetilde\ell=\ell_0+\frac{S}{c(x)}(\ell_1-\ell_0).
$$

Substitute $\mathbb E[S\mid x]=c(x)p(x)$ to verify. Individual contributions can be negative. With $S=1,c=1/2$, binary log loss becomes $-2\log f+\log(1-f)$, approaching negative infinity as $f\to1$. Empirical optimization can drive memorized positives to the boundary. Unbiasedness alone cannot settle the objective. See [Schultheis and Babbar (2021)](https://arxiv.org/abs/2109.11282v1) on conditions for risk correction. Establish a credible labeling mechanism. Compare raw, corrected, and constrained estimates on independent, adequately labeled samples and inspect regularization and extreme weights.

[Cole et al. (2021, §6.2, Table 1)](https://openaccess.thecvf.com/content/CVPR2021/papers/Cole_Multi-Label_Learning_From_Single_Positive_Labels_CVPR_2021_paper.pdf) restricted training supervision to one positive label per image on four image datasets. They studied linear classification on fixed representations and end-to-end fine-tuning separately. The relative performance of assuming all unlabeled entries negative, smoothing those labels, and jointly estimating unobserved labels varied by dataset and training procedure. The paper computed average precision per label from test annotations and then mean average precision (mAP) over labels. When production logs contain positives only, evaluation on the same feedback cannot verify true precision or probability calibration.

### 7.2 Which risk can be estimated under general missingness?

For an applicable output, let $M$ indicate an observed yes or no judgment or continuous response and $\pi(x)=P(M=1\mid x)$. If $M$ and $Y$ are conditionally independent given $x$ and $\pi(x)>0$ throughout the target support, the observed sample preserves the conditional distribution. Minimizing loss on visible records alone still reweights the input distribution by $\pi(x)$, potentially changing a restricted, shared, or penalized fit. If removing selection bias requires observed history $z$, require $z$ for every evaluation row and $\pi(x,z)>0$. Condition observation probabilities, conditional loss means, and expectations below on $(x,z)$ in that case. The delivered predictor $f$ still uses only inputs available at prediction time.

For a fixed prediction, set $L=\ell(f(X),Y)$ and $m(x)=\mathbb E[L\mid X=x]$. Under the stated ignorability and positive support conditions, use an evaluation set containing all target inputs to estimate

$$
\widehat R=\frac1n\sum_i
\left[\widehat m(X_i)+
\frac{M_i}{\widehat\pi(X_i)}(L_i-\widehat m(X_i))\right].
$$

For missing outcomes use only the first term. This applies the augmented inverse probability estimator in §3.1 separately to each output. Holding both auxiliary functions fixed, the conditional expectation of the bracketed expression minus $m(x)$ is $(1-\pi/\widehat\pi)(\widehat m-m)$. Either correct auxiliary function eliminates this bias term, though very small observation probabilities still inflate variance. Estimate auxiliary functions independently or by cross-fitting, fitting on other folds for each evaluated record. When comparing predictors, the loss modeled by $\widehat m$ changes with the predictor. See [Bang and Robins (2005)](https://doi.org/10.1111/j.1541-0420.2005.00377.x) and the recommendation application in [Wang et al. (2019)](https://proceedings.mlr.press/v97/wang19n.html).

If measurement still depends on unseen outcomes after conditioning on observed information, substituting marginal observation probabilities cannot guarantee recovery. Start with coarse bounds. With loss known to lie in $[0,B]$, observed fraction $r$, and observed mean loss $L_o$, the population mean lies in $[rL_o,\ rL_o+(1-r)B]$. For two designs, it is often simpler to bound the within-row loss difference. If its bounds straddle the switching threshold, determine which strata would narrow uncertainty most with extra judgments. This finite bound does not apply directly to unbounded log or squared loss.

### 7.3 Write out the row, column, and cell denominators

Let $w_{ij}\ge0$ denote cell weights including any selected sampling correction. Define $W_j=\sum_i M_{ij}w_{ij}$ and $V_i=\sum_j M_{ij}w_{ij}$. Let $\ell_{ij}$ denote loss in original units or on a prespecified scale. Initially consider supported rows and columns only and normalize output importance weights $\lambda_j$ to sum to 1.

| Priority | Data term | Implied tradeoff |
|---|---|---|
| Each observed cell | $\sum_{ij}M_{ij}w_{ij}\ell_{ij}/\sum_j W_j$ | Columns with more effective weight contribute more |
| Each specified output | $\sum_j\lambda_j\sum_iM_{ij}w_{ij}\ell_{ij}/W_j$ | Low-coverage columns retain assigned importance, with individual influence rising as $1/W_j$ |
| Each usable request | $n_+^{-1}\sum_{i:V_i>0}\sum_j M_{ij}w_{ij}\ell_{ij}/V_i$ | $n_+$ counts rows with positive effective weight. Each cell has more influence in sparsely observed rows |

Compute these denominators before fitting. Equal task weights leave within-column selection bias unresolved. When losses have different units, decide whether to convert them to action costs or measure improvement relative to a reference. Dividing responses by $s_j>0$ before computing squared loss multiplies the original-unit loss by $1/s_j^2$. Further inverse-variance weighting can apply the same adjustment twice.

**Minimal check.** Three rows and two columns have losses $(0,9),(0,\text{missing}),(3,\text{missing})$. All observed weights are 1. The cell average is $12/4=3$, the equal-column average $(1+9)/2=5$, and the row average $(4.5+0+3)/3=2.5$. The sole second-column observation has loss coefficients $1/4,1/2,1/6$ respectively. Shared partitions or parameters respond directly to this difference. For fully independent unpenalized columns, multiplying a column loss by a positive constant preserves its optimum. Agreement of results cannot verify the denominator.

**Missing throughout training versus missing in one batch.** When $W_j=0$ in all training data, the column has no direct supervision. Specify an external prior, transfer under a sharing assumption, a fallback, or omission of the output. Identify what these data cannot validate. Absence from one minibatch means only that the step receives no direct data contribution for this column. Replacing a global denominator with a batch denominator changes the effective participation and relative weights of rare columns.

For a uniform minibatch $\mathcal B$ of size $b$ from $n$ rows with global $W_j$ fixed, an unbiased estimator of the data gradient for the column-weighted objective is

$$
\widehat g=\frac nb\sum_{i\in\mathcal B}
\sum_{j:W_j>0}\frac{\lambda_j M_{ij}w_{ij}}{W_j}
\nabla\ell_{ij}
$$

Adjust for actual inclusion probabilities when changing the row sampler. For batches of one row in the preceding example, the second column appears with probability $1/3$. Its gradient coefficient when present should be $3/2$, giving expectation $1/2$. Assigning $1/2$ only when present gives expectation $1/6$. Even with zero direct gradient for a column, momentum, weight decay, or other columns' updates to shared parameters can change its predictions. In distributed averaging, check effective weight per shard. Combine numerators and denominators before performing the division required by the objective.

### 7.4 Check masking and penalties with fitted models

**Reported check of columnwise ridge regression.** Take $x=(0,1,2,3)$, first response $(0,1,2,3)$, and second response $(1,\text{missing},5,\text{missing})$. Mark missing cells with a not-a-number value (NaN). In scikit-learn 1.7.1, both `MultiOutputRegressor(Ridge())` and `KNeighborsRegressor(n_neighbors=2)` raised `ValueError: Input y contains NaN.` on direct fitting. After filling blanks with zeros and supplying a two-dimensional mask of matching shape as `sample_weight` to the first wrapper, the underlying `Ridge` rejected two-dimensional weights. See the [wrapper's per-column dispatch](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/multioutput.py#L216-L291) and [ridge weight checks](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_ridge.py#L930-L965).

Select eligible rows for each column separately. To minimize mean squared error plus $\rho\|\beta_j\|^2$ per column, excluding the intercept from the penalty, pass $\alpha_j=W_j\rho$ because `Ridge` uses a loss sum. This conversion applies to this objective when the implementation leaves weights unnormalized internally. Compare $\rho=1$ with fixed $\alpha=1$.

| Column | Observations | $\alpha$ | Slope | Intercept | Prediction at $x=3$ |
|---|---:|---:|---:|---:|---:|
| 1 | 4 | 1 | $5/6$ | $1/4$ | $11/4$ |
| 1 | 4 | 4 | $5/9$ | $2/3$ | $7/3$ |
| 2 | 2 | 1 | $4/3$ | $5/3$ | $17/3$ |
| 2 | 2 | 2 | 1 | 2 | 5 |

Reconstruct each slope by dividing the centered cross-product sum by the input sum of squares around its mean plus $\alpha$. In production, supply separate applicability and visibility masks. For imputation, standardization, or feature selection, declare which training records estimate the preprocessing first.

As a reverse check, replace one missing second-column cell with a confirmed zero. Update its mask and recalculate $W_2$, centering, and slope. Changing only the numerical placeholder while keeping $M$ and other inputs fixed should leave every column unchanged. Select rows or safely replace placeholders before computing a masked loss. Floating-point `0 * NaN` still gives NaN.

### 7.5 How do interfaces that accept missing responses normalize them?

[CatBoost's multi-output regression documentation](https://catboost.ai/docs/en/concepts/loss-functions-multiregression) distinguishes `MultiRMSE` and `MultiRMSEWithMissingValues`, two forms of multi-output root mean squared error. For the latter, the 1.2.8 [evaluation implementation](https://github.com/catboost/catboost/blob/v1.2.8/catboost/libs/metrics/metric.cpp#L545-L585) skips NaN by column and aggregates squared errors and effective weights to return

$$
\sqrt{\sum_{j:W_j>0}\frac{\sum_i M_{ij}w_i(\widehat y_{ij}-y_{ij})^2}{W_j}}.
$$

This generally differs from both root mean squared error over all observed cells and the arithmetic mean of column root mean squared errors. In the same version, the [multi-target derivative calculation](https://github.com/catboost/catboost/blob/v1.2.8/catboost/private/libs/algo_helpers/error_functions.h#L220-L255) returns zero for missing cells. For observed cells it returns $w_i(y_{ij}-\widehat y_{ij})$ and diagonal second-order term $-w_i$ under the library's negative derivative convention. This function itself does not divide by $W_j$.

**Reported source excerpt check.** Construct the three-row, two-column squared errors of §7.3. Column one has zero targets and predictions $(0,0,-\sqrt3)$. Column two has zero predictions and target 3 on the first $k$ rows, NaN elsewhere. Every row has weight 1. Apple Clang 17.0.0 and C++20 compiled the 1.2.8 `EvalSingleThread`, `GetFinalError`, and `CalcDers` excerpts for single-threaded execution. The harness supplied arrays, auxiliary types, and dispatch. Targets and weights used single precision, predictions and accumulation double precision.

| $k$ | Column 1 squared error and weight sums | Column 2 squared error and weight sums | Metric | Sum of first derivatives for column 2 under the library convention | Sum of diagonal second-order terms for column 2 |
|---:|---|---|---:|---:|---:|
| 0 | $(3,3)$ | $(0,0)$ | 1 | 0 | 0 |
| 1 | $(3,3)$ | $(9,1)$ | 3.162278 | 3 | $-1$ |
| 2 | $(3,3)$ | $(18,2)$ | 3.162278 | 6 | $-2$ |
| 3 | $(3,3)$ | $(27,3)$ | 3.162278 | 9 | $-3$ |

At $k=1$, corresponding to §7.3, the metric gives $\sqrt{1+9}=\sqrt{10}$. Increasing observations from one to three leaves column two's mean error unchanged while tripling both derivative sums. **The evaluation formula cannot establish that tree construction normalizes each column by its sum of observed weights $W_j$ (the observed count here).** Check split scoring and leaf updates if specific column weights are required. One row weight vector may be inadequate for arbitrary cell weights. At $k=0$, the metric falls only because the empty column drops out of the sum. Report the set of covered columns when comparing batches. The check did not call the complete training interface and therefore cannot establish acceptance of an entirely missing target column during training.

### 7.6 Which event does a probability column represent?

A binary output in one training fold may contain only negatives or only positives. Either case can return an $n\times1$ array of ones. Each 1 is the probability of the sole observed class. Read the class list separately for each output and select by event identity before computing cross-column loss, candidate ordering, or threshold decisions.

**Reported check.** In scikit-learn 1.7.1, take inputs `np.arange(6.)[:, None]` and responses $(0,1,0,1,1,1)$, all zeros, and all ones in three columns. Call `predict_proba` at $x=0,1$. Both wrappers use `DecisionTreeClassifier(random_state=0)` as the base classifier.

| Interface | Observed class identifiers and return format | Positive probabilities for outputs two and three |
|---|---|---|
| [`MultiOutputClassifier`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/multioutput.py#L548-L588) | Class lists `[0,1]`, `[0]`, `[1]` by output. Matrix widths 2, 1, 1 | Both final matrices contain ones. Matching classes recovers 0 and 1 |
| `RandomForestClassifier(n_estimators=1, bootstrap=False, random_state=0, n_jobs=1)` | Same class lists and return shapes as above | 0 and 1 respectively |
| [`OneVsRestClassifier` multilabel indicator path](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/multiclass.py#L521-L559) | Class list gives output identities `[0,1,2]`. Constant columns trigger warnings. Probability rows are $(0,0,1)$ and $(1,0,1)$ | The final two columns give 0 and 1 directly |

Taking the last column of each matrix would predict certainty for an all-negative label. Forcing each probability row in the final example to sum to one would assign 0.5 each to two events that can coexist. Correct event matching recovers model intent, yet a constant training column still offers no evidence for distinguishing the classes. Check fold assignment, reporting, annotation coverage, and actual scarcity before extending the training window, reverting to a prior, or withholding that output. A sample without positives does not establish zero population probability. Once event identities and probability scales are clear, select thresholds or slot counts by the evaluation unit in §6.2.
