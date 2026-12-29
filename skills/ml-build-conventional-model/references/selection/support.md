# Check information and independent support

Chapter I · [§1](feasibility.md) · **§2–3** · [§4–5](families.md) · [§6–8](comparison.md)

Use §2 to distinguish lost inputs from a missing model interaction. Use §3 for repeated entities, rare events, sparse neighborhoods and extrapolation.

[2. Determine what the features already represent](#2-determine-what-the-features-already-represent) · [3. Determine which relationships the observations can support](#3-determine-which-relationships-the-observations-can-support)

## 2. Determine what the features already represent

### 2.1 Separate information loss from insufficient model capacity

Let $X$ contain the information permitted at prediction time and $Z=\phi(X)$ denote the features. Fix the fitted preprocessing parameters and assume a deterministic measurable map $\phi$, so $\sigma(Z)\subseteq\sigma(X)$. If encoding samples randomly or adds noise, include the random inputs in the conditioning information and recheck these assumptions. At fixed model state, if $\phi(x_1)=\phi(x_2)$, every deterministic predictor using only $Z$ returns the same result for both inputs. Changing that predictor cannot recover the lost distinction.

For squared error, assume $\mathbb E[Y^2]<\infty$ and define

$$
m_X(X)=\mathbb E[Y\mid X],\qquad m_Z(Z)=\mathbb E[Y\mid Z].
$$

For any fixed predictor with $\mathbb E[f(Z)^2]<\infty$, under the same target distribution,

$$
\begin{aligned}
\mathbb E[(Y-f(Z))^2]
={}&\mathbb E[(Y-m_X(X))^2]\\
&+\mathbb E[(m_X(X)-m_Z(Z))^2]\\
&+\mathbb E[(m_Z(Z)-f(Z))^2].
\end{aligned}
$$

Write the error as the sum of these three differences. Conditioning on $X$ and $Z$ in turn eliminates the cross terms. Each component suggests a different intervention.

| Term | Interpretation | Decision that can affect it |
|---|---|---|
| First | Error remaining even with the conditional mean given all permitted information $X$ | Revisit the sources, observation time or task definition if higher accuracy is essential. |
| Second | Conditional mean information lost by substituting $Z$ for $X$ | Revise aggregation, encoding or truncation, or retain useful original distinctions. |
| Third | Excess squared risk relative to $m_Z$ from limitations in representation by the predictor, estimation or optimization | Reconsider family, constraints, fitting method or sample size. |

**Merging distinct inputs incurs a prediction loss only if the distinction matters to the required quantity.** Different labels for the same feature vector can reflect genuine conditional variation.

A single holdout error rarely identifies the three components separately. To investigate suspected information loss, restore one eligible distinction and include a predictor capable of using it. Compare on the same evaluation cases. For quantiles, ranking or classification recall, evaluate the actual objective directly. The squared error decomposition does not carry over.

### 2.2 Assess linearity, curvature and interactions in the actual feature coordinates

Let $\mu(x)$ denote the modeled response mean given $x$ and let $p$ count the features. A generalized linear model with link $g$ has the form

$$
g\!\left(\mu(x)\right)=\eta(x)=\beta_0+\sum_{j=1}^{p}\beta_j\phi_j(x).
$$

Linearity applies to $\eta$ in the supplied coordinates. Spline bases, interval indicators, phrases or cross-products allow a linear predictor to express nonlinear relations and interactions in the original variables. Standardization alone rarely introduces these relationships.

Vary two fields $u,v$ with the rest fixed. An additive predictor $a(u)+b(v)+c$ satisfies the following equality for any four comparable combinations.

$$
D=\{\eta(u_1,v_1)-\eta(u_0,v_1)\}
 -\{\eta(u_1,v_0)-\eta(u_0,v_0)\}=0.
$$

Adding $\gamma uv$ changes the contrast to $\gamma(u_1-u_0)(v_1-v_0)$. This distinction guides model choice.

- If the response to $u$ is nonlinear with a similar shape across $v$, first compare piecewise bases or an additive model.
- If a few known combinations change the direction or strength of an effect and observations support them, add the permitted interactions to the current model as explicit terms.
- If many fields are involved and both thresholds and interacting fields are unknown, give priority to a tree model that permits successive splits.

Name the scale. Even when logistic regression has $D=0$ on the log-odds scale, the inverse link can produce different probability changes at different baseline probabilities. Check comparable support for all four combinations. A contrast at nearly unobserved combinations describes the fitted model there. It cannot establish that the data support the interaction.

[He et al. (2014, Table 1)](https://ai.meta.com/research/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/) compared three designs on the same ad click logs. Normalized cross-entropy relative to boosted trees alone was 100% for those trees, 99.43% for logistic regression on the original features and 96.58% for logistic regression with indicators derived from leaf identities. Lower values were better. Logistic regression on the original features narrowly outperformed the trees, and the learned partitions improved the logistic model further. Include the costs of fitting those trees, producing features and updating the mapping.

### 2.3 Translate feature properties into comparisons

| Input to the predictor | Available distinctions | Open question | Informative comparison |
|---|---|---|---|
| High-dimensional sparse terms, character fragments or one-hot codes | A coordinate per item | Does evidence add across items or depend on context? | Regularized linear predictor with and without selected interactions, or a neighbor model where local support is adequate |
| Raw continuous, categorical and indicator fields | Values, natural thresholds and category identity | Do thresholds, saturation and conditional interactions matter? | Gradient boosting versus a linear or additive model with suitable transformations |
| Domain formulas, ratios or upstream estimates | Known scales, main trends or baselines | Is there repeatable structure in the remaining error? | Unchanged estimate, fitted correction and direct prediction |
| Fixed dense representations | Directions, similarities and scales set upstream | Is a global boundary sufficient? Do nearby examples have similar outcomes? | Linear and neighbor predictors on the same representation |
| Repeated entities or sparse categorical fields | Entities and levels identifiable across records | Should information transfer across groups or to unseen combinations? | Shared model versus explicit group effects or a few interactions. See [Chapter VIII §4](../specialized/groups.md#4-which-differences-to-retain-when-group-sizes-vary-widely) for group effects or [Chapter VIII §3](../specialized/factors.md#3-can-rare-combinations-borrow-information-from-others) for rare combinations. |
| Often missing fields with a changing collection process | Observed values and individual or joint missingness | Are missingness patterns stable? Do effects of other fields change with them? | Imputation, imputation with indicators and trees with missing branches, assessed by period |
| Dense dimension far exceeds independent sample size | Many correlated directions may carry weak signals jointly. | Is a discriminating direction stable? Are a few coordinate thresholds more useful? | Strongly regularized linear model versus constrained trees, checking stability across independent sources |

Treat each row as a hypothesis. Include any feasible current model and reuse existing comparable results first.

### 2.4 Decide whether missingness affects model choice

Measure missingness by field, the share of requests missing any required field and the frequent joint patterns. Even at fixed marginal rates, concentration on a few requests or dispersion across many changes the number affected. Check that the missing status is visible at prediction time and informative beyond observed fields.

Let $M_j=1$ indicate that field $j$ is missing. Impute a training-derived constant $c_j$ to obtain $\tilde x_j$. The term $\beta_j\tilde x_j+\gamma_j M_j$ distinguishes a genuine $c_j$ from an imputed one. The indicator alone changes only the intercept. If missingness modifies other effects, add a few justified interactions or compare trees that can split further conditional on missingness.

**A predictive missingness indicator does not establish that data are missing not at random (MNAR).** For a given pattern, MNAR involves dependence of its probability on unobserved values after fixing the observed data for that pattern. Even under missing at random (MAR), different observable subsets can have different [optimal predictors](https://proceedings.neurips.cc/paper_files/paper/2020/file/42ae1544956fbe6e09242e6cd752444c-Paper.pdf). See [Seaman et al. (2013, Definitions 1 and 2)](https://arxiv.org/abs/1306.2812) and [Molenberghs et al. (2008)](https://doi.org/10.1111/j.1467-9868.2007.00640.x).

Use the following checks to guide the choice.

1. **Check timing.** Distinguish uncollected, pending and inapplicable fields from genuine zeros. Use only the status known at request time. Retrospective backfills can leak future information into the indicator.
2. **Estimate incremental value.** Hold the model and splits fixed. Compare [imputation with and without missingness indicators](https://scikit-learn.org/stable/modules/impute.html), fitting imputation on the corresponding training partition only. Compare a tree with native missing handling separately as a complete design. Changing the model family can also affect the result.
3. **Check collection changes.** Report coverage and errors by source, period and common pattern. Recheck gains tied to the previous collection rules under the new process. For patterns absent in training, test routing and fallback behavior separately.

## 3. Determine which relationships the observations can support

### 3.1 Count records, independent sources and informative events separately

Ask which observations contribute independent information about **the relationship the candidate must estimate**. A row count answers only part of this question.

| Data structure | Additional counts | Implication |
|---|---|---|
| Repeated entities | Entities, distribution of records per entity and history available at prediction time | Within-entity history can help with known entities. Generalizing to new ones requires variation across independent entities. |
| Multiple windows or measurements per event | Independent events, overlap and sources of repetition | Windows can describe an event more fully. Count independent events separately. |
| Rare levels or minority classes | Events per class, independent entities and periods represented, actual evaluation denominators | A few sources may determine complex class-specific parameters, leaf estimates or local frequencies. |
| Conditional interactions | Independent sources per combination, local outcome variation and weight concentration | Even a large sample can leave specific branches unsupported. |
| Changing target | Cycles covered, historical prediction times that can be evaluated and labels available at each time | Determines whether a stable trend can be distinguished from fluctuations and update delays. |

Suppose $G$ independent groups each contain $m$ observations with common marginal variance $\sigma^2$ and pairwise within-group correlation $\rho$. Accounting for within-group covariance in the equally weighted mean yields

$$
\operatorname{Var}(\bar Y)
=\frac{\sigma^2}{Gm}\{1+(m-1)\rho\},
\qquad
n_{\mathrm{eff},\bar Y}=\frac{Gm}{1+(m-1)\rho}.
$$

With positive correlation, further observations from a group contribute progressively less precision. This effective sample size pertains to this mean and correlation structure. A regression coefficient, tree split or classifier has different information requirements. See [Klar and Donner (2001, Equation 1)](https://doi.org/10.1002/sim.1115) for the design effect.

Increase the training sample by independent source and inspect learning curves on a fixed development validation set that reflects intended use. If a complex model gains only as repeated observations accumulate, assess its value for familiar and new sources separately. In temporal tasks, also control the age of the history. Otherwise sample size and time distribution change together.

Decide whether to isolate whole entities based on the frequency of new entities in the target population and access to their history. Respect chronology even for future predictions about familiar entities. A known entity's next result and an unseen entity's result imply different relationships between training and prediction. Correct any mismatch in the evaluation design before comparing models. See [Roberts et al. (2017)](https://doi.org/10.1111/ecog.02881) and [Rabinowicz and Rosset (2022)](https://doi.org/10.1080/01621459.2020.1801451).

**Small samples with dense, high-dimensional features.** Let the actual design matrix have $n$ rows and $p$ columns. Here $n$ counts rows, regardless of the number of independent sources or the effective sample size above. When $n\ll p$, the centered matrix has rank at most $n-1$, so unconstrained least squares cannot uniquely determine all slopes. If many correlated coordinates carry weak signals, ridge shrinkage can stabilize the fit while individual threshold searches may be sensitive to perturbations. Reproducible strong thresholds on a few coordinates can still favor trees. Compare a regularized linear model from §4.1 with trees limited by minimum leaf size and maximum leaf count. Check stability across independent sources. [Dobriban and Wager (2018)](https://arxiv.org/abs/1507.03003) analyze prediction risk under a specific dense random effects model. Their results do not establish general superiority over trees.

### 3.2 Check both proximity and predictive similarity

Neighbor methods rely on two conditions. The eligible reference set must contain sufficiently close observations at prediction time. Proximity under the chosen distance must also imply similar conditional means or class probabilities. Individual outcomes can still be noisy.

Let $r_k(z)$ be the distance from query $z$ to its $k$th eligible neighbor. Suppose the local conditional mean $m$ satisfies

$$
\lvert m(z')-m(z)\rvert\le L\,d(z',z).
$$

For nonnegative, feature-dependent weights that sum to one and assign mass only to these $k$ neighbors,

$$
\left|\sum_i w_i m(z_i)-m(z)\right|
\le \sum_i w_i Ld(z_i,z)\le Lr_k(z).
$$

If the reference data follow the same conditional mean and selection introduces no outcome bias, the left side is the absolute conditional bias of the local average given the features. It excludes label noise. With conditionally independent noise of variance $\sigma^2$, conditional variance is $\sigma^2\sum_i w_i^2$. At fixed distance and reference set, increasing $k$ may reduce variance but cannot decrease $r_k$. Concentrated weights reduce the information contributed by a nominal set of $k$ neighbors. Include covariance for dependent sources. See [Kpotufe (2011, §4.1)](https://proceedings.neurips.cc/paper/2011/file/05f971b5ec196b8c65b75d2ef8267331-Paper.pdf) on neighborhood radius and intrinsic dimension.

Apply three checks.

1. **Reconstruct eligibility.** At each historical prediction time, retain only permitted records whose outcomes had arrived. Exclude the query itself, identify duplicates and apply the task's rule for shared sources. An event can precede the availability of its outcome.
2. **Measure coverage on development data.** At fixed $k$, report how often fewer than $k$ references qualify and the distribution of $r_k$ otherwise. At fixed radius, count empty neighborhoods and distinct sources. Check weight concentration, critical subgroups, new entities and rare combinations. Radii need not be comparable across distances or normalizations.
3. **Test predictive value.** Exclude observations from their own predictions. Compare local and global errors by distance or coverage. In classification, compare agreement with class base rates to control for a dominant class.

If small radii yield no gain over a global model, check the distance, representation and label quality. Large local dispersion may also be intrinsic. If nearby outcomes agree but too many queries lack close matches, compare a fixed radius plus a fallback against a global predictor. Dimension alone cannot disqualify neighbor methods. Distance concentration depends on distributional and dimensional growth assumptions. See [Beyer et al. (1999, Theorem 1)](https://doi.org/10.1007/3-540-49257-7_15).

### 3.3 Distinguish sparse regions, unseen combinations and extrapolation

Extrapolation in the strict sense estimates a conditional function outside the support of the training feature distribution. Exceeding a historical extreme warrants inspection in finite samples. Even a point within every marginal range may fall in an unsupported joint region. See [Pfister and Bühlmann (2026, §1)](https://jmlr.org/papers/volume27/24-0838/24-0838.pdf).

| Observation | Main uncertainty | First action |
|---|---|---|
| Few nearby records from few sources | Variability of local estimates | Compare stronger shrinkage, greater minimum leaf support or a model that shares information across regions. |
| Familiar categories in a new combination | Transfer of main effects or information from other combinations | Start with shared main effects, then assess low-rank interactions. |
| An entirely new category | No direct evidence for its specific effect | Use available attributes, a population prediction or an explicit unknown path. Assess new levels separately. |
| Predictions must keep changing beyond observed support | Basis for the function outside the region | Specify a credible trend, domain equation or boundary behavior and check that direction separately. |

Model families differ at the boundary.

- **Finite ensembles of axis-aligned regression trees with constant leaves.** Hold all other model inputs fixed. Once a continuous coordinate passes the last threshold in a direction, further changes leave every leaf unchanged. For fixed starting scores and combination weights, both forest averages and additive boosted scores stay constant there. A boosted score can still exceed the range of training labels. See [Wang, He and Hahn (2024)](https://doi.org/10.1080/10618600.2023.2240384) and [Chen and Guestrin (2016, Equation 1)](https://doi.org/10.1145/2939672.2939785).
- **Linear and generalized linear models.** The predictor extends according to its basis. Raw linear terms, clipped values and splines behave differently at the boundary. An inverse link can turn linear growth into exponential growth or approach a probability limit. Extending a slope supplies no evidence that it remains valid.
- **Nonnegative normalized neighbor averages.** The result lies within the range of selected responses. A larger radius adds candidates without establishing a trend in an unobserved direction. Local linear fitting requires additional assumptions, directional coverage and stable estimates.

For a credible trend that must continue, compare a regression incorporating that trend against the trend plus a tree correction. Where the correction becomes constant, the second approach preserves the baseline trend. A constant extension may itself be appropriate if the quantity should plateau.

Hold out historical boundary regions in the relevant direction. Examine errors by direction and distance beyond the retained support. Results apply only over the tested range. Without observations or a credible structural assumption for a required region, restrict the prediction domain, obtain observations or revisit the use case.
