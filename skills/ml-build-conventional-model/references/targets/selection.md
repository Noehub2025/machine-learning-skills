# Handle selection and delayed labels

Chapter II · [§1–2](estimand.md) · [§3–4](contributions.md) · **§5** · [§6–7](scale.md) · [§8–10](correction.md)

Identify how a response becomes visible. Check whether reweighting or a score correction can recover the requested population. A change of costs alone may require only a new decision rule.

False positives (FP). False negatives (FN).

## 5. Assess how sampling and label availability change the target

### 5.1 Check which outcomes you can observe

Let $S=1$ indicate that a record enters training with its true label. Write $s(x,y)=P(S=1\mid X=x,Y=y)$ and let $w(x,y)$ be the additional nonnegative training weight. At fixed $x$, provided the denominator is positive and finite, conditional risk after sampling and weighting is

$$
R_{S,w}(a\mid x)=
\frac{\mathbb E_P[s(X,Y)w(X,Y)\ell(Y,a)\mid X=x]}
{\mathbb E_P[s(X,Y)w(X,Y)\mid X=x]}.
$$

This follows by taking the conditional expectation of the inclusion indicator. If other variables determine weights, retain those variables or first calculate the conditional expectation of the product of the indicator and the weight given $X,Y$.

If $s(x,y)w(x,y)$ is the same positive constant for every possible outcome at a given $x$, the original conditional distribution survives. If the product still varies with $y$, rederive the target. Even when the conditional distribution survives, the input distribution can change, shifting the best parameters for a restricted model.

| Source of supervision | First step | When this cannot recover the target |
|---|---|---|
| Sampling from complete records by a known rule | Keep the sampling unit, inclusion probabilities, and original population size. Correct according to the sampling design. | Some required region has zero inclusion probability, or you cannot reconstruct the historical rule. |
| Observation depends only on included inputs | Test the conditional relationship where the data provide support, then weight or evaluate against the target input distribution. | Selection also depends on unobserved information related to the outcome, or the conditional relationship has changed. |
| Labels are still pending | Establish a comparator using historical cohorts with complete follow-up and reporting. | Only older cohorts have final labels and the conditional relationship has changed. Address recency as well. |
| Previous actions determine which outcomes are visible | Specify the action under which you want to predict the outcome. Seek comparable observations or additional data. | Some groups never received that action, or decisions relied on unrecorded judgments. |
| Only some outputs have annotations | Record which labels were checked. Distinguish confirmed negatives from unknowns. Use [Chapter IX §§7.1–7.3](../outputs/supervision.md#71-distinguish-unobserved-outcomes-from-confirmed-negatives) to determine which cells enter the loss and how to weight them. | An absent entry alone cannot distinguish a negative from an unchecked label. |

Suppose conditional outcome distributions are stable but input distributions differ. Let $Q$ be the source distribution. Assume the source covers the target inputs and define the density ratio $r(x)=p_X(x)/q_X(x)$. If $P(Y\mid X)=Q(Y\mid X)$, then $R_P(f)=\mathbb E_Q[r(X)\ell(Y,f(X))]$. Importance weighting can thus redirect a restricted model's effort toward particular regions. Large or poorly estimated density ratios can increase variability. [Shimodaira (2000)](https://doi.org/10.1016/S0378-3758(00)00115-4) analyzes the distinction between correct specification and misspecification in parametric predictive density models. Retain an unweighted comparator and evaluate both on a representative target sample.

When historical actions determine label availability, check whether the recorded information adequately explains selection. [Lakkaraju et al. (2017, Figure 1 and Algorithm 1)](https://doi.org/10.1145/3097983.3098066) discuss this problem of selective labels. Let $A$ be the action taken and $Y(a)$ the potential outcome under action $a$. To infer outcomes for the target population under that action from those who received it, one common set of sufficient conditions is that the observed outcome agrees with the potential outcome under the actual action, that $A$ is conditionally independent of $Y(a)$ given $X$, and that $P(A=a\mid X)>0$ throughout the target region. For a weighted estimate, also obtain action records for all eligible individuals and check the action probability model. The visible labels alone cannot establish these conditions. See [Cole and Hernán (2008)](https://doi.org/10.1093/aje/kwn164). If the required outcomes lack observational support, identify a narrower population the evidence covers or specify the additional observations needed.

### 5.2 Distinguish delayed feedback from right censoring when an event has yet to occur

Let $Y=1$ mean the target event occurs within horizon $H$ following a request, with $p(x)=P(Y=1\mid X=x)$. For positive requests, define the event delay $D$ and $G_x(u)=P(D\le u\mid Y=1,X=x)$. Let $U$ be the follow-up time from request to inspection. Assume complete, immediate event recording. Assume also that follow-up is fixed by design or conditionally independent of the outcome and delay given $X$. For $0\le u\le H$,

$$
P(\text{event observed by }u\mid X=x,U=u)=p(x)G_x(u).
$$

Labeling every unobserved event as a negative targets the probability that the event has occurred by $u$. If you pool different follow-up times within this range without conditioning on $U$, the independence condition gives the target $p(x)\mathbb E[G_x(U)\mid X=x]$. By definition $G_x(H)=1$. A decline in recent positive rates may reflect insufficient follow-up. If reporting also takes time, model event occurrence and report arrival separately or wait until reporting finishes.

[Chapelle (Criteo, 2014, §2.1–2.3, Figure 1, and §6, Table 1)](https://doi.org/10.1145/2623330.2623634) used a 30-day attribution window after a click. Among attributed conversions, about half occurred more than 24 hours after the click and 13% more than two weeks afterward. For each of seven test days, the model trained on the preceding three weeks. Treating all examples without a conversion yet as negatives gave an overall mean negative log likelihood of 0.4076, compared with 0.3960 for the delayed feedback model. These results depend on the study's attribution rules and offline sample. Other tasks need their own evidence on waiting periods and gains in deployment.

To decide whether you need a delay model, proceed as follows.

1. **Reconstruct historical snapshots.** For one cohort of requests, record the labels known at different follow-up times and the final labels after the window closes and reporting finishes. Measure the fraction of provisional negatives that become positive.
2. **Establish a comparator with final labels.** Retain whole cohorts with complete labels. Exclude recent cohorts from this comparator even if some positives are already confirmed. Record how much less recent the training data become.
3. **Test the value of using data earlier.** At identical historical fitting cutoffs, compare waiting for complete labels with using partial follow-up information. Score both on the same future requests once their labels are final. Report bias separately if delays vary across periods or groups.

With only a short observation horizon, no mature historical cohorts, and no further assumptions, the product $p(x)G_x(u)$ generally cannot identify both factors separately. State that the evidence is insufficient to identify the eventual event probability.

**For a duration target, an unfinished record supplies a lower bound.** Let $T$ be the actual time to completion and $U$ the potential follow-up time at inspection. With prompt event recording, you observe

$$
\widetilde T=\min(T,U),\qquad \Delta=\mathbf 1\{T\le U\}.
$$

For completed cases, $\Delta=1$ and $T$ is known. For unfinished cases, $\Delta=0$ and you know only that $T>U$. This is *right censoring*. Treating $U$ as the duration understates the true duration for this record. Discarding it can bias recent samples toward short durations.

If you only need to predict completion within $H$, label completed cases according to whether $T\le H$. An unfinished case is a confirmed negative when $U\ge H$ and remains unknown when $U<H$. Thus **a record can determine a window label while leaving the full duration unknown**. You can estimate the probability of completion by $H$ from follow-up data if completion and censoring times are conditionally independent given $X$ and $P(U\ge H\mid X=x)>0$ throughout the target region. If follow-up ends by $H$ and $P(T>H)>0$, the data alone cannot identify the distribution of durations beyond $H$ or the unrestricted mean duration without additional tail assumptions. See [Si and Qiu (2026, §2.1 and §3.1)](https://doi.org/10.1007/s10985-026-09697-y).

### 5.3 Recover population loss from inclusion probabilities

Consider a finite target population of $N$ records. For record $i$, let $\ell_i$ be a fixed predictor's loss, $S_i$ the inclusion indicator, and $s_i>0$ its known inclusion probability. For population mean loss with equal weight per record,

$$
\widehat R_{\rm HT}=\frac{1}{N}\sum_{i:S_i=1}\frac{\ell_i}{s_i},
\qquad
\mathbb E_S[\widehat R_{\rm HT}]
=\frac1N\sum_{i=1}^{N}\ell_i.
$$

This applies the [Horvitz and Thompson (1952)](https://doi.org/10.1080/01621459.1952.10483446) estimator to fixed losses. The expectation is over the sampling design and uses $\mathbb E_S[S_i/s_i]=1$. Records can enter the sample dependently. If you sample queries or entities, account for joint inclusion of records in the same group when estimating variance.

For a nonempty sample, substituting the sum of inverse inclusion probabilities for the population size $N$ yields the self-normalized inverse probability weighted estimator, or Hájek estimator,

$$
\widehat R_{\rm H}=
\frac{\sum_{i:S_i=1}\ell_i/s_i}{\sum_{i:S_i=1}1/s_i}.
$$

Self-normalization can sometimes dampen the effect of fluctuations in total sampling weight. The random denominator generally introduces finite-sample bias, and variance can increase. Consider two records with losses 1 and 0. The first always enters the sample and the second enters with probability $1/2$. Then $\widehat R_{\rm HT}$ is always $1/2$, whereas $\widehat R_{\rm H}$ takes values 1 and $1/3$ with equal probability. Conversely, if all losses equal the same constant, self-normalization recovers that constant exactly. For an asymptotic variance comparison under independent Bernoulli inclusion and overlap, see [Khan and Ugander (2023, Equation 1 and Theorem 1)](https://doi.org/10.1515/jci-2022-0019).

For a fixed realized sample, the data terms differ only by a positive factor. Whether this affects fitting depends on the normalization and penalty conventions in §4.3. An unbiased risk estimate for a fixed predictor does not imply an unbiased training score for a model selected on the same sample. See [Schnabel et al. (2016, §3.3)](https://proceedings.mlr.press/v48/schnabel16.html).

**Check whether a few records dominate the fit.** Report inclusion rates by stratum, quantiles of the weights, and the largest shares of total weight held by an individual record and by a group. If very few observations account for most of the loss, increase sampling rates in those regions, collect additional observations, or test capped weights as a biased but potentially more stable alternative. After capping, check the original metric and affected groups on independent data that preserve the target distribution. Capping forfeits the claim of exact risk recovery.

### 5.4 When can you recover binary probabilities from scores fitted after sampling?

For class $y$ at given $x$, let $s_y(x)$ be the inclusion probability, $w_y(x)$ the training weight, and $a_y(x)=s_y(x)w_y(x)>0$. Suppress $x$ for now. When the target event probability is $p$, the conditional risk under weighted binary log loss is proportional to

$$
-a_1p\log q-a_0(1-p)\log(1-q).
$$

Setting the derivative to zero for an interior solution gives the unrestricted optimum $q^\star$. Rearranging yields

$$
\begin{aligned}
q^\star&=\frac{a_1p}{a_1p+a_0(1-p)},\\
\operatorname{logit}q^\star
&=\operatorname{logit}p+\log\frac{a_1}{a_0},\\
p&=\frac{a_0q^\star}{a_1(1-q^\star)+a_0q^\star}.
\end{aligned}
$$

Here $\operatorname{logit}p=\log[p/(1-p)]$, and the log-odds equation requires $0<p<1$. This derivation identifies the population target of the loss. A restricted model's $\widehat q$ can differ from $q^\star$. Check probability quality after substituting $\widehat q$ into the inverse formula.

The same probability transformation applies to other strictly proper binary losses, including Brier loss. Divide the unnormalized weighted conditional risk by $a_1p+a_0(1-p)$ to obtain the expected loss under a Bernoulli distribution with positive probability $q^\star$. Strict propriety makes $q^\star$ optimal. The shift in log odds is constant only if $a_1/a_0$ is constant across $x$. With another link function, a simple intercept shift generally fails.

| Known training procedure | How to recover the probability |
|---|---|
| Retain all positives and a random fraction $r>0$ of negatives, with no extra class weighting. | Use $p=rq^\star/(1-q^\star+rq^\star)$. |
| Sample by class, then apply exact inverse inclusion probabilities as weights. | With no other class weighting, $a_1=a_0$ and the population target is already restored. Applying the same odds correction again would overcorrect. |
| Combine sampling and class weighting. | Compute the combined $a_1/a_0$. Check for automatic class balancing in the library. |
| Vary negative retention probability by input. | Use the known pointwise ratio. A single constant suffices only when the ratio is constant over $x$. |
| Select cases by unknown difficulty, generate synthetic cases, or exclude a class entirely in some regions. | First check whether the assumed inclusion model holds. If you cannot identify the population distribution, the inverse formula cannot establish recovery. |

When $s_1(x)=1$ and $s_0(x)=r(x)>0$ are known and there is no extra class weighting, you can instead let $f(x)$ represent the target population log odds. Use $f(x)-\log r(x)$ in the sampled likelihood during training and $f(x)$ in deployment. Fitting the sample posterior first and then subtracting the sampling shift from its log odds can give different results in a restricted function class. For nonuniform negative sampling, see [Wang, Zhang, and Wang (2021, §3–4)](https://proceedings.neurips.cc/paper_files/paper/2021/file/a51c896c9cb81ecb5a199d51ac9fc3c5-Paper.pdf). For separate derivations of within-class sampling and class weighting, see [Lin, Dai, and Liu (2026, vol. 20, article 57, p. 9, §4.1.1–4.1.2, Equations 5–7)](https://doi.org/10.1007/s42519-026-00572-5).

With random sampling within each class and a truly linear population log-odds function, a constant shift affects only the intercept. Covariate slopes representing log odds ratios can remain unchanged. Recovering the intercept or absolute risk requires further information. See [Byrne and Dawid (2014, Theorem 1)](https://doi.org/10.1093/biomet/ast050) on identifying odds ratio parameters under case-control sampling.

**Two sampling designs in industry.** [McMahan et al. (Google, 2013, §4.6)](https://research.google/pubs/ad-click-prediction-a-view-from-the-trenches/) retained all queries with at least one ad click and sampled a fraction $r$ of queries with no clicks. Within a query with a click, even an unclicked ad received weight 1. Within a sampled query with no clicks, every impression received weight $1/r$.

[He et al. (Facebook, 2014, §6.2–6.3)](https://doi.org/10.1145/2648584.2648589) discuss retaining positives, sampling negatives, and then correcting predicted probabilities. In that design, $r$ is the negative retention rate. Applying that correction indiscriminately to query sampling would assign inclusion probability $r$ even to unclicked impressions in queries with clicks. Verify from the logs which unit triggered sampling and the probability that each record actually entered training.

### 5.5 Decide whether a change in misclassification costs warrants retraining

Suppose the action cannot affect the true class, each request allows only a positive or negative action, and correct actions cost zero. Let false positives cost $C_{\rm FP}>0$ and false negatives cost $C_{\rm FN}>0$. The conditional costs are $(1-p)C_{\rm FP}$ for a positive decision and $pC_{\rm FN}$ for a negative decision. A positive decision is optimal when

$$
p\ge\frac{C_{\rm FP}}{C_{\rm FP}+C_{\rm FN}}
$$

At equality both actions have the same expected cost. If correct actions also incur costs or yield benefits, compare the full conditional expected costs. If the action changes the outcome, compare each action's potential outcome and cost. Applying the same preintervention risk to both actions ignores their effects. See [Elkan (2001, §1.3)](https://ijcai.org/proceedings/2001/133).

If the original probabilities still apply to the current population and only costs have changed, first adjust the decision rule. If probability quality has changed, inspect event rates, data collection, and sampling. If discrimination is poor, moving the threshold alone cannot recover lost ordering information. Under a capacity constraint, compare expected net benefits relative to inaction within the available capacity.

**Count each cost once.** With no additional sampling, if training uses $w_1=C_{\rm FN}$ and $w_0=C_{\rm FP}$, thresholding the ideal weighted probability $q^\star$ at $0.5$ is equivalent to applying the rule above to $p$. Applying the cost threshold for $p$ directly to $q^\star$ would adjust twice. If several users need probabilities, prefer to preserve target population probabilities and record separate cost rules for each user.

[van den Goorbergh et al. (2022, simulation results, Figures 3–5)](https://doi.org/10.1093/jamia/ocac093) compared random undersampling, oversampling, and synthetic minority oversampling in ordinary and ridge-penalized logistic regression. Uncorrected predictions tended to overestimate minority-class probabilities. The study found no systematic improvement in discrimination, and adjusting the threshold gave similar tradeoffs between sensitivity and specificity. The evidence applies to the models and data conditions studied. For a new task, retain a comparator from the same family with no resampling and only a change to the decision rule. Report probability quality, ranking quality, and final decision cost separately.

**Multiple classes and actions.** Let $C(a,k)$ be the cost of action $a$ when the true class is $k$. Rows index actions and columns index true classes. If you can decide request by request and the action leaves the true class unchanged, choose

$$
a^\star(x)\in\operatorname*{arg\,min}_{a\in\mathcal A}
\sum_{k=1}^{K}C(a,k)P(Y=k\mid X=x).
$$

Choosing the most probable class is optimal under specific cost structures, such as zero cost for all correct classifications and equal costs for all errors. If human review is permissible, include a separate row for it with both review cost and residual risk after review. For acceptance, match the model's class order against the cost matrix column by column, then recompute mean cost from the actual actions. See [Elkan (2001, Equation 1)](https://ijcai.org/proceedings/2001/133).
