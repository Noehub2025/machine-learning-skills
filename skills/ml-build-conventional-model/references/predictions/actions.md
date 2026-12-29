# Check probability quality and decision costs

Chapter XI · [§1–3](recover.md) · [§4](structure.md) · [§5–6](calibration.md) · **§7–8** · [§9–10](replay.md)

Distinguish ranking, calibration and the action rule. Apply the project's evaluation rules before changing a threshold or allocating limited reviews.

[7. Evaluate probability quality and calibration](#7-evaluate-probability-quality-and-calibration) · [8. Translate predictions into decisions](#8-translate-predictions-into-decisions)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0.

## 7. Evaluate probability quality and calibration

**Pair methods on the same eligible requests, outcome definition and weights.** Include fallbacks. Report coverage and failures before metrics that require valid probabilities. For incomplete predictions, distinguish the common subset of valid results from the effect of missing predictions on the whole service. Evaluate probabilities after each operation that may change them.

### 7.1 Answer four questions separately

| Question | Measurement | Decision |
|---|---|---|
| Do scores distinguish events from nonevents? | Use the agreed ranking metric, such as area under the receiver operating characteristic curve, and check discrimination near action thresholds. | A strictly increasing binary mapping preserves pairwise order. If discrimination limits performance, obtain new information or scores. Nondecreasing maps can add ties. |
| How accurate are probabilities? | Report mean log and Brier loss with their conventions. | When losses disagree, inspect influential requests and rare events. |
| Do probabilities agree with frequencies? | Report reliability diagrams, support by range, signed gaps and uncertainty. Include binary calibration intercept and slope. | Identify ranges and groups where recurrent errors are large enough to affect use. |
| What do actions cost? | Fix the policy under §8. Compare expected and realized costs, coverage, review use and displaced actions. | Hold probabilities fixed for policy changes. Verify that observations identify costs of alternative actions. |

For binary $y\in\{0,1\}$ use Brier loss $(p-y)^2$. For exclusive classes use log loss $-\log p_y$ and vector Brier loss $\sum_k(p_k-\mathbf 1\{y=k\})^2$. With two classes the latter doubles the single-component convention. Use natural logarithms and divide weighted totals by the positive sum of eligible weights. Retain positive-weight rows with valid vectors assigning zero probability to the true class. Their log loss is infinite. Report any finite clipping convention separately under §9.

Both losses are strictly proper. The true conditional probabilities uniquely minimize expected loss given available information under the target distribution. Weights that alter relative outcome frequencies for the same inputs change the optimum to the reweighted conditional probabilities. See [Gneiting and Raftery (2007, §3, Examples 1 and 3)](https://doi.org/10.1198/016214506000001437). For binary outcomes let $r(P)=\mathbb E[Y\mid P]$ and $\pi=\mathbb E[Y]$. Conditioning on $P$ gives

$$
\mathbb E[(P-Y)^2]
=\underbrace{\mathbb E[(P-r(P))^2]}_{\text{mean squared calibration error}}
-\underbrace{\operatorname{Var}(r(P))}_{\text{resolution}}
+\underbrace{\pi(1-\pi)}_{\text{outcome uncertainty}}.
$$

For a fixed population, greater variation in conditional event rates raises resolution. This can offset larger calibration errors. A one-to-one transformation of the **same score** preserves information and population resolution. In that special case, a lower population Brier loss implies lower mean squared calibration error. Finite samples still introduce uncertainty. A binned absolute error measures a different quantity.

### 7.2 Expose local errors in reliability checks

Bin binary forecasts using prespecified boundaries. Plot weighted event frequency $\bar y_b$ against weighted mean probability $\bar p_b$ in each bin $b$ with positive weight. Report boundaries, raw counts of requests, events, nonevents and independent sampling units, and total weight $W_b$. Leave unsupported ranges blank. A positive $\bar y_b-\bar p_b$ indicates underprediction. A common binned estimate of expected calibration error (ECE) is

$$
\widehat{\mathrm{ECE}}=\sum_{b:W_b>0}\frac{W_b}{\sum_j W_j}\left|\bar y_b-\bar p_b\right|.
$$

**Arithmetic check.** For equally weighted outcomes $(0,1)$, predictions $(0.5,0.5)$ and $(0.2,0.8)$ have binary Brier losses $0.25$ and $0.04$. With separate bins for distinct scores the mean absolute calibration gaps are $0$ and $0.2$. A single bin gives zero for both, hiding opposite errors at $0.2$ and $0.8$. Two cases support the arithmetic but offer little population evidence.

Use common boundaries, preserve ties and include critical action thresholds as boundaries. For §1's inspection process count cases just below and above failure probabilities $0.20$ and $0.80$ separately, including separate counts exactly at the thresholds. Without capacity limits, review is preferred only strictly between them. Compare bins of approximately equal counts to assess sparse tails. Within-bin cancellation can lower the estimate and sampling noise can raise it. [Roelofs et al. (2022, Figures 1–2)](https://proceedings.mlr.press/v151/roelofs22a.html) demonstrate both effects in simulations using $L_2$ error, which differs from absolute error above. Report changes in bin composition. [He et al. (2014, §2)](https://doi.org/10.1145/2648584.2648589) use the ratio of predicted to observed clicks at Facebook. A ratio of one checks the mean only. With no clicks it is undefined.

**Correct rare-event totals can conceal local underprediction.** Two groups of 100,000 equally weighted requests report probabilities $0.00002$ and $0.00018$, predicting 2 and 18 events against 4 and 16 observed. Overall prevalence is $10^{-4}$. Ten equal-width bins over $[0,1]$ place all cases in the first bin and give $\widehat{\mathrm{ECE}}=0$. Binning by distinct scores gives only $0.00002$, yet predicted-to-observed ratios $P/O$ are $0.5$ and $1.125$. The lower group predicts half the observed count. Four events leave recurrence uncertain.

Use probability quantiles on a reference sample for boundaries, preserve action thresholds, merge duplicate cuts and retain the boundaries across periods. Plot positive quantities on logarithmic axes or show $P_b/O_b$ by bin, with $P_b=W_b\bar p_b$ and $O_b=W_b\bar y_b$. List zeros separately. For $O_b=0$, report the predicted total and an event rate upper limit in place of the undefined ratio. With zero events in $n$ independent equal-probability Bernoulli trials in a fixed bin, solving $(1-u)^n=0.05$ gives the one-sided 95% upper confidence limit $u=1-0.05^{1/n}$. Even 10,000 zeros give about $0.000300$, insufficient to confirm a rate below $10^{-4}$. See [Hanley and Lippman-Hand (1983)](https://doi.org/10.1001/jama.1983.03330370053031). With repeated users or sampling weights, neither the request count nor total weight automatically counts independent trials.

For multiclass confidence compare $C$ with binary correctness. For reliability by predicted class, stratify by that class. For individual probabilities, examine each event separately. For vector reliability, prespecify regions of the **full probability vector** and inspect residuals $\mathbf 1\{Y=k\}-P_k$, particularly near boundaries between actions. For independent, identically distributed observations, [Widmann et al. (2019, §§5–6)](https://proceedings.neurips.cc/paper_files/paper/2019/file/1c336b8080f82bcc2cd2499b4c57261d-Paper.pdf) give kernel tests using the residuals without binning the simplex. Low power can conceal deviations. Report supported regions and uncertainty.

### 7.3 Distinguish incorrect level from incorrect spread

For independent binary evaluation cases with $0<p<1$, let $t=\operatorname{logit}p$. Fit two diagnostic logistic regressions with the agreed weights.

1. Fit $\operatorname{logit}\Pr(Y=1\mid t)=\alpha_c+t$ with **slope fixed at one**. The target intercept is zero. Positive $\alpha_c$ indicates overall underprediction and negative $\alpha_c$ overprediction.
2. Estimate both coefficients in $\operatorname{logit}\Pr(Y=1\mid t)=\alpha+\beta t$. A positive slope below one suggests excessive log-odds spread. A slope above one suggests insufficient spread. This intercept refers to $p=0.5$ and can differ from $\alpha_c$. See the [CalibrationCurves methods guide, §1.3.4](https://cran.r-project.org/web/packages/CalibrationCurves/vignettes/CalibrationCurves.html).

Count exact zero and one predictions and their outcomes separately. An interior-only fit supports conclusions for that subset. Report nonidentifiability or absence of finite estimates due to constant scores, a missing outcome or separation. Check nonlinear deviations even near unit slope. Adopting either diagnostic fit as a future correction constitutes a new choice and requires fresh evaluation.

### 7.4 Decide whether evidence warrants correction

Estimate uncertainty by the agreed sampling unit. With independent entities and repeated requests, resample entire entities, preserve paired predictions and estimate paired differences in mean loss or cost. For shared time shocks, follow the temporal validation design. For shared capacity retain allocation periods and all competitors, replaying the policy inside each sampled period. Resampling fixed predictions omits variability from selection and fitting. Repeat those steps within evaluation if the claim covers that variability. Distinguish variation under perfect calibration from confidence bands for an estimated reliability curve. See [Dimitriadis et al. (§4 and Figure 3)](https://arxiv.org/abs/2008.03033).

If existing probabilities meet requirements and the comparison is inconclusive, retain them. Adopt correction when independent evidence supports the required improvement without exceeding limits on subgroup losses, actions or workload. If both methods lack support near critical boundaries, identify missing event counts, affected groups and the interim action. Ample evidence elsewhere cannot settle a boundary decision.

## 8. Translate predictions into decisions

### 8.1 Calculate risk for each feasible action

Hold probabilities fixed. Let $I$ denote the information used for the decision, $p_j=P(Y=j\mid I)$ for mutually exclusive and exhaustive outcomes and $C_{aj}(I)$ the cost of action $a$ if outcome $j$ occurs. Include action-specific costs of correct decisions, processing and delay. Convert all terms to common units per request. Conditional expectation gives

$$
R(a\mid I)=\sum_j C_{aj}(I)p_j,\qquad
a^*(I)\in\arg\min_{a\in\mathcal A(I)}R(a\mid I).
$$

Here $\mathcal A(I)$ is the feasible set. Exclude prohibited actions, break ties by the agreed action identifier and follow the exception procedure if no action qualifies. If actions change outcomes, identify a common underlying state and define action-specific costs given that state, or estimate outcomes under each action separately. Outcomes predicted under the old policy alone may be insufficient. See [Elkan (2001, §1, Equation 1)](https://ijcai.org/proceedings/2001/0133.pdf).

For a fixed cost matrix and decisions based only on a probability vector, reliability conditional on the vector suffices to calculate risk. If event frequencies at a given vector differ by path and the policy uses the path to determine costs or eligibility, also condition on path.

Two equally sized groups with event rates 0.1 and 0.7 can share a calibrated prediction of 0.4. At unit error cost, a decision using that prediction alone always chooses negative at average cost 0.4. With known group rates and permitted group-specific decisions, the cost falls to $(0.1+0.3)/2=0.2$. Remapping 0.4 cannot recover the distinction. [Perez-Lebel et al. (2025)](https://proceedings.mlr.press/v258/perez-lebel25a.html) decompose excess binary decision risk into miscalibration and grouping cases of different risks.

**Match class identities before multiplication.** Consider inspection with two actions, no review and asymmetric costs. Predictions $(0.30,0.70)$ use `[fail, pass]`, while cost columns use `[pass, fail]`. Release costs $(0,4)$ and rejection costs $(1,0)$. Alignment gives risks 1.20 and 0.70, favoring rejection. Positional multiplication gives 2.80 and 0.30, accidentally favoring the same action. Repeat with $(0.10,0.90)$ in the original prediction order. Release is now correct but positional multiplication still chooses rejection. Verify both risk values and selected actions. Retain the vector for other consumers that need it.

### 8.2 Determine the threshold

For binary outcomes and actions, define incremental false positive cost $d_0=C_{10}-C_{00}$ and false negative cost $d_1=C_{01}-C_{11}$. Then $R(1)-R(0)=d_0(1-p)-d_1p$ with $p=P(Y=1\mid I)$. For positive increments choose 1 above $d_0/(d_0+d_1)$ and resolve equality by the tie rule. If either increment is nonpositive, compare risks directly. One action may dominate. Request-specific costs generally require individual thresholds.

| Source | Procedure | Hold fixed for verification |
|---|---|---|
| Prescribed threshold | Apply the specified event, scale, operator and tie rule. Check rounding before comparison. | Keep the prescribed value and report its consequences even if another performs better. |
| Known costs | Compare action risks including review or fallback. | Fix predictions on matched requests and vary only the supplied costs. Check whether training also used them. |
| Threshold learned from data | On eligible selection cases, order scores and move ties together. Include all-negative and all-positive decisions. Recompute metric, constraints and cost at each attainable split. | Freeze before evaluation. Use the agreed validation plan or `ml-design-validation` to decide on reselection after changes to the predictor, mapping or prevalence. |

A strictly increasing mapping with a correspondingly transformed threshold preserves attainable splits. Keeping the numerical threshold fixed can change actions. Plateaus can remove splits. Evaluate the fixed policy and, where allowed, a rule reselected on separate data. For nonlinear metrics such as $F_1$, the optimum can vary with population and metric. [Yan et al. (2018)](https://proceedings.mlr.press/v80/yan18b.html) give sufficient conditions for an optimal threshold rule. A selected threshold belongs to the fitted state. The data used to select it no longer provide independent evaluation.

### 8.3 Price abstention and allocate scarce review slots

For unit misclassification loss, minimum automatic risk is $1-\max_j p_j$. Perfect review at fixed cost $c$ is preferable when that risk exceeds $c$ and capacity permits. See [Franc and Průša (2019, §2)](https://proceedings.mlr.press/v97/franc19a/franc19a.pdf). At confidence 0.79 and 0.81 with $c=0.20$, review the first and automate the second.

For fallible reviewers, include expected mistakes, delay and follow-up actions. If reviewer absence activates a fallback, include that path. [Mozannar and Sontag (2020, Proposition 2)](https://proceedings.mlr.press/v119/mozannar20b/mozannar20b.pdf) derive a comparison with conditional expert error under zero–one loss.

For a complete batch let $b_i$ be minimum risk without review and $r_i$ the risk with review. Condition both on all information used for allocation. Reliability given an individual score can fail after selection by other scores or queue state.

Assume additive costs, one slot per review and no effect of a review on other requests' risks. Reviewing set $S$ gives expected total cost $\sum_i b_i-\sum_{i\in S}(b_i-r_i)$. For at most $K$ slots, select eligible requests by descending positive savings $b_i-r_i$ up to $K$. Replacing a selected request by an excluded one with higher savings lowers cost by their difference. This argument does not require independent outcomes.

**One slot in a shift.** For confidences 0.60 and 0.75, perfect review at cost 0.20 saves 0.20 and 0.05. Reviewing the first leaves a 0.25 risk on the second for a total of 0.45. Reviewing the second costs 0.60 overall and reviewing neither costs 0.65. Specify tie keys in advance, for example arrival time followed by request identifier. Keep the last selected and first displaced cases to trace one score's effect on another decision.

For unequal review duration, budget time. For multiple reviewers, account for individual costs, error rates and capacities. Solve the constrained allocation or check approximations on small exact instances. [Alves et al. (2024, §§3.2–3.3)](https://arxiv.org/pdf/2403.06906) test constrained allocation with simulated fraud analysts. Measure the actual team's errors separately. If decisions cannot wait for a complete batch, replay arrivals under actual capacity, resets, deadlines and queue states. Batch optimization uses future arrivals and serves only as a reference with advance information.

### 8.4 Evaluate the whole policy

Report automatic coverage, conditional error among automated cases, review demand and completions, timeouts, fallback outcomes and realized cost per eligible request. Conditional error is undefined at zero automatic coverage. With evaluation weights $w_i$ of positive total and all relevant costs observed, average costs as $\sum_i w_i C_i/\sum_i w_i$. Include displaced requests. The predictor's probabilities yield expected costs. Realized costs require actual actions, outcomes and costs. When inspection status fully determines the cost given the action, replay with labels from independent audits.

Representative independent inspection of both automated and reviewed batches can estimate failure rates in both groups. Inspecting only rejected batches can leave released-batch risk unknown. Even complete labels may leave reviewer mistakes on never-reviewed cases unknown. See [Lakkaraju et al. (2017, §1)](https://doi.org/10.1145/3097983.3098066) on selective labels.

When actions change outcomes, use an appropriate evaluation design. For example, randomized actions logged with their selection probabilities permit reweighting if the original policy gives positive probability to each action required by the new policy at relevant inputs and consistency and sampling assumptions hold. Small probabilities can destabilize estimates. See [Wang, Agarwal and Dudík (2017)](https://proceedings.mlr.press/v70/wang17a.html). For coupled allocations check support at the level where actions interact. Identify the population lacking required action observations and the evidence needed before adoption.
