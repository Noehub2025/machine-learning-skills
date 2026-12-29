# Decide whether and how to impute values

Chapter III · [§§1–2](quality.md) · [§3](fallback.md) · [§4](missingness.md) · [§§5–6](measurements.md) · [§7](bounds.md) · §8 · [Sources](#references)

## 8. Decide whether and how to impute

If the evidence settles the required question, deliver that conclusion directly. If a model requires complete inputs, first compare simple placeholders with necessary indicators against a method requiring fewer inputs. Before adding estimation, specify the output you expect it to improve and the measure that will test the improvement.

### 8.1 Evaluate input recovery and task prediction separately

Use the notation of [§4.4](missingness.md#44-determine-whom-the-observed-measurements-represent). Let $X$ be applicable but potentially missing, $Z$ the other known conditions, $R=0$ the event that $X$ was not obtained, and $Y$ the prediction target. Two uses place different requirements on the same estimate.

- **Deliver an estimate of $X$.** Specify permitted outputs and the cost of errors. For the relevant conditional distribution, with unrestricted real-valued outputs and the requisite moments, the conditional mean minimizes expected squared loss and a conditional median minimizes expected absolute loss. Under equal misclassification costs, choose a category of highest conditional probability. If the output must be a valid combination, compare expected losses within the permitted set.
- **Predict $Y$ from available information.** Under squared loss, for $Y$ with a finite second moment and unrestricted real-valued predictions, the desired forecast when $X$ is missing is the conditional mean. By the law of iterated expectations,

$$
E[Y\mid Z,R=0]
=E\!\left[E[Y\mid X,Z,R=0]\mid Z,R=0\right].
$$

The right side uses both the relationship between the target and different values of $X$ and the conditional distribution of $X$ among unmeasured cases. Substituting an estimate of $X$ into a predictor designed for complete inputs generally cannot perform both operations.

For example, given $Z,R=0$, suppose $X$ is equally likely to be 1 or 3 and $Y=X^2$. Squaring the mean of 2 gives 4. Averaging the two outcomes gives 5. The difference arises because $E[X^2\mid Z,R=0]$ also includes the conditional variance. Knowing the two possible values without their probabilities would not even establish the average of 5.

**Check two conditions before borrowing the relationship from measured cases.** Direct substitution of the conditional mean from the measured group for the inner expectation generally requires the following equality throughout the range of use,

$$
E[Y\mid X,Z,R=0]=E[Y\mid X,Z,R=1],
$$

and support in the measured data for the combinations to be predicted. Extrapolation beyond that support requires further justification.

The missing at random (MAR) assumption in [§4.4](missingness.md#44-determine-whom-the-observed-measurements-represent) constrains observation of $X$. By itself it cannot ensure this equality. In the testing example in [§4.6](missingness.md#46-distinguish-identifying-placeholders-from-using-information-about-collection), given $Z$, unrecorded cues that influence an operator's decision to order a test may be independent of $X$ yet associated with $Y$. Observation probability can then be constant across $X$ while the groups have different target means even at the same $X,Z$.

Conversely, different overall risks across groups do not directly refute equality of means given $X,Z$. Since the unmeasured group lacks $X$, verification usually requires independent follow-up measurements or further assumptions.

**The outer expectation also needs the conditional distribution of $X$ in the unmeasured group.** Under the single-variable MAR setting of [§4.4](missingness.md#44-determine-whom-the-observed-measurements-represent), the conditional distribution of $X$ from measured cases can be used where both groups have support given $Z$. Equality of the inner target means alone does not imply equal distributions of $X$.

With sufficient outcome records in the missing group, refit a predictor on a representation that preserves missingness and learn $E[Y\mid Z,R=0]$ directly. Even with a constant placeholder, the prediction can differ from plugging that constant into the original formula. In finite samples, performance still depends on representation, model capacity, and support for the observed missingness patterns (Le Morvan et al., 2021, and Le Morvan & Varoquaux, 2025).

### 8.2 Compare observation conditions at training and prediction

Reconstruct development examples as they would appear at the intended time of use. In particular, check whether a table completed retrospectively would also be complete at prediction time. Apply the following checks to both common patterns and patterns with serious consequences (Sisk et al., 2023).

| Training | Prediction | Alternatives and limits to assess first |
|---|---|---|
| Some records incomplete | Task guarantees complete data | Compare using complete records alone with retaining incomplete records. Check whom the complete cases cover and provide for failure of the guarantee |
| Some records incomplete | Missingness also permitted | Compare collection rules, sources, and pattern frequencies. Reproduce actual inputs and visible indicators during training |
| Complete data | One field or an entire group may be missing | Investigate why training shows no gaps. Consider a separate model using only stable inputs. Check simulations against genuine gaps |
| One variable missing throughout fitting | New version starts supplying it | Use the remaining inputs initially. Evaluate once paired observations of that variable and the target accumulate. Values appearing in the new column alone cannot justify activating it |

Keeping only complete records changes both sample size and composition. For 20 variables each missing 5% of the time with independent missingness events, the complete fraction is $0.95^{20}\approx35.8\%$. If all 20 are always missing together, it is 95%. Use the joint records in [§1.5](quality.md#15-measure-the-impact-of-joint-availability) to measure actual loss. Identify sources, entities, and periods systematically excluded.

Even if deployment guarantees complete inputs, check whether restricting training to complete records changes the conditional distribution of the target for the same input values. If missingness is allowed at deployment, predictive quality on complete records describes only that subset. The remaining requests still need a feasible response.

### 8.3 Select a method according to the evidence it requires

| Evidence available | Candidate methods | Questions to settle first |
|---|---|---|
| Only the fact that an input is missing | Placeholder fixed in advance or representative of training data, with indicators as needed | Does the placeholder enter measured statistics or distort distances, products, or rankings? |
| Enough measurements under matching conditions | Group means, medians, category distributions, or estimates shrunk toward a larger group's reference value | Are grouping variables available? Does the group represent the cases needing estimates? Which broader group serves small or new groups? |
| Other inputs explain the quantity | Regression, classification, nearest neighbors, or multivariate conditional models | Are reference cases comparable? Can auxiliary inputs fail together? What happens beyond observed support? |
| Entity state persists over short periods | Carry forward the last reliable value with elapsed time and update status | Check original time, maximum age, state changes, replacements, and handling when no value was ever obtained |
| Hard bounds or legal combinations | Estimate within the feasible set or supply partial information directly | Are the values mutually compatible? What supports their relative likelihoods within the range? |
| Recurrent missingness patterns | State interactions in a shared model or separate fits by pattern | Count independent entities and valid labels. Specify fallback for unseen patterns and assess maintenance costs |

**Check data and computation requirements under deployment conditions.** The same statistical method can have different implementations. If a single request must receive an immediate prediction, identify its dependencies and determine whether that request plus previously prepared versions suffice.

| Dependency at prediction time | Preparation required | Focus of acceptance |
|---|---|---|
| Fixed parameters or lookup | Constants, group tables distributable with the model, or fitted regression parameters | A single case can be processed with versions fixed. Test new groups, missing grouping keys, and incompatible versions |
| Online neighbor retrieval | Accessible reference records, scales, search index, and corresponding versions | Measure memory use and retrieval time. Verify index synchronization with the reference collection. Provide an independent alternative for timeouts or no eligible neighbors |
| Multiple estimation rounds in a fixed order | Fitted estimators for each round, update order, number of rounds or stopping criterion | Even when one request can run independently, verify the maximum number of steps and which method takes over when time expires |
| Other new entities in the same batch | Required members, batch closing time, and reestimation rules | Waiting for a batch or refitting jointly precludes a promise of immediate individual responses. Use a validated independent method or specify batch delivery |

A method may require both retrieval and iteration. Under [§3.3](fallback.md#33-measure-actual-coverage-under-time-and-capacity-constraints), include data access, search, iteration, and necessary fallback in the same request's time and capacity budget. Measure high latency percentiles and timeout rates at intended concurrency. Separately test bursts of imputation requests when an entire input group goes missing.

**Groups and neighbors.** Record valid sample sizes, dispersion, and the next broader reference for each group. With few examples, give more weight to a comparable broader group. Determine the amount of shrinkage within the eligible fitting data. For neighbors, also record actual comparison dimensions, scales, overlap requirements, and distances. Avoid forcing a match on small numerical distance when critical operating conditions cannot be compared. Change one auxiliary input and check the effect on neighbors and all estimates that depend on it.

**Distinguish cache reuse from carrying a previous value forward.** Cache reuse in [§3.2](fallback.md#32-choose-a-path-that-can-operate-independently-when-data-are-insufficient) requires verifying the entity and version of an earlier snapshot, its validity period, and propagation of corrections or revocations to copies. Using the last observation to estimate the current value also requires evidence of persistence. Check for revocation of the original, rule out replacements, restarts, and operating changes, and specify a maximum carry-forward duration. When retrieving a previous value from a cache for estimation, both sets of conditions apply.

Measure age from the original observation. Retransmission, insertion into a cache, and the previous imputation leave age unchanged. To interpolate between two endpoints, verify that both effective versions were readable by this input cutoff and that no intervening state change broke continuity.

**Multivariate iteration.** Record initial values, the target and auxiliary variables for each step, update order, stopping criterion, and treatment of nonconvergence. At each round, check for unintended changes to measured values and trace which inputs inherit changes in earlier estimates. Multiple rounds producing a single completed dataset still constitute single imputation. Track versions of reference data, fitted parameters, transformation rules, and predictor together.

### 8.4 Check imputed values jointly

Columnwise validity is only the first step. Check whether the completed input vector belongs to the compatible set in [§7.1](bounds.md#71-check-whether-the-required-result-is-already-determined). If constraints cannot hold together, first investigate membership, units, versions, and conflicting evidence. Clipping each column to its own range may still violate joint relationships.

- **Totals and components.** When the total is exact and components are exhaustive, they must sum to it. Obtain a single missing component by subtraction. For several missing components, estimate them jointly or estimate some and derive the rest from the constraints. If unlisted components are known only to be nonnegative, the known total supplies an upper bound on the sum of listed components.
- **Measurements and errors.** When totals and components are separately measured, check errors, rounding, and shared sources first. If the total is also imprecise, avoid forcing the last component to absorb the entire discrepancy. Use error evidence to specify allowable differences and retain adjustments and unresolved concerns.
- **Categories and order.** Selecting the most common product series, model, and interface separately can produce a nonexistent product. Enumerate legal combinations under the effective version first. Also check temporal order, hierarchies of levels, and mutually exclusive choices jointly.

Record each value's basis. Subtracting all other known components from an exact total determines a residual by a known relationship. If either the total or a subtracted amount depends on estimation, so does the residual. Although both residuals satisfy the sum constraint exactly, neither counts as a direct measurement when tallying measured samples.

### 8.5 Decide when to retain multiple possible values

First vary unknown values within the compatible set and check for changes to predictions, ordering, or final actions. If every feasible input implies the same action, greater precision offers no benefit for that action. If only a few scenarios were tested, report stability under those scenarios alone.

**Distinguish ranges from probabilities.** For the squared relationship in [§8.1](#81-evaluate-input-recovery-and-task-prediction-separately), if the conditional probability of $X=3$ is $p$, the conditional mean of $Y$ is $1+8p$. If the evidence supports only $0.2\le p\le0.6$, the mean lies in $[2.6,5.8]$. Without evidence of relative probabilities, present several values for sensitivity analysis. Equal weighting would introduce an additional assumption of equal probability.

Consider multiple imputation or repeated draws of possible inputs when the evidence supports estimating a joint distribution and the unknown portion materially affects predictions. Make three choices explicit before implementation.

1. **How to generate several datasets.** State the conditioning information, basis for sampling, dependencies among variables, and constraints. To represent uncertainty in fitted parameters, specify how parameters vary between draws. Repeated sampling cannot compensate for systematically omitted values.
2. **Which model to pair with each dataset.** Varying inputs to a fixed predictor for a new request, fitting models separately on multiple imputed training sets and combining predictions, and pooling parameters before prediction have different interpretations. For nonlinear models, pooling parameters and pooling predictions generally give different results (Mertens et al., 2026).
3. **Which scale to aggregate on.** For event probabilities, average the conditional probabilities with appropriate weights. Averaging log odds and converting back generally gives a different result. For a quantile of a mixture, combine the conditional distributions first, then extract the quantile. One quantile from each component generally does not suffice.

Repeat the full sampling procedure for the same requests. Check output variability, the proportion crossing a decision threshold, execution time, and whether predictions can continue after a timeout. Variation among imputations reflects only the sampling procedure used. Separately assess variability of the target itself, model error, and risk from distribution shifts.

### 8.6 Compare alternatives under actual availability conditions

**First check whether one new request can run independently.** Supply only the information readable for that request and the fitted state. Complete every step from detecting missingness to delivering a prediction. Check for unexpected reliance on groups defined retrospectively, future members of the same batch, unreleased revisions, or the request's own target value. For deliberate batch processing, specify closing conditions and available members.

For methods claiming independent processing, fix versions, reference collections, and sources of randomness. Process the same request alone and in batches with different requests. Compare imputed values, validity indicators, final predictions, and actions. If unrelated requests change a result, first check for on-the-fly recomputation of group references, scales, or neighbor sets. If differences arise under heavy load, also check whether timeouts triggered different paths.

In each validation round, fit the imputer, group references, and downstream model only on the corresponding training portion. When learning parameters from known outcomes, distinguish supervision available in training from information that each imputation must read. If labels help fit representations of training examples, prevent targets from the example itself or related examples from returning through the estimation step as inputs. See [Chapter IX, §2.3](../fitting/scope.md#23-separate-selection-of-a-shared-transformation-from-estimation-of-row-outcomes).

| Evaluation purpose | Preferred data and comparison | Scope of interpretation |
|---|---|---|
| Test recovery of inputs | Mask selected held-out measurements. Also simulate joint failures, rule-based missingness, and consecutive gaps | Tests recovery under the specified gaps among previously measurable cases. It cannot establish equal accuracy among cases never measured |
| Verify the genuinely missing group | Use independent follow-up measurements or parallel records. Inspect entity state, reference times, and selection for follow-up | If the entity changed, a later measurement cannot serve as ground truth for the original time |
| Compare predictive benefit | Compare simple and candidate methods under the same roster and cutoff by actual missingness pattern, source, and subgroup | Compare predictive errors where labels are comparable. Report unconfirmed labels and changes in coverage by path separately |
| Assess continued operation | Replay source outages, joint loss of auxiliary inputs, version changes, and expiration. Check latency, cost, and backup capacity | Specify conditions supported by evidence and those still requiring restrictions or a return to the previous method |

When masking a measured value artificially, handle its copies at the same time and regenerate state indicators, historical summaries, and other derived inputs under the simulated gap. If an old summary can still recover the value, the test will overstate recovery performance.

Compare paired losses on outputs both methods can supply. Also list newly covered outputs, lost outputs, and cases moved to referral. Before combining results, agree on the costs of different delivery states. Otherwise report them separately. When quantifying uncertainty in differences, preserve groups of results arising from the same entity or outage.

If complex imputation only populates more positions without improving the required decisions, coverage, or verified task performance, favor the simpler method. If gains occur only under specific conditions, restrict use to those conditions and specify in advance when to reassess or disable it.

### 8.7 Record observation handling and verify acceptance

Record shared rules by feature family and list exceptions that can change decisions. For an initial low-risk project, combine the applicable material on one page and attach boundary records sufficient to reconstruct results. If an error could affect many requests, important subgroups, or costly actions, first set acceptable error rates, coverage, and response times, then arrange independent verification.

| Record | Evidence to retain | Acceptance method | Suggested reviewers |
|---|---|---|---|
| Task and minimum requirements | Roster, required judgments, applicable denominator, and full and reduced specifications | Check full operation, degradation, fallback, and referral. Inspect undelivered outputs and requests with multiple outputs separately | Business owners, domain specialists, modelers |
| Sources and availability times | Originals, units, versions, collection conditions, cutoff, and evidence for states | Contrast zero, unavailable, inapplicable, and eligibility unknown. Replay after removing later data | Data and platform teams, domain specialists |
| Readings and quality | Qualifiers, methods, endpoints, check status, independent references, and scope of corrections | Review extremes, long constant runs, unfinished checks, and withdrawals of evidence | Domain specialists, quality and data teams |
| Derived calculations | Members, weights, denominators, joint constraints, and degree of certainty | Vary unknowns within the feasible range. Test both sides of thresholds and undefined cases | Domain specialists, modelers |
| Representation and estimation | Distinctions among originals, placeholders, estimates, and corrections. Indicators, eligible fitting data, reference collections, and versions | Test first missing values, entirely empty inputs, and joint loss of auxiliary sources. Verify independent processing of a single request | Modelers, data team |
| Training and deployment consistency | Mask participation, missing-value routing, storage conventions, numerical tolerances, and decision rules | Inspect outputs and gradients during training. Compare inputs, scores, and actions for each output in training-side inference and deployment | Modelers, platform team |
| Prediction and fallback | Waiting deadline, imputation time, backup dependencies, capacity, and referral conditions | Replay expiration and sustained outages. Check backup load, timeouts, and missed responses. Report all four measures in [§3.3](fallback.md#33-measure-actual-coverage-under-time-and-capacity-constraints) separately | Platform team, business owners, modelers |
| Shared use of outputs across paths | Cases served, score meanings, thresholds, ranking rules, and interval requirements by path | As applicable, assess calibration near thresholds, cross-path ordering errors, interval coverage, and extent of exceedances. Identify gaps in label evidence | Modelers, business owners, evaluation lead |
| Adoption and reassessment | Simple and candidate methods, group errors, unverifiable scope, and conditions for discontinuation | Recheck benefits, losses, and new dependencies on the same requests. Explain grounds for retaining or changing the method | Modelers, quality team, business owners |

Follow dependencies to repeat checks when source versions, collection policies, measurement methods, reference collections, models, or inference engines change. Even if overall missingness remains constant, reassess applicability when the composition of missing cases, errors found independently, frequency of joint failures, or fallback load moves beyond the validated range.

#### Example record for predicting batch duration from ten quality checks

These records are simulated. Each batch arrival triggers one prediction request with one required output. A prediction is due within one minute of arrival. If prediction is infeasible, referral must be completed within the same minute. All ten sampling points apply to every batch, and the quality measure at each point lies in $[0,10]$ by definition. Assume that the point values and bounds below have been verified and that no other joint constraints apply.

| Item | Confirmed rules and evidence |
|---|---|
| Task and timing | Predict elapsed time from arrival to completion of processing. Identify the result by batch number and arrival event. Use only quality evidence readable strictly before arrival |
| Feature family $G$ | First, is the equally weighted mean across the ten points below 4.5? Second, do at least three points strictly exceed 5? Each answer may be yes, no, or undetermined |
| Conditions for use | Count the family as fully usable if both answers are definite. When only the first is definite, use the reduced specification and explicitly supply the undetermined state of the second. Assume supporting model validation for both cases |
| Disabling the family and falling back | Disable the family if the first answer is undetermined. Prefer a backup prediction based solely on independent work orders. Reserve time to refer to scheduling staff if the work order is also unavailable or the backup cannot finish on time |
| Processing decision | Leave point values unimputed. Domain specialists confirm the range and reporting rules, modelers check both judgments, and data and platform teams reconstruct timing, routing, and counts. Retest after reporting rules change |

The first eight values are 1, 2, 2, 3, 4, 4, 6, and 8. They sum to 30, with two strictly above 5. The ninth report guarantees $0\le x_9<3$. The tenth observation is unavailable. The ten-point mean lies in $[3,4.3)$. The mean of 3.75 describes only the eight point values. To settle the second question, determine whether the tenth exceeds 5. The exact ninth value is unnecessary.

Each row below represents a possible set of evidence at the cutoff. All conditions remain fixed except the changes shown.

| Evidence at cutoff | Ten-point mean | Number above 5 | Answers | Feature family and prediction path |
|---|---|---|---|---|
| Ninth below 3, tenth unavailable | $[3,4.3)$ | 2 or 3 | Yes, undetermined | Usable in degraded mode |
| Tenth exactly 5 | $[3.5,3.8)$ | 2 | Yes, no | Fully usable |
| Tenth equal to 6 | $[3.6,3.9)$ | 3 | Yes, yes | Fully usable |
| Ninth reported only as “not detected,” with no support for the previous upper bound. Tenth still unavailable | $[3,5]$ | 2 to 4 | Undetermined, undetermined | Disable the family. Fall back to work orders or refer |

Under the first row, preserve the original inputs and decision to use degraded mode even if the tenth value arrives after the cutoff. Use the late value only for review or subsequent predictions whose timing requirements it meets.

**Verify delivery and labels.** Consider 1,000 simulated requests for batches arriving on the same day under these rules. Both the feature family and prediction target apply to every batch. Assume that 995 batches receive timely automatic predictions and that scheduling staff acknowledge receipt of the other five within one minute. Check processing outcomes at 08:00 the following day. Count a label as confirmed only when both arrival and completion records have been verified and correctly paired.

| Actual path | Requests | Timely automatic predictions | Requests completed as agreed | Confirmed durations |
|---|---:|---:|---:|---:|
| Fully usable, primary method | 900 | 900 | 900 | 891 |
| Reduced availability, primary method | 60 | 60 | 60 | 54 |
| Family disabled, backup model | 35 | 35 | 35 | 28 |
| Family disabled, referral to scheduling staff | 5 | 0 | 5 | 2 |
| Total | 1,000 | 995 | 1,000 | 975 |

Full availability is 90% and reduced availability is 6%, for a combined $C_G=96\%$. The on-time automatic prediction rate is 99.5%, the request completion rate 100%, and the label confirmation rate 97.5%. The five referrals remain in the denominator of the label confirmation rate.

The backup model delivered 35 timely predictions, but errors can be checked for only 28 at this time. Investigate why the other seven remain unconfirmed. If longer batches yield outcomes later, evaluation on these 28 alone may understate prediction error for long jobs. A referred batch without an automatic prediction cannot be assigned zero prediction error even if its label becomes available.

## References

### Data quality, model inputs, and conditions for prediction

- Breck, E. et al. (2019). [Data Validation for Machine Learning](https://proceedings.mlsys.org/paper_files/paper/2019/file/928f1160e52192e3e0017fb63ab65391-Paper.pdf). *MLSys*, 1, 334–347.
- Che, Z. et al. (2018). [Recurrent Neural Networks for Multivariate Time Series with Missing Values](https://doi.org/10.1038/s41598-018-24271-9). *Scientific Reports*, 8, 6085.
- Gneiting, T., & Raftery, A. E. (2007). [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437). *Journal of the American Statistical Association*, 102(477), 359–378.
- Ma, M. et al. (2022). [Are Multimodal Transformers Robust to Missing Modality?](https://openaccess.thecvf.com/content/CVPR2022/papers/Ma_Are_Multimodal_Transformers_Robust_to_Missing_Modality_CVPR_2022_paper.pdf). *CVPR*, 18177–18186.
- Mercaldo, S. F., & Blume, J. D. (2020). [Missing Data and Prediction: The Pattern Submodel](https://academic.oup.com/biostatistics/article/21/2/236/5092384). *Biostatistics*, 21(2), 236–252.
- Perdomo, J. et al. (2020). [Performative Prediction](https://proceedings.mlr.press/v119/perdomo20a.html). *ICML*, PMLR 119, 7599–7609.
- Perez-Lebel, A. et al. (2022). [Benchmarking Missing-Values Approaches for Predictive Models on Health Databases](https://doi.org/10.1093/gigascience/giac013). *GigaScience*, 11, giac013.
- Schelter, S. et al. (2018). [Automating Large-Scale Data Quality Verification](https://www.vldb.org/pvldb/vol11/p1781-schelter.pdf). *Proceedings of the VLDB Endowment*, 11(12), 1781–1794.
- Ulrich, M. [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/). *Site Reliability Engineering*, Chapter 22.
- Van Calster, B. et al. (2016). [A Calibration Hierarchy for Risk Models Was Defined: From Utopia to Empirical Data](https://doi.org/10.1016/j.jclinepi.2015.12.005). *Journal of Clinical Epidemiology*, 74, 167–176.

### Missingness mechanisms, imputation, and prediction

- Agniel, D., Kohane, I. S., & Weber, G. M. (2018). [Biases in Electronic Health Record Data Due to Processes within the Healthcare System: Retrospective Observational Study](https://www.bmj.com/content/361/bmj.k1479). *BMJ*, 361, k1479.
- Le Morvan, M. et al. (2020). [Linear Predictor on Linearly-Generated Data with Missing Values: Non Consistency and Solutions](https://proceedings.mlr.press/v108/morvan20a/morvan20a.pdf). *AISTATS*, PMLR 108, 3165–3174.
- Le Morvan, M. et al. (2021). [What’s a Good Imputation to Predict with Missing Values?](https://proceedings.neurips.cc/paper/2021/file/5fe8fdc79ce292c39c5f209d734b7206-Paper.pdf). *NeurIPS*, 34, 11530–11540.
- Le Morvan, M., & Varoquaux, G. (2025). [Imputation for Prediction: Beware of Diminishing Returns](https://proceedings.iclr.cc/paper_files/paper/2025/file/65e837e76a5308df3d5544aab6196e21-Paper-Conference.pdf). *ICLR*.
- Mertens, B. J. A. et al. (2026). [Predictive Averaging and Rubin’s Rule-Based Model Pooling to Predict Survival Risk with Imputations in the Presence of Missing Patient Data: Methodology and Verification Using Two Case Studies and Simulations](https://link.springer.com/article/10.1186/s12874-026-02888-z). *BMC Medical Research Methodology*, 26, 180.
- Molenberghs, G. et al. (2008). [Every Missingness Not at Random Model Has a Missingness at Random Counterpart with Equal Fit](https://doi.org/10.1111/j.1467-9868.2007.00640.x). *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 70(2), 371–388.
- Rubin, D. B. (1976). [Inference and Missing Data](https://doi.org/10.1093/biomet/63.3.581). *Biometrika*, 63(3), 581–592.
- Seaman, S. et al. (2013). [What Is Meant by “Missing at Random”?](https://doi.org/10.1214/13-STS415). *Statistical Science*, 28(2), 257–268.
- Sisk, R. et al. (2023). [Imputation and Missing Indicators for Handling Missing Data in the Development and Deployment of Clinical Prediction Models: A Simulation Study](https://doi.org/10.1177/09622802231165001). *Statistical Methods in Medical Research*, 32(8), 1461–1477.
- Van Ness, M. et al. (2023). [The Missing Indicator Method: From Low to High Dimensions](https://arxiv.org/pdf/2211.09259). *KDD*, 5004–5015.
- Zhou, H., Balakrishnan, S., & Lipton, Z. C. (2023). [Domain Adaptation under Missingness Shift](https://proceedings.mlr.press/v206/zhou23b/zhou23b.pdf). *AISTATS*, PMLR 206, 9577–9606.

### Measurement, quality control, and upstream extraction

- Guo, C. et al. (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). *ICML*, PMLR 70, 1321–1330.
- Ovadia, Y. et al. (2019). [Can You Trust Your Model’s Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift](https://papers.nips.cc/paper_files/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html). *NeurIPS*, 32, 13991–14002.
- International Union of Pure and Applied Chemistry. (2025). [Limit of Quantification](https://goldbook.iupac.org/terms/view/08022). *Compendium of Chemical Terminology*, 5th ed., entry 08022.
- Joint Committee for Guides in Metrology. (2008). [Evaluation of Measurement Data — Guide to the Expression of Uncertainty in Measurement](https://www.bipm.org/en/doi/10.59161/jcgm100-2008e). JCGM 100:2008, §5 and Annex F.
- Joint Committee for Guides in Metrology. (2012). *International Vocabulary of Metrology — Basic and General Concepts and Associated Terms*, 3rd ed., JCGM 200:2012. [§2.36 Coverage Interval](https://jcgm.bipm.org/vim/en/2.36.html), [§4.18 Detection Limit](https://jcgm.bipm.org/vim/en/4.18.html).
- National Center for Health Statistics. (2024). [National Health and Nutrition Examination Survey, August 2021–August 2023. Lead, Cadmium, Total Mercury, Selenium, & Manganese — Blood (PBCD_L)](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/PBCD_L.htm). See “Detection Limits.”
- National Institute of Standards and Technology and SEMATECH. [Detection of Outliers](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm). *e-Handbook of Statistical Methods*, §1.3.5.17.
- Taylor, B. N., & Kuyatt, C. E. (1994). *Guidelines for Evaluating and Expressing the Uncertainty of NIST Measurement Results*. NIST Technical Note 1297. [§5 Combined Standard Uncertainty](https://www.nist.gov/pml/nist-technical-note-1297/nist-tn-1297-5-combined-standard-uncertainty), [Appendix A. Law of Propagation of Uncertainty](https://www.nist.gov/pml/nist-technical-note-1297/nist-tn-1297-appendix-law-propagation-uncertainty).
- U.S. Integrated Ocean Observing System. (2020). [Manual for Real-Time Quality Control of In-situ Temperature and Salinity Data](https://cdn.ioos.noaa.gov/media/2020/03/QARTOD_TS_Manual_Update2_200324_final.pdf). Version 2.1, Table 3-1 and §3.3.1, especially Tests 6 and 7.
- Wagner, R. J. et al. (2006). [Guidelines and Standard Procedures for Continuous Water-Quality Monitors: Station Operation, Record Computation, and Data Reporting](https://pubs.usgs.gov/publication/tm1D3). U.S. Geological Survey Techniques and Methods 1–D3.
