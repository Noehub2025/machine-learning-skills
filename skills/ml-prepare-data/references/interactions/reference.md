# Choose a reference and check deviations

Chapter V · [§§1–2](pairs.md) · [§§3–4](search.md) · [§§5–6](support.md) · [§7](order.md) · §8 · [Sources](#references)

## 8. Choose reproducible references and verify the design

### 8.1 Match each deviation to a specific question

For each reference, state the conditions it represents, the entity and period it describes, how it is produced, and how often it is updated. Decide whether the comparison concerns a target, boundary, typical level, or existing prediction before choosing a difference, ratio, threshold test, or the original values alone.

| Distinction to preserve | Candidate calculation | Additional evidence required |
|---|---|---|
| Direction and distance relative to a target $r$ | $x-r$ or $\lvert x-r\rvert$ | Keep only the absolute value when departures on both sides have the same consequences |
| Different costs for excess and shortfall | $(x-r)_+$ and $(r-x)_+$ | Whether the two terms can receive separate weights and whether continuity is required at zero |
| Margins to a lower limit $L$ and upper limit $U$ | $x-L$ and $U-x$ | Check $L\le U$, endpoint inclusion, and whether both limits use the same units and version |
| Signed margin to the nearest boundary | $\min(x-L,U-x)$ | Positive inside the interval, zero on a boundary, and negative outside. Retain the side separately if direction matters |
| Level relative to a rating or scale | $x/r$ or $(x-r)/r$ | Positive reference, error bounds, scale differences, and changes of reference |

**Distinguish specification limits from decision limits.** A specification defines the permitted range. Acceptance procedures may set different decision thresholds to control the risk of incorrect decisions (Joint Committee for Guides in Metrology, 2012, §§8–9). The useful margin depends on whether the target is the true state, a subsequent inspection result, or an action. A reading within specification cannot guarantee that the true value conforms. If the sole aim is to reproduce a known current rule and all necessary conditions are available, apply the rule directly.

When the reference is an interval or a set of candidates, determine the range of possible deviations over all compatible combinations. If the entire range lies on one side, report the confirmed direction. If it straddles the boundary, preserve the unresolved state. Apply the endpoint rule to values exactly on the boundary. A rounded display cannot determine membership.

### 8.2 Check comparability with an entity's history, peers, standards, and indices

| Source of the reference | Conditions to check | What to retain if the reference is inadequate |
|---|---|---|
| The entity's own history | Comparable loads, phases, measurement definitions, and continuity of state, including comparability before and after maintenance, replacement, or zero adjustment | Current level, time since the last valid observation, history length, and effective support |
| Other entities in the same period | Membership criteria, shared operating conditions, inclusion of the entity itself, member availability times, and weights | Actual member count, coverage, and grouping level. Fall back to a broader eligible group if necessary |
| Rating, contract, or specification | Identity, configuration, effective period, supersession, applicable time, and available version | Original values and confirmed specification details. A missing specification does not establish compliance |
| Price index or external benchmark | Region, definition, base period, release time, revisions, and linkage across changes of base | Original current value, most recent available period, and lag. Distinguish initial and revised values |
| Expected level fitted from historical data | Eligible fitting data, independence, update schedule, and reproducibility at prediction time | Original quantity and a verified shared reference. Record source changes separately |

**An entity's own reference depends on history length.** When estimating a typical level, distinguish short histories, resets, and prolonged stable operation. For $n$ independent, identically distributed historical readings with variance $\sigma^2$, the variance of the sample mean is $\sigma^2/n$. Repeated reports from the same batch, serial dependence, or mixed operating conditions preclude direct substitution of the row count. Compare deviation magnitudes and errors by history length. Consider shrinking estimates toward a comparable group. If the current value enters the historical mean, specify whether the aim is to measure deviation before the update or the remaining difference afterward.

**Decide whether the entity belongs in its own peer reference.** Let $x_i$ be its value, with nonnegative group weights summing to 1 and its own weight $w_i<1$. Suppose removing it preserves relative weights among all other members. Write $\bar x$ for the mean including it and $\bar x_{-i}$ for the mean excluding it. Then

$$
x_i-\bar x=(1-w_i)(x_i-\bar x_{-i}).
$$

For $n>1$ equally weighted entities, the factor is $(n-1)/n$. The greater the entity's weight, the more its inclusion attenuates the deviation. If it is the only member with positive weight, the deviation including it is zero and the reference excluding it is undefined. When an entity contributes several rows, decide whether to exclude one row or the whole entity according to the question. For exclusion of the entity, $x_i$ in the identity must represent its weighted level within the group.

A request requiring an immediate answer on arrival cannot use members known only at the end of the shift. If the task requires waiting for a complete batch, fix its boundaries and verify invariance to reordering. Temporary partitions used for computation must leave peer membership unchanged.

**Check the base period and version of an external index together.** Using a comparable series of positive price indices $I_t$, express an amount $x_t$ from period $t$ at reference-period $b$ prices as $x_t I_b/I_t$. Multiplying both indices by the same positive factor leaves this value unchanged. If rebasing also changes the basket or coverage, verify how the series are linked. When the current index has yet to be released, substituting the preceding period's index or a preliminary estimate changes the reference. Repeat the comparison using the versions actually available.

### 8.3 Distinguish a current forecast, a confirmed error, and a correction to predict

For each upstream forecast, retain at least the issuance cycle, availability time at the prediction system, target time, forecast lead time, and version. For each observation, also record the time it describes and when it became available with the required confirmation. Align the same entity, measure, and target period first. If several cycles refer to the same period, use the cycle or lead time specified by the task. Exclude retrospective selection of the version closest to the outcome.

This chapter defines the additive correction to learn as **actual value minus baseline**. Let $b_{r,t}$ be the baseline forecast issued in cycle $r$ for time $t$ and $y_t$ the corresponding outcome. Assess each quantity at input cutoff $c$.

| Quantity | Use at the cutoff | Required conditions |
|---|---|---|
| $b_{r,t}$ for a future time $t>c$ | Known input about the future or current baseline to correct | Already issued and available, with a version that meets task requirements |
| $e_{r,s}=y_s-b_{r,s}$ for an earlier time $s$ | Historical error as an input | The forecast version and corresponding observation are available, and the observation meets the confirmation requirement |
| Future $e_{r,t}=y_t-b_{r,t}$ | Training target once the outcome matures | Ineligible as a current input. Match it later to the baseline originally specified |
| Predicted $\widehat e_{r,t}$ | Model estimate of the future deviation | Recover the delivered forecast as $\widehat y_t=b_{r,t}+\widehat e_{r,t}$ |

The latest confirmed forecast error can inform corrections at later lead times. Delays in both forecasts and observations determine which errors are available (Hieta & Partio, 2025, §2.3). Their implementation subtracts a predicted bias, so check the sign convention before reusing a correction. Suppose a forecast for 12:00 is processed at 10:20 and the 10:00 observation becomes available only at 10:25. Use an earlier eligible error or another procedure. A missing observation gives no reason to assume zero error.

Let $h=t-c$ be the interval from the current input cutoff to the target time. It may differ from the upstream lead time measured from forecast initialization. For a lagged error taken $\ell$ before the target time, the associated observation time is $t-\ell=c+h-\ell$. If $\ell<h$, the observation is still in the future. If $\ell\ge h$, confirmation delays still matter. When estimated errors are used recursively, retain their source and number of recursive steps and replay the same updates as at prediction time (Jobst et al., 2024, §3.2).

### 8.4 Reconstruct training conditions when using an existing model as a baseline

| Use | Quantities needed for a training row | Dependencies at prediction time |
|---|---|---|
| Use baseline $b$ as an ordinary input | A baseline generated from eligible data, the other inputs, and the subsequent outcome | The current baseline must be available. The model can reweight it |
| Use deviation $x-b$ of a known quantity from the baseline as an input | Both quantities for the same entity and period, available by the input cutoff | Both must arrive. Provide an alternative if either is missing |
| Fit a future correction $y-b$ | The baseline $b$ available at the time and the subsequently confirmed outcome $y$ | Add the predicted correction to the current baseline. The unknown current outcome is unnecessary |

**Separate historical replay from evaluation of a new design.** To reconstruct past service, retrieve the scores actually issued by the old version. To evaluate a proposed replacement, rebuild the upstream model from each round's eligible training data and generate baselines for the corresponding requests. The first procedure establishes what the old system did. The second estimates what the replacement might achieve under the same data conditions.

If an upstream model was fitted on a row's outcome, its fitted value for that row can have much smaller error than a prediction for a genuinely new request. For downstream training, use an independent reference, grouped out-of-fold predictions, or historical predictions generated in chronological order as the task requires. Apply the same isolation rules to tuning, calibration, and grouping (Wolpert, 1992, and Kaufman et al., 2012). For periodic upstream updates, freeze the update rule and determine in each period which requests can use the new version before and after outcomes are confirmed. See [Chapter IX, §5](../fitting/scores.md#5-use-upstream-model-outputs-as-downstream-features) for generating downstream inputs.

**Verify the scale of the correction.** When $b$ is known under prediction conditions, squared loss in the original units satisfies

$$
(y-b-\widehat e)^2=\big(y-(b+\widehat e)\big)^2.
$$

These expressions yield the same error for a given prediction. Fitting $y$ directly and fitting a correction before adding back $b$ may still yield different predictions because the function classes and penalties can differ. For a relative correction $e=(y-b)/b$ with $b>0$, the squared error on the original scale is $b^2(e-\widehat e)^2$. Weighting relative errors equally changes the relative weights of different baseline levels in the original units. For probabilities, quantiles, and constrained outputs, also check the corrected range, calibration, and constraints.

If the baseline is missing, setting it to zero and asking the correction model to provide the entire prediction requires separate justification. Prepare an alternative independent of that source. Before deployment, verify that the service supplying the baseline can still operate independently after the replacement. Check dependent caches and fallback procedures during timeouts, suspended updates, and withdrawal of the service.

### 8.5 Compare delivered results and define triggers for review

Check result keys, paired members, reference versions, and calculation states before comparing predictions. For the same requests, retain at least the original representation, the candidate representation, and the procedure ultimately used. Under [§3.3](search.md#33-separate-gains-from-new-data-and-explicit-computation-from-losses-due-to-replacement), record the effects of new data, explicit representation of relationships, and removal of original values separately. When several procedures are used, check errors, probability calibration, interval coverage, and actions under shared thresholds for each.

| Measure from [Chapter III, §3.3](../observations/fallback.md#33-measure-actual-coverage-under-time-and-capacity-constraints) | Population | Check for a derived feature |
|---|---|---|
| Feature family availability $C_G$ | All required outputs to which the family applies | Check that the required members can be paired and the reference is valid. Separate full and reduced availability. Report the availability of individual positions separately. |
| Label confirmation rate | All required outputs to which the target applies | Check confirmation by the label freeze for each combination. Separate pending, unavailable, and unresolved outcomes. |
| On-time automatic prediction rate | All prediction requests requiring a response | If a combination is unusable, count a qualifying automatic fallback delivered on time. Exclude referrals. |
| Request completion rate | All prediction requests requiring a response | Check whether the complete response met the deadline. Report authorized, timely referrals separately. |

Keep unanswered and late requests in their respective denominators. Mark a metric as inapplicable when its denominator is empty. Leave unverified metrics unknown.

By actual time period and source, track unmatched rates, time differences within pairs, reuse counts, fractions of denominators near their limits, reference ages and versions, proportions of unseen combinations, and clustering of gaps at critical positions. If a baseline shifts across the population, first compare the distributions of raw values and references separately, then examine deviations within the same entities. If errors for a combination change abruptly, hold inputs fixed and substitute the mapping, reference, or model version one at a time to locate the first discrepancy.

Review affected groups when wiring or roles change, a policy changes, a reference is rebased, an upstream model is replaced, or many new pairs appear together. If a critical condition cannot be established, suspend the affected calculation and keep the other verified inputs. Before restoring it, replay boundary examples and affected requests to verify version changes and fallback in both directions as applicable. See [Chapter XI, §§4–5](../computation/reuse.md#4-choose-what-to-precompute-cache-or-compute-on-demand) for implementation, caching, and recomputation.

### 8.6 Record the initial use of interactions and prior knowledge and check it against an example

Use one record for inputs with common roles and calculation rules. List exceptions separately by equipment model, source, or special operating condition. For every item, identify the person who confirmed it and the version of the evidence. The evaluation lead checks data isolation, comparison design, and acceptance conclusions. A modeling or quality specialist with those responsibilities may serve in that role.

| Record | Evidence to retain | Acceptance check | Suggested people to confirm |
|---|---|---|---|
| Task and relationship | Output scale, cases to distinguish or permit merging, and prior evidence or exploratory source | Provide two records with the same derived value and check whether the original values are still needed | Business, domain, and modeling specialists |
| Members and pairing | Required outputs and positions, roles, time differences, direction, reuse, and conflict rules | Verify membership from source records, shuffle rows, and insert misaligned, repeated, and late records | Domain and data specialists |
| References and fitting | Effective period, availability time, source version, updates, fitting eligibility, and authorization | Append future revisions and change outcomes that should be isolated. Verify that earlier inputs remain unchanged | Data and platform specialists, evaluation lead |
| Formulas and constraints | Units, origins, domains, order, error budgets, and hard constraints | Change units or one side, test endpoints and values outside the domain, and check final actions | Domain, modeling, and quality specialists |
| Interactions and sharing | Common support, independent entities, paths between members, and rules for rare and unseen pairs | Hold out whole pairs or batches, rebuild support records, and check unknown identities and prohibited pairs | Data and modeling specialists |
| Coverage and fallback | Requirements for full availability, thresholds for reduced use, alternative procedures, deadlines, and conditions for suspension | Recalculate by position, required output, and request. Simulate loss and recovery of the reference | Business, platform, and quality specialists |
| Cost and selection | Designs compared, predictive loss, dependencies actually added or removable, and resource budget | Compare quality and cost on the same roster. Check critical subgroups and requests in the tails | Modeling and platform specialists, evaluation lead |
| Adoption and review | Initial decision, unverified matters, monitoring, and conditions for changing versions | Locate the responsible people, versions, independent boundary examples, and review results | Business and domain specialists, evaluation lead |

#### Example record for pressure differences, margins, and relative loads across 32 sections

This simulated acceptance record concerns a daily prediction at 10:00 of whether equipment will need maintenance during the next shift. Each request has one required output with 32 fixed positions. The questions are whether to supply pressure differences alongside readings from both sides and, after introducing specifications, whether to add margins and ratios. The errors, times, and service thresholds below apply only to this calculation.

| Item | Confirmed rule or initial plan |
|---|---|
| Roles and scope | Look up records by equipment, configuration version, section number, sampling cycle, and side. For the fixed flow direction, use inlet $U$ and outlet $D$. Require synchronized readings in the same cycle and units. Check reverse flow separately |
| Cutoff and reference | Include eligible data available exactly at 10:00. For the current operating condition, select the specification both effective and available at 10:00. Effective periods include the start and exclude the end. Suspend calculations that depend on a specification while a conflict remains unresolved |
| Calculations and original values | Use pascals (Pa). For each section, compute $d=U-D$, $m=L-d$, and $q=d/L$. The specification here requires an exact positive upper limit $L$. Keep eligible original readings and states. Preserve negative differences and ratios above 1 |
| Full and reduced availability | Assess the family of 32 ratios separately. All 32 give full availability. Assume a procedure that recognizes missing positions and tolerates any one missing section. With fewer than 31 ratios, use a procedure independent of this family and retain other eligible results |
| Trial training and verification | Compare the original readings with the same readings plus pressure differences. Once eligible specifications are available, add limits and states first, then assess margins and ratios separately. Domain specialists verify direction and specifications, data specialists verify pairs, and modeling and platform specialists verify procedures and costs |

**Threshold for the ratio.** Each pressure reading has a hard absolute error bound of 5 Pa. Assume no additional synchronization error and temporarily ignore rounding. The error in a pressure difference is at most 10 Pa. For a maximum absolute error of 0.1 in the ratio, this worst-case bound requires $10\ \mathrm{Pa}/L\le0.1$, or $L\ge100\ \mathrm{Pa}$. Below that threshold, the rules still allow a difference and a margin when the specification is otherwise valid. If the outlet reading is 3 seconds early and the rate of change is bounded by 2 Pa per second over that interval, allow another 6 Pa for timing error. At the same tolerance, the threshold rises to 160 Pa.

**Check positions and requests.** There are 10,000 requests numbered 0 through 9,999 and sections numbered 0 through 31. Every position meets the requirements for all three calculations except as shown below. Request ranges include both endpoints. The four sets of exceptions concern different positions.

| Request numbers | Section | Exception | Positions affected | Results still available at that position |
|---|---:|---|---:|---|
| 0–299 | 0 | Outlet reading becomes available only at 10:00:05 | 300 | Inlet reading and states known at the cutoff |
| 200–399 | 1 | Outlet reading belongs to the previous sampling cycle | 200 | Inlet reading for the current cycle. The preceding cycle's reading is ineligible for pairing |
| 350–449 | 2 | Previous specification expired. The current specification becomes available only at 10:03 | 100 | Both original readings and the pressure difference |
| 440–479 | 3 | $L=40$ Pa and $d=30$ Pa | 40 | Pressure difference and a margin of 10 Pa. The ratio is arithmetically 0.75, but its error bound of 0.25 fails the requirement |

| Result | Unusable positions | Usable positions | Requests with at least one unusable section for this result |
|---|---:|---:|---:|
| Pressure difference | 500 | 319,500 | 400 |
| Margin | 600 | 319,400 | 450 |
| Relative load | 640 | 319,360 | 480 |

Position availability for ratios is $319{,}360/320{,}000=99.8\%$. Requests 200–299, 350–399, and 440–449 each lack two sections, for a total of $100+50+10=160$ requests. Another 320 requests each lack one section, leaving 9,520 complete requests. As a cross-check, $2\times160+320=640$ positions are missing.

Under the predefined threshold, full availability is 95.2%, reduced availability is 3.2%, and $C_G=(9{,}520+320)/10{,}000=98.4\%$. Of 480 affected requests, 160 require fallback. Determining whether fallback actually completed, whether it met the deadline, and whether labels could be confirmed requires service records and subsequent outcomes. The position counts alone cannot establish those facts.

**Independent boundary checks**

| Input to check | Expected result |
|---|---|
| Request 500, section 0, with $U=10{,}000$ Pa and $D=9{,}126$ Pa. The applicable limit of 1,000 Pa was available at 09:58. A retroactive correction to 900 Pa became available only at 10:04 | Use 1,000 Pa. Then $d=874$ Pa, $m=126$ Pa, and $q=0.874$. Using the correction prematurely would change the margin to 26 Pa while potentially leaving every batch availability count unchanged |
| Record the inlet as 10 kilopascals (kPa) or add 5,000 Pa to both readings, holding other conditions fixed | After unit conversion, the difference, margin, and ratio are unchanged. Raising only the inlet by 20 Pa should instead give 894 Pa, 106 Pa, and 0.894, respectively |
| With synchronized readings, try $L=0,99,100,101$ Pa in turn | Zero violates this specification. Keep the pressure difference. At 99 Pa the margin is available. At 100 and 101 Pa the ratio is also available. Equality qualifies |
| Sections 2 and 3 of request 440 | Both retain the pressure difference. Only section 3 has a margin. Neither ratio is usable. The other 30 sections remain intact, and the request follows the fallback rule |

**Initial decision.** Retain both original readings and first test adding 32 pressure differences. Evaluate dependence on the specification separately. Keeping all three groups in dense form adds 96 columns. At 4 bytes per value, 10,000 rows require 3,840,000 bytes (3.84 megabytes), excluding states, lookups, and temporary copies. Dropping only the ratios leaves the specification necessary for margins. Recheck pairing, error thresholds, and the distribution of requests across procedures after changes in wiring, synchronization precision, specifications, or the number of missing sections allowed. This example establishes the calculations and coverage definitions. Adoption of any group still depends on subsequent predictive comparisons and measured service costs.

## References

### Interactions, identifiability, and selection

- Abowd, J. M., Creecy, R. H., & Kramarz, F. (2002). [Computing Person and Firm Effects Using Linked Longitudinal Employer-Employee Data](https://www2.census.gov/ces/tp/tp-2002-06.pdf). United States Census Bureau, Technical Paper TP-2002-06.
- Bien, J., Taylor, J., & Tibshirani, R. (2013). [A Lasso for Hierarchical Interactions](https://doi.org/10.1214/13-AOS1096). *The Annals of Statistics*, 41(3), 1111–1141.
- Cawley, G. C., & Talbot, N. L. C. (2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html). *Journal of Machine Learning Research*, 11(70), 2079–2107.
- Hainmueller, J., Mummolo, J., & Xu, Y. (2019). [How Much Should We Trust Estimates from Multiplicative Interaction Models? Simple Tools to Improve Empirical Practice](https://doi.org/10.1017/pan.2018.46). *Political Analysis*, 27(2), 163–192.
- Lengerich, B. et al. (2020). [Purifying Interaction Effects with the Functional ANOVA: An Efficient Algorithm for Recovering Identifiable Additive Models](https://proceedings.mlr.press/v108/lengerich20a.html). *Proceedings of the International Conference on Artificial Intelligence and Statistics*, Proceedings of Machine Learning Research, 108, 2402–2412.
- Lou, Y. et al. (2013). [Accurate Intelligible Models with Pairwise Interactions](https://doi.org/10.1145/2487575.2487579). *Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 623–631.
- Martini, J. W. R. et al. (2019). [Lost in Translation: On the Problem of Data Coding in Penalized Whole Genome Regression with Interactions](https://doi.org/10.1534/g3.118.200961). *G3: Genes, Genomes, Genetics*, 9(4), 1117–1129.
- Norton, E. C., Wang, H., & Ai, C. (2004). [Computing Interaction Effects and Standard Errors in Logit and Probit Models](https://doi.org/10.1177/1536867X0400400206). *The Stata Journal*, 4(2), 154–167.

### Domain knowledge, combined representations, and computational checks

- Bakarji, J. et al. (2022). [Dimensionally Consistent Learning with Buckingham Pi](https://doi.org/10.1038/s43588-022-00355-5). *Nature Computational Science*, 2(12), 834–844.
- Joint Committee for Guides in Metrology (JCGM). (2012). [Evaluation of Measurement Data — The Role of Measurement Uncertainty in Conformity Assessment](https://www.bipm.org/documents/20126/2071204/JCGM_106_2012_E.pdf). JCGM 106:2012, §§8–9.
- Kronmal, R. A. (1993). [Spurious Correlation and the Fallacy of the Ratio Standard Revisited](https://doi.org/10.2307/2983064). *Journal of the Royal Statistical Society Series A: Statistics in Society*, 156(3), 379–392.
- Murphy, C. et al. (2008). [Properties of Machine Learning Applications for Use in Metamorphic Testing](https://www.cs.columbia.edu/wp-content/uploads/sites/7/2016/08/Murphy-SEKE2008.pdf). *Proceedings of the International Conference on Software Engineering and Knowledge Engineering*, 867–872.
- National Institute of Standards and Technology. [The International System of Units (SI), Section 2](https://www.nist.gov/pml/special-publication-330/sp-330-section-2). Special Publication 330.
- Taylor, B. N., & Kuyatt, C. E. (1994). *Guidelines for Evaluating and Expressing the Uncertainty of NIST Measurement Results*. NIST Technical Note 1297. [Appendix A. Law of Propagation of Uncertainty](https://www.nist.gov/pml/nist-technical-note-1297/nist-tn-1297-appendix-law-propagation-uncertainty).
- Prokhorenkova, L. et al. (2018). [CatBoost: Unbiased Boosting with Categorical Features](https://papers.nips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf). *Advances in Neural Information Processing Systems*, 31, 6638–6648.
- Rendle, S. (2010). [Factorization Machines](https://doi.org/10.1109/ICDM.2010.127). *Proceedings of the 10th IEEE International Conference on Data Mining*, 995–1000.
- von Rueden, L. et al. (2023). [Informed Machine Learning — A Taxonomy and Survey of Integrating Prior Knowledge into Learning Systems](https://doi.org/10.1109/TKDE.2021.3079836). *IEEE Transactions on Knowledge and Data Engineering*, 35(1), 614–633.
- Wang, R. et al. (2021). [DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems](https://doi.org/10.1145/3442381.3450078). *Proceedings of the Web Conference 2021*, 1785–1797.
- Zaheer, M. et al. (2017). [Deep Sets](https://proceedings.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html). *Advances in Neural Information Processing Systems*, 30, 3391–3401.
- Zhang, T. et al. (2023). [OpenFE: Automated Feature Generation with Expert-level Performance](https://proceedings.mlr.press/v202/zhang23ay.html). *Proceedings of the International Conference on Machine Learning*, Proceedings of Machine Learning Research, 202, 41880–41901.

### Forecast correction, data isolation, and model combination

- Hieta, L., & Partio, M. (2025). [Operational Machine Learning Post-Processing of Short-Range Temperature, Humidity, Wind Speed and Gust Forecasts](https://doi.org/10.1002/met.70074). *Meteorological Applications*, 32(4), e70074.
- Jobst, D., Möller, A., & Groß, J. (2024). [Time-Series-Based Ensemble Model Output Statistics for Temperature Forecasts Postprocessing](https://doi.org/10.1002/qj.4844). *Quarterly Journal of the Royal Meteorological Society*, 150(765), 4838–4855.
- Kaufman, S. et al. (2012). [Leakage in Data Mining: Formulation, Detection, and Avoidance](https://doi.org/10.1145/2382577.2382579). *ACM Transactions on Knowledge Discovery from Data*, 6(4), 15:1–15:21.
- Wolpert, D. H. (1992). [Stacked Generalization](https://doi.org/10.1016/S0893-6080(05)80023-1). *Neural Networks*, 5(2), 241–259.
