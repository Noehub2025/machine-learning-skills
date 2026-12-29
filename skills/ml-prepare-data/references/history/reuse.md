# Check historical computations and delivery

Chapter VI · [§§1–2](cutoffs.md) · [§§3–4](windows.md) · [§5](time-scales.md) · [§6](gaps.md) · §7 · [Sources](#references)

## 7. Verify that historical features can be reused, reconstructed, and delivered

### 7.1 Assess reuse, merging, and retraction separately

Identify what will be reused. It could be available versions, ordered members, summaries of time slices, or final inputs. Even with the same entity and cutoff, two result keys may require different results because of triggering events, permissions, target cycles, episode definitions, or weights. Share a result only when all conditions that determine it agree.

**Choose what to retain for each time slice.** Reuse whole, disjoint slices when their summaries suffice to compute the combined result. Keep enough detail to handle windows that cut through a slice. A summary that supports merging may still be insufficient when an observation expires or changes (Li et al., 2005, Traub et al., 2021).

| Quantity | What each slice must preserve | Check when combining slices |
|---|---|---|
| Count, sum or mean over records | Eligible count, sum and valid denominator | Weight slice means by their denominators. |
| Time mean or cumulative exposure | Disjoint valid intervals, integral and valid duration | Check gaps, duplicate coverage and intervals crossing a boundary. |
| Minimum, maximum and location | Extremes, corresponding members and tie rules | Resolve ties consistently across slices. |
| Exponentially decayed sum or mean | Reference time, weighted sum, weight sum, half-life and clock | Decay to a common time. For hard cutoffs or retractions, retain access to individual contributions. |
| Exact distinct count | Identities of the members in each slice | Take the union so that members in several slices count once. |
| Quantile | Records sufficient to recover order or frequencies over a finite domain | Slice quantiles alone generally cannot recover a full-window quantile. Use a common definition. |
| Transitions, paths and runs | Internal statistics, first and last positions, continuity conditions and boundary segments | Preserve enough context for patterns spanning slices. An insertion replaces an old adjacency with two new ones. |

When records expire or change, use [Chapter XI, §§5.2–5.3](../computation/reuse.md#52-identify-affected-requests-from-window-boundaries) to identify the affected windows and decide whether the retained state permits a correction or requires reconstruction.

Consider the longest continuous abnormal run. For two adjacent nonempty slices, let $M_i$ be the longest abnormal duration within slice $i$, $L_i,R_i$ the continuous abnormal durations extending inward from its left and right ends, and $F_i$ an indicator that the entire slice is continuously abnormal. If durations add, states within slices are confirmed, and continuity across the boundary is permitted, the merged result is

$$
M_{12}=\max(M_1,M_2,R_1+L_2).
$$

Update the two outer runs as well. If the first slice is entirely abnormal, the merged initial run has duration $L_1+L_2$. Otherwise it retains $L_1$. If the second slice is entirely abnormal, the final run has duration $R_1+R_2$. Otherwise it retains $R_2$. The merged indicator is true exactly when both $F_1$ and $F_2$ hold.

At a reset boundary, take the larger within-slice maximum, retain $L_1,R_2$ at the two ends, and set the indicator of continuous abnormality throughout to false. For an unverified gap, compute bounds as in [§6.2](gaps.md#62-use-all-compatible-histories-to-distinguish-exact-values-bounds-and-unresolved-cases). Touching timestamps alone cannot establish continuity of the underlying process. Test three adjacent slices by merging the first two first and then by merging the last two first. All four final quantities must agree with reconstruction from individual records in both cases.

If full replacements of one record arrive in different batches, resolve versions before merging or identify the exact old contribution to retract. Retracting a state change can extend the validity of the preceding state. Subtracting only the integral of the retracted interval leaves an artificial gap. Reconstruct adjacency, expiry, and coverage conditions and recompute every intersecting interval. For a long-running recurrence, identify the trustworthy state from which to resume.

**Check numerical error when retracting decayed contributions.** Convert both the current state and the item being retracted to a common reference time. For the weighted mean in [§5.2](time-scales.md#52-decide-whether-to-normalize-according-to-how-effects-accumulate), subtract the item's current $w_i x_i$ from the numerator and $w_i$ from the denominator. Repeated decay and subtraction can leave a remainder dominated by rounding error. Investigate duplicate retractions, clocks, underflow, and precision if a sum of nonnegative weights turns negative, a denominator becomes zero despite remaining positive-weight members, or a discrepancy with reconstruction exceeds tolerance. Clipping negative values to zero leaves the cause unresolved. Recompute from slice details according to the update count or error budget and save a corrected checkpoint. Saving the current state alone also preserves its accumulated error.

### 7.2 Test time boundaries separately from statistical approximation

Establish whether approximation is permitted. Contractual windows, exact thresholds, or mandatory exclusion of the triggering event may prohibit changes in membership. Where approximation is permitted, measure the effect of membership changes separately from statistical error for the same members.

For the three-hour window $[09{:}17,12{:}17)$, reuse two complete hours from 10:00 to 12:00 and obtain the first 43 minutes and last 17 minutes from detailed records at the edges. This can give an exact result if versions, members, valid intervals, and merge rules are correct. Taking $[09{:}00,12{:}00)$ instead adds 17 minutes at the start and loses the latest 17 minutes. Equal durations need not have equal activity or states.

Fix the prediction roster, input cutoff, source versions, statistical definition, and numerical precision. Vary the update method, time boundaries, and statistical method in turn. Check numerical outputs in the order below. Compare status, direction, and the presence of each output separately.

| Result | How to compute it | What comparison with the previous step tests |
|---|---|---|
| $z_0$ | Independently reconstruct the specified window from details available by the cutoff. | Establish the reference after checking details against source records. |
| $z_1$ | Update incrementally in actual arrival order using the same exact window and exact statistic. | Handling of late arrivals, departures, revisions across slices, resets, and recovery |
| $z_2$ | Use the intended deployment boundaries, still computing the exact statistic from detailed records. | Effect of changing boundaries once $z_1$ agrees with $z_0$ |
| $z_3$ | Apply the proposed approximate statistic to the same members and weights as $z_2$. | Error from statistical approximation and merging |

If $z_1$ differs from $z_0$, locate the implementation discrepancy first. Keep it separate from permitted approximation error. For comparable numerical values, $z_3-z_0$ equals the sum of the three successive differences. Component errors may cancel, so inspect each component as well as the final result. If a window change also affects availability, record outputs gained or lost before comparing values for outputs shared by both methods.

Compact summaries for distinct counts and quantiles can reduce storage. Merging generally requires compatible parameters and rules. A merged summary alone usually cannot support removal of an arbitrary member (Flajolet et al., 2007, Karnin et al., 2016). To support deletion, retain the relevant slices and merge again or reconstruct the necessary local details. If individual transactions must be excluded, verify that exclusion precedes irreversible aggregation.

**Set error limits according to the intended use.** Check quantile rank error and numerical error in the original units separately. Large gaps between adjacent tail values can turn a small rank error into a threshold crossing. With ties, use cumulative weights strictly below and at or below the value to bound its rank. A probability guarantee for a single query cannot automatically be applied to a whole batch. Record the conditions of the guarantee, frequency of violations, and the number and consequences of requests whose actions changed in each direction across the threshold.

### 7.3 Compare the actual benefits and costs of initial designs

Separate a set of historical inputs into parts that can be changed independently. Identify the decision this comparison should inform. One or two of the following comparisons usually suffice for the first iteration.

| Main question | Suggested comparison | Conditions to hold fixed or report separately |
|---|---|---|
| Does earlier history still help? | Current value and age, with and without an earlier stretch of history | Other inputs, input cutoff, quality of the latest measurement, and scope of required outputs |
| Does improvement come from duration or order? | Counts and totals, with and without duration, transitions, or positions | Same members, valid duration, and common support. Check paired histories first. |
| Can a long sequence replace summaries? | Summaries, a sequence with timing, and both together | Historical span, truncation losses, modeling budget, and handling of requests with short histories |
| Can simpler updates reduce costs? | Reconstruction from specified details versus slice reuse or permitted approximation | Same arrival sequence, revision load, peak resource use, and changes in the processing path |
| Does allowing partial histories help? | Strict completeness versus a verified specification for reduced inputs | Same roster. Assess outputs common to both, additional coverage, and fallback results separately. |

Estimate the volume of source records read, state retained per active entity, detail required at window edges, work per update, scope affected by revisions, reconstruction time, and model input width separately. Measure end-to-end latency at realistic concurrency, especially for high-frequency entities, bursts of late reports, and source recovery. Removing a seven-day summary while retaining 28 daily values usually leaves the need to read or store 28 days of history intact. Count savings only when the underlying dependency is removed.

For eviction based on inactivity, separately measure read volume, recovery latency, timeout frequency, and load on fallback paths when many long-inactive entities return together. Compare continuous retention, on-demand recovery, and explicit use of reduced inputs on the same arrivals and deadlines. Report both the reduction in resident storage and the additional recovery cost.

Check fixed rules by version. Choose data-dependent window widths, half-lives, segmentation thresholds, reference groups, and coverage thresholds using only eligible fitting data for each round. Exclude data held out for evaluation from these choices. If many windows and groups were tried, record the search range and recheck on independent periods and entities. See Chapter X, §§[4](../selection/value.md#4-compare-substitutes-and-complementary-inputs-jointly), [5](../selection/compression.md#5-choose-the-representation-and-its-capacity-by-task-loss) for candidate combinations and compression and [Chapter XI, §5](../computation/reuse.md#5-trace-changes-to-affected-outputs-and-choose-how-to-recompute-them) for incremental maintenance and reconstruction.

### 7.4 Verify each result key and specify when to reassess the design

For each key, compare entity, target, member identities and versions, order, status, coverage, numerical values, and final processing path. Retain at least one set of inputs that can be recomputed independently from source records. Using the same position table to generate final values and explain expected values can hide incorrect and missing matches alike.

| Test change | Expected result |
|---|---|
| Fix an earlier request and add records, corrections, and coverage evidence first available after its cutoff. | Earlier inputs, state, and the path selected at the time stay fixed. Later requests can use the new evidence. |
| Fix source versions and move window boundaries. | Both endpoints, carryover, outgoing events, and valid duration follow their definitions. |
| Reorder stored rows or change the partitioning. | With operational order, tie rules, and membership unchanged, status and outputs agree for each key. |
| Insert a late record between existing records or retract a change. | Reassess only affected adjacencies, boundaries, integrals, and subsequent state. Preserve replay at the earlier cutoff. |
| Add an interval without records. | Measurement age increases with the clock. A normalized exponentially decayed mean stays fixed for unchanged members, and accumulated contributions decay as specified. |
| Change collection frequency, insert a retransmission, or interrupt one channel. | New observations remain distinct from copies. Repeat confirmations of one interval add no extra time to state quantities. |
| Truncate the history before the first input or reset partway through. | No final value from another entity or the preceding episode carries over without authorization. Distinguish true zero initialization, insufficient warm-up, and pending confirmation. |
| Independently move the end of cohort observation and outcome availability to before, exactly at, and after the cutoff. | Check completion of observation and availability of the full cohort separately. Confirmation for a subset cannot qualify the whole cohort early. |
| An entity returns before, exactly at, and after state expiry with earlier contributions still in the window. | Read or rebuild according to refresh and expiry rules. If recovery misses the deadline, follow the specified path and preserve the distinction between expiry and zero history. |
| Change padding length or direction, then separately change later measurements. | Padding leaves the meaning of valid positions unchanged. Later measurements leave earlier stepwise outputs unchanged. |
| Add targets or reissue a forecast. | Targets in the original issue share the specified cutoff. A new issue receives separate keys, preserving earlier inputs. |

Apply the counting rules in [Chapter III, §§3.3–3.4](../observations/fallback.md#33-measure-actual-coverage-under-time-and-capacity-constraints) to the same service population. Mark a metric inapplicable when its denominator is empty. Keep cases on the relevant rosters even when predictions are missing, requests time out, history is insufficient, or labels are immature.

| Measure | Population | Check for historical features |
|---|---|---|
| Feature family availability $C_G$ | All required outputs in the set $K$ to which family $G$ applies | At each cutoff, distinguish full history under the specification ($N_F$), usable reduced history ($N_D$), and failure to meet the minimum. A replacement family cannot supply coverage for $G$. |
| Label confirmation rate | All required outputs to which the target applies | Check label status at the freeze for each forecast horizon. Separate immature, unavailable, and unresolved outcomes. |
| On-time automatic prediction rate | All prediction requests requiring a response | Check whether rebuilding history or using an eligible automatic fallback produced the required predictions on time. Exclude referrals. |
| Request completion rate | All prediction requests requiring a response | Check delivery of all required horizons. Count timely referrals only when the task permits them. |

When all statuses are verified and $K$ is nonempty, $C_G=(N_F+N_D)/\lvert K\rvert$. If $N_A$ outputs are confirmed usable and historical replay is unverifiable for another $U$, then $N_A/\lvert K\rvert\le C_G\le(N_A+U)/\lvert K\rvert$. This range concerns availability across outputs. Time coverage within a window is a different quantity. For requests with multiple outputs, check delivery requirements for the entire request. The fraction of outputs completed need not equal the request completion rate.

By source, time in service, activity intensity, and forecast horizon, monitor measurement age, trailing gaps, visible historical span, fraction truncated, revision and retraction volumes, confirmation lag, state expiry and recovery rates, and the share taking each path. When delays, sampling policies, local calendars or time zones, upstream models, state definitions, or retention policies change, identify affected entities and periods. If minimum conditions fail, switch to a verified path and rerun the relevant boundary checks before restoring the original one.

### 7.5 Record and verify the initial historical features

Inputs with common time rules can share one record. List exceptions by channel or configuration. The evaluation lead reviews data isolation, the basis of comparisons, and acceptance findings. A modeling or quality specialist with the relevant responsibilities can fill this role. For each item, record the actual reviewer, evidence version, and conditions yet to be verified.

| Item | Evidence to retain | Acceptance check | Suggested reviewers |
|---|---|---|---|
| Target and history | Result key, target period, histories to distinguish, and expected mechanism of persistence | Choose two histories with matching simple summaries and check that the required distinction survives. | Operations, domain, modeling |
| Records and versions | Source, point of availability, revisions, retractions, attribution, permissions, maturation period, and interventions | Check exposure and confirmation eligibility by policy version. Recheck an earlier cutoff after adding late arrivals. | Operations, data, platform |
| Episodes and clocks | Entity, episode start, resets, pauses, ties, and treatment of the current event | Swap simultaneous rows and insert records across episodes. Check order and boundaries. | Domain, data |
| Windows and representation | Anchor, endpoints, cycles, lags, sequence alignment, weights, and valid denominators | Check carryover, first and last positions, staggered sampling, and short and long sequences. | Domain, modeling |
| Preprocessing and fitting | Warm-up, initial state of recurrences, basis for interpolation, normalization scope, and fitting data | Delete future records or change isolated labels and verify that original inputs remain unchanged. Shorten available history separately and check the specified warm-up and fallback behavior. | Data, modeling, evaluation lead |
| Coverage and fallback | Full specification, minimum conditions for reduced inputs, bounds, failure states, alternative sources, and deadlines | Disconnect one source. Check the window, required output, and request separately. | Operations, quality, platform |
| Cost and consistency | Reference from detailed records, time slices, retraction scope, expiry rules, and error and resource budgets | Compare reconstruction with incremental updates. Measure peak load, late reporting, suspended updates, and recovery. | Platform, modeling |
| Adoption and reassessment | Predictive comparisons, four metrics, unverified issues, changes to monitor, and conditions for withdrawal | Check which distinctions and dependencies were actually retained. Replay critical paths. | Operations, modeling, evaluation lead |

#### Example record for transaction revisions, moving windows, and partial histories

The following acceptance data are simulated. Each terminal requires a forecast every 5 minutes of the total transaction amount over the next half hour. Each terminal at each cutoff gives one request with one required output. Begin by checking the historical transaction inputs. Amounts are in yuan. All times are local on the same day, with no clock change.

| Item | Rule for this example |
|---|---|
| Result and windows | The result key contains terminal, forecast issue, and target interval. At cutoff $c$, history covers $[c-30\text{ minutes},c)$ and the target covers $[c,c+30\text{ minutes})$. A clock triggers the request, so there is no triggering transaction to exclude. |
| Versions | Include versions available exactly at the cutoff. For each stable transaction identifier, select the full replacement with the highest authoritative revision number. Apply retractions before assigning records to windows by occurrence time. |
| Distinctions to preserve | Observed amount, observed count, time since the latest observed transaction within the window, and coverage status. Leave the interval missing for an empty observed window. Distinguish confirmed absence of transactions from unresolved absence. |
| Applicability and reduced inputs | Every terminal is in service throughout the window. Independent reconciliation establishing completeness for the full window qualifies the full inputs. A verified reduced specification is permitted here when at least 20 consecutive minutes from the start are complete, reports for the tail remain pending, and detailed versions can be retrieved. Otherwise use a fallback independent of this feature family. |
| Limits | The 20-minute rule applies only to this example. For reduced inputs, retain observed quantities, the reconciled range, and pending status. The amount seen so far may differ from the final total for the window. |

**Reconstruct Terminal 1 from original versions.** The simulation contains no transactions beyond those listed. Completeness requires independent reconciliation available by the cutoff and covering the original transactions in the period as well as transfers in, transfers out, and retractions affecting attribution. The last detail record's time cannot establish the reconciliation range.

| Transaction | Revision | Occurrence | First available | Fact in this version |
|---|---:|---|---|---|
| A | 1 | 09:40 | 09:41 | 40 yuan |
| B | 1 | 09:55 | 09:56 | 70 yuan |
| B | 2 | 09:20 | 09:58 | Corrected occurrence time, amount still 70 yuan |
| C | 1 | 09:47 | 09:48 | 30 yuan |
| C | 2 | Unspecified | 09:59 | Retract C |
| D | 1 | 09:50 | 10:03 | 50 yuan |

At 10:00, the correction has moved B outside the window, C has been retracted, and D is unavailable. Only A contributes. Filtering by occurrence time first would remove B's correction and C's retraction while retaining their original versions, giving an incorrect $40+70+30=140$ yuan. Partitioning by arrival time and adding earlier contributions across slices without retractions can produce the same error.

**Advance the input cutoff and the window separately.** At 10:00, reconciliation establishes completeness only for $[09{:}30,09{:}50)$. By 10:05 it covers $[09{:}30,10{:}05)$. All three comparisons use the same source records. The final column measures age from the occurrence of the most recent observed transaction in the window to the window's right endpoint.

| Purpose | Input cutoff | Window | Eligible members | Observed amount and count | Age of latest observed transaction |
|---|---|---|---|---|---|
| Replay the original request unchanged | 10:00 | $[09{:}30,10{:}00)$ | A | 40 yuan, 1 transaction | 20 minutes |
| Advance only the cutoff to diagnose late reporting | 10:05 | $[09{:}30,10{:}00)$ | A, D | 90 yuan, 2 transactions | 10 minutes |
| New request with the window advanced as well | 10:05 | $[09{:}35,10{:}05)$ | A, D | 90 yuan, 2 transactions | 15 minutes |

In the first row, the latest observed transaction is 20 minutes old. Reconciliation confirms A, but later transactions may still appear in the tail, so the actual age is at most 20 minutes. The second row diagnoses late reporting only. It measures 10 minutes back to D from the old endpoint of 10:00 and leaves the first row unchanged. The third row measures 15 minutes back to the same transaction D from 10:05.

**Check the entire prediction roster.** Add Terminals 2 and 3 at both cutoffs. For Terminal 2, both full windows are reconciled with no transactions. For Terminal 3, the source of detailed records is unavailable at 10:00. By 10:05 it is available, but only the first 20 minutes of the new window are confirmed complete and no transaction has been observed. Assume both the full and reduced specifications can be executed as defined.

| Terminal | 10:00 | 10:05 |
|---|---|---|
| 1 | Reduced. Observed 40 yuan, reports pending for the tail. | Full. 90 yuan, 2 transactions. |
| 2 | Full. Confirmed 0 yuan, 0 transactions. | Full. Confirmed 0 yuan, 0 transactions. |
| 3 | Unavailable. Source inaccessible, observed count unknown. | Reduced. No visible transactions so far. Zero for the full window remains unconfirmed. |

Of six outputs, three have full inputs, two have reduced inputs, and one lacks usable inputs from this family. Thus $C_G=(3+2)/6=5/6$. Requiring complete windows with the same source records would lower $C_G$ to $3/6$. The zero counts for Terminal 2 cannot establish that it has never handled a transaction. Even if Terminal 3 delivers an observed count of 0 at 10:05, it must retain the unconfirmed status of the tail.

The example supplies no subsequent outcomes, response latency, or record of fallback execution. The label confirmation rate, on-time automatic prediction rate, and request completion rate remain unverified. None can be inferred from $5/6$.

**Boundary checks.** Begin each change below from the original records and hold other conditions fixed.

| Change | Expected result |
|---|---|
| Add a 6-yuan transaction for Terminal 1 occurring at 09:30 and available at 09:31. | The original request has 46 yuan and 2 transactions. Advancing only the cutoff gives 96 yuan in the old window. The new window excludes the 6 yuan and retains 90 yuan. |
| Add a 7-yuan transaction for Terminal 1 occurring and available at 10:00. | Both evaluations of the old window exclude it. The new request has 97 yuan and 3 transactions. The latest observed transaction is 5 minutes old. |
| Change D's first availability to 10:00 without changing reconciliation coverage. | The original request sees 90 yuan and 2 transactions. The latest observed transaction is 10 minutes old. The tail remains unconfirmed, so the reduced specification still applies. |
| Delay availability of C's retraction to 10:01 and shorten reconciliation coverage at 10:00 to $[09{:}30,09{:}47)$. | At the old cutoff, A and C contribute 70 yuan across 2 transactions. The latest observed transaction is 13 minutes old. Only 17 minutes are complete, so the fallback applies. The new request excludes C and retains 90 yuan. |

**Initial decision.** Deliver the reconstruction from individual records and the partial input states defined above. The data team verifies transaction identifiers, versions, and reconciliation scope. The modeling team checks whether amount, count, and age each add distinctions. The platform team verifies retractions across five-minute slices and measures reconstruction time. Add longer windows or transaction order only if they distinguish histories the present representation conflates and meet coverage, quality, and cost requirements. Repeat acceptance checks when revision rules, settlement delays, terminal connections, or service deadlines change.

## References

### Timing, order, and multistep forecasting

- Akidau, T. et al. (2015). [The Dataflow Model: A Practical Approach to Balancing Correctness, Latency, and Cost in Massive-Scale, Unbounded, Out-of-Order Data Processing](https://doi.org/10.14778/2824032.2824076). *Proceedings of the VLDB Endowment*, 8(12), 1792–1803.
- Akidau, T. et al. (2021). [Watermarks in Stream Processing Systems: Semantics and Comparative Analysis of Apache Flink and Google Cloud Dataflow](https://doi.org/10.14778/3476311.3476389). *Proceedings of the VLDB Endowment*, 14(12), 3135–3147.
- Ben Taieb, S., & Hyndman, R. J. (2014). [Boosting Multi-Step Autoregressive Forecasts](https://proceedings.mlr.press/v32/taieb14.html). *ICML*, PMLR 32(1), 109–117.
- De Livera, A. M., Hyndman, R. J., & Snyder, R. D. (2011). [Forecasting Time Series With Complex Seasonal Patterns Using Exponential Smoothing](https://doi.org/10.1198/jasa.2011.tm09771). *Journal of the American Statistical Association*, 106(496), 1513–1527.
- Hewamalage, H., Ackermann, K., & Bergmeir, C. (2023). [Forecast Evaluation for Data Scientists: Common Pitfalls and Best Practices](https://doi.org/10.1007/s10618-022-00894-5). *Data Mining and Knowledge Discovery*, 37(2), 788–832.
- Hieta, L., & Partio, M. (2025). [Operational Machine Learning Post-Processing of Short-Range Temperature, Humidity, Wind Speed and Gust Forecasts](https://doi.org/10.1002/met.70074). *Meteorological Applications*, 32(4), e70074.
- Internet Assigned Numbers Authority. [Time Zone Database](https://www.iana.org/time-zones). Time zone rules and historical versions.
- Lim, B. et al. (2021). [Temporal Fusion Transformers for Interpretable Multi-Horizon Time Series Forecasting](https://doi.org/10.1016/j.ijforecast.2021.03.012). *International Journal of Forecasting*, 37(4), 1748–1764.
- van der Aalst, W. M. P., & Santos, L. (2021). [May I Take Your Order? On the Interplay Between Time and Order in Process Mining](https://arxiv.org/abs/2107.03937). arXiv:2107.03937 (preprint).

### Historical representations, observation processes, and incomplete data

- Chapelle, O. (2014). [Modeling Delayed Feedback in Display Advertising](https://doi.org/10.1145/2623330.2623634). *KDD*, 1097–1105.
- Che, Z. et al. (2018). [Recurrent Neural Networks for Multivariate Time Series with Missing Values](https://doi.org/10.1038/s41598-018-24271-9). *Scientific Reports*, 8(1), 6085.
- Kim, T. et al. (2022). [Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift](https://openreview.net/pdf?id=cGDAkQo1C0p). *ICLR*.
- Lin, H., Scharfstein, D. O., & Rosenheck, R. A. (2004). [Analysis of Longitudinal Data with Irregular, Outcome-Dependent Follow-up](https://doi.org/10.1111/j.1467-9868.2004.b5543.x). *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 66(3), 791–813.
- Morrill, J. et al. (2021). [Neural Controlled Differential Equations for Online Prediction Tasks](https://arxiv.org/abs/2106.11028). arXiv:2106.11028 (preprint).
- Perdomo, J. et al. (2020). [Performative Prediction](https://proceedings.mlr.press/v119/perdomo20a.html). *ICML*, PMLR 119, 7599–7609.
- Pesaran, M. H., & Timmermann, A. (2005). [Small Sample Properties of Forecasts from Autoregressive Models under Structural Breaks](https://doi.org/10.1016/j.jeconom.2004.09.007). *Journal of Econometrics*, 129(1–2), 183–217.
- Shalizi, C. R., & Crutchfield, J. P. (2001). [Computational Mechanics: Pattern and Prediction, Structure and Simplicity](https://bactra.org/research/cmppss.pdf). *Journal of Statistical Physics*, 104(3–4), 817–879.
- Sisk, R. et al. (2021). [Informative Presence and Observation in Routine Health Data: A Review of Methodology for Clinical Risk Prediction](https://doi.org/10.1093/jamia/ocaa242). *Journal of the American Medical Informatics Association*, 28(1), 155–166.
- Teinemaa, I. et al. (2019). [Outcome-Oriented Predictive Process Monitoring: Review and Benchmark](https://doi.org/10.1145/3301300). *ACM Transactions on Knowledge Discovery from Data*, 13(2), 17:1–17:57.
- Titman, A. C., & Sharples, L. D. (2010). [Semi-Markov Models with Phase-Type Sojourn Distributions](https://doi.org/10.1111/j.1541-0420.2009.01339.x). *Biometrics*, 66(3), 742–752.

### Temporal aggregation, reuse, and error

- Flajolet, P. et al. (2007). [HyperLogLog: The Analysis of a Near-Optimal Cardinality Estimation Algorithm](https://doi.org/10.46298/dmtcs.3545). *Discrete Mathematics & Theoretical Computer Science Proceedings*, AH, 127–146.
- Harris, F. J. (1978). [On the Use of Windows for Harmonic Analysis with the Discrete Fourier Transform](https://doi.org/10.1109/PROC.1978.10837). *Proceedings of the IEEE*, 66(1), 51–83.
- Hueske, F., & Zagrebin, A. (2019). [State TTL in Flink 1.8.0: How to Automatically Cleanup Application State in Apache Flink](https://flink.apache.org/2019/05/17/state-ttl-in-flink-1.8.0-how-to-automatically-cleanup-application-state-in-apache-flink/). *Apache Flink*.
- Karnin, Z., Lang, K., & Liberty, E. (2016). [Optimal Quantile Approximation in Streams](https://doi.org/10.1109/FOCS.2016.17). *FOCS*, 71–78.
- Li, J. et al. (2005). [No Pane, No Gain: Efficient Evaluation of Sliding-Window Aggregates over Data Streams](https://doi.org/10.1145/1058150.1058158). *ACM SIGMOD Record*, 34(1), 39–44.
- OpenTelemetry. [Metrics Data Model](https://opentelemetry.io/docs/specs/otel/metrics/data-model/). See “Temporality” and “Resets and Gaps.”
- Traub, J. et al. (2021). [Scotty: General and Efficient Open-Source Window Aggregation for Stream Processing Systems](https://doi.org/10.1145/3433675). *ACM Transactions on Database Systems*, 46(1), 1:1–1:46.
