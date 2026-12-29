# Interpret missing observations and collection decisions

Chapter III · [§§1–2](quality.md) · [§3](fallback.md) · §4 · [§§5–6](measurements.md) · [§7](bounds.md) · [§8](imputation.md) · [Sources](imputation.md#references)

## 4. Distinguish missing values, inapplicability, and unresolved states

### 4.1 Verify blanks, zeros, and special codes against source records

For batch anomalies found in [§1.2](quality.md#12-check-both-source-records-and-derived-results), obtain source records from the affected group and a contemporaneous reference group. Compare successive stages of collection, publication, export, reading, linking, and feature computation to find **where a distinction in the original record disappeared**. Inspect common values and sample rare codes, newly appearing endpoints, and long constant runs. Check each version separately when records span versions.

| Finding | Possible explanations to distinguish | Check first |
|---|---|---|
| Many zeros | Measured zero, confirmed absence of events, inactive function, zero written on timeout, or display rounding | Device status, scope of counting, original precision, and transmission logs |
| Repeated very large or small integers | Valid readings, instrument limits, special codes, or truncated digits | Units, raw messages, accompanying states, and field dictionary |
| Dates concentrated on one day | Actual dates, export default, or open endpoint for an ongoing process | Original dates, process state, and version conventions |
| Several fields blank together | Process never entered, no authorization, source item missing, or parsing failure | Prerequisites, collection roster, delivery and reading logs |
| Consecutive identical numbers | Genuine stability, limited resolution, reuse of old values, or stalled updates | Timestamps, update sequence numbers, resolution, and independent channels |
| Values present in every batch but an abrupt shift in the minimum | New method version, changed reporting limit or substitution rule, or change in case mix | Source records from both versions, qualifiers, measurement methods, and release notes |

**Interpret special codes before transforming values.** A *sentinel value* is a value reserved for missingness or another special state. A date meaning “unregistered” in one export version may be a genuine date in another source. Calculating an interval without checking can hide missingness behind a valid integer. Conversely, clearing every occurrence of that date would erase valid information.

Limit each replacement rule to its source, version, effective period, and accompanying conditions. If the original includes qualifiers such as “less than,” “greater than,” or “not performed” and only a blank survives in the example table, restore whatever the original verifies. If only a merged blank remains, record the indistinguishable possibilities and leave unverified causes unresolved.

### 4.2 Assess applicability, known content, and reliability separately

Identical numerical states can call for different handling. Answer three questions independently.

| Judgment | Fact to establish | States to retain |
|---|---|---|
| Applicability | Is the quantity defined for this case? | Applicable, inapplicable, or applicability unknown |
| Known content | What does the source establish about the quantity? | Point value, lower or upper bound, interval, candidate set, partial membership, or no value information yet |
| Reliability | Can the evidence support the intended use? | Verified, pending verification, suspect, or confirmed invalid. Also retain the basis and time of the assessment |

**A zero needs affirmative evidence.** For event counts, infer zero from an empty set only if the entity and period are applicable, collection and linking are complete, and an event would have been found had it occurred. For a measurement, specify whether zero constrains the display, the measurement result, or the underlying quantity. A zero display may mean only that the reading fell in a range displayed as zero.

**Applicability itself can be unknown.** If no startup occurred all day, the startup count is zero and the duration of the first startup is undefined. If a startup is confirmed but timing failed, a duration exists and its value is unknown. If the startup log was down all day, even the existence of a duration is unresolved. Filling the unknown count with zero and then declaring the duration inapplicable rules out a possible startup without evidence.

An observation can be both bounded and suspect. If an instrument reports an overrange reading while failing a self-test, retain the original report and the quality state separately. Continue using the report as a lower bound only after establishing that the fault does not impair overrange detection.

### 4.3 Choose denominators according to collection conditions

**Define eligibility under the task rules before counting what was obtained.** A quantity can be defined without requiring collection on every occasion. Stratified spot checks, questionnaire skip logic, and staged version rollouts separate applicability from the obligation to collect. If a check is required only on reinspection, measure its completion rate among entities due for reinspection. Assess its contribution to all predictions separately against the prediction roster.

| Proportion of interest | Denominator | Numerator |
|---|---|---|
| Confirmed applicable | All required outputs for which the condition must be assessed | Outputs confirmed applicable. Also report inapplicable and unresolved cases |
| Obtained on time | Cases requiring collection under the procedure in force | Cases with the specified data by the prescribed cutoff |
| Quantifiable | The applicable population of interest or an explicitly defined set of retrieved cases | Cases with quantitative results meeting the precision requirement |
| Usable for a specified purpose | All required outputs to which the family applies | Cases meeting the full or reduced requirements, including those for which a range suffices |

Record the actual numerator, denominator, assessment time, and number of cases of uncertain eligibility. Mark the rate as inapplicable for a zero denominator. List cases where the obligation to collect is unclear separately. If the denominator itself is unknown, report only the verified scope or justified bounds. Nonreceipt, inadequate quality, and failure of a whole group may overlap. Take the union by key to count the total shortfall.

Conditional collection has an easily overlooked implication. If a derived indicator requires two conditions jointly and the first is known to be false, the indicator is false. If the second question was skipped by rule, keep it as “not asked.” Coding the answer as “no” would invent a response. If the first condition is also uncertain, reassess using other evidence. This distinction affects both collection rates for the original field and availability of the derived indicator.

### 4.4 Determine whom the observed measurements represent

Before estimating missing quantities, establish who was scheduled for measurement, who completed it, which results arrived on time, and which met quality requirements. Random selection specifies only the first stage. If hard-to-measure entities have higher failure rates, usable readings may still be biased.

Consider a potentially missing quantity $X$, conditions $Z$ always observed in this analysis, and an indicator $R=1$ when $X$ was obtained as specified. In this simplified setting, the following assumptions guide investigation (Rubin, 1976, and Seaman et al., 2013).

| Assumption | Probability statement | Evidence to investigate |
|---|---|---|
| Missing completely at random (MCAR) | $P(R=1\mid X,Z)=P(R=1)$ | Check selection, measurement, and delivery to assess whether final observation probability is independent of both $X$ and $Z$ |
| Missing at random (MAR) | $P(R=1\mid X,Z)=P(R=1\mid Z)$ | Device model, batch, and other conditions may affect observation rates. Given these conditions, observation probability no longer varies with the unknown $X$ |
| Missing not at random (MNAR) | Given $Z$, observation probability still varies with $X$ | The value itself affects measurement success, or unrecorded reasons for testing remain associated with the value |

Here MCAR is a special case of MAR. The probabilities describe final observation status. Inspecting stages separately helps locate selection. Similar observation rates across groups cannot establish MCAR. Observed data alone generally cannot rule out models with different accounts of the unobserved portion (Molenberghs et al., 2008). When columns are missing in different combinations, state assumptions for the patterns actually observed. Columnwise findings do not automatically extend to the joint distribution.

**Check support from actual measurements separately.** Even under MAR given $Z$, if a group's observation probability is zero, the current data alone cannot identify the distribution of $X$ in that group. Look first for independent retests, parallel measurements, or comparable data from before and after a rule change. Where evidence is insufficient, recompute the decision under alternative plausible assumptions or narrow the scope of estimation.

If the goal is to predict another outcome $Y$, and cases missing $X$ have sufficient comparable outcome records, learn directly how to predict $Y$ from the remaining observations and the missingness pattern. Verify prediction of $Y$ and recovery of $X$ separately. Success on the former need not establish the latter.

### 4.5 Use only causes supported by evidence available at the cutoff

For each proposed state input, specify the records needed, their availability times, and when the assessment can be completed. Ordering, collection, result issuance, withdrawal, and return can occur separately. An action before the cutoff does not guarantee that its record has reached the prediction system.

| Evidence readable by the cutoff | State the model can receive | Inferences to exclude |
|---|---|---|
| No matching record in the results source | No result seen to date | Never ordered, never performed, or ultimately failed |
| Order and collection confirmed, result outstanding | Ordered, collected, no result yet | A report will certainly follow |
| Explicit return or rejection notice | Status and reason communicated at the time | Findings from a later investigation |
| Retrieval service timed out | This path failed to obtain data in time | No upstream record exists, or the entity experienced no relevant event |

Reconstruct the inputs with versions available at the cutoff. Then add later diagnoses and reconstruct again under the original cutoff. Historical inputs and routing decisions should remain unchanged. If only later material separates two states, supply the conclusion supported by both at prediction time. When old versions are unavailable, document the replay limits under [§3.4](fallback.md#34-record-the-evidence-used-at-the-time-and-outcomes-obtained-later).

Check permission to use state indicators. Even if the original field is restricted, reasons for refusal, identity status, or combinations with other inputs may reveal restricted information. Check whether the approved purposes allow prediction or only quality auditing. For authorized indicators, recheck collection rates, error rates, and resulting actions by subgroup.

### 4.6 Distinguish identifying placeholders from using information about collection

**One use of an indicator is to identify a number's origin.** When a reading equals a placeholder, an indicator lets the model distinguish them. Check that indicators and values are reordered, sliced, and combined together and still refer to the same entity and time. The distinction can matter even under MCAR.

**A second use is to exploit what collection behavior reveals.** Who gets tested and when additional tests are ordered may reflect cues that an operator saw but the system did not record directly. Associations between recording practices and outcomes may change with procedures (Agniel et al., 2018). Moving from selective to routine testing can change an indicator's predictive meaning.

Check a proposed indicator in this order.

1. Hold numerical processing, model type, and eligible fitting data fixed. Fit alternatives with and without the indicator. Compare them on the same requests and record which subgroups see changes in decisions. Missing-value branches or distinctive placeholders may already reveal missingness. This comparison measures only the incremental effect of an explicit indicator under the existing representation.
2. Compare the composition of measured and unmeasured groups by collection rule, source, period, and known operating conditions. Where labels are sufficiently confirmed, also compare conditional risks and errors. The population represented by missing cases can change even at a constant overall missing rate (Zhou et al., 2023).
3. Test the indicator on data collected after a rule change. Prioritize cases covered by both rules and list entrants and departures separately. If the indicator works only under the old rule, retain the state needed to identify placeholders and revalidate the predictor or switch to a method independent of that collection behavior.

When predictions determine future collection, also record the actual policy and the conditions under which outcomes become available. Distinguish short-term predictive gains from relationships that remain dependable after the collection policy changes.
