# Interpret measurement limits and assess reliability

Chapter III · [§§1–2](quality.md) · [§3](fallback.md) · [§4](missingness.md) · §§5–6 · [§7](bounds.md) · [§8](imputation.md) · [Sources](imputation.md#references)

## 5. Interpret measurements, limits, and intervals

### 5.1 Identify the quantity each constraint applies to

The path from the entity being measured to the model usually includes sampling, measurement, a decision, rounding, and publication. Trace each comparison operator or endpoint to the step that produced it. **Use a rule as a hard bound on a variable only when it actually constrains that variable.** A hard bound rules out values beyond it under verified conditions.

| Record and how it was produced | Supported conclusion | Judgment requiring additional evidence |
|---|---|---|
| Only amounts originally below 3 are reported as “less than 3” | If the rule was followed, the original amount is strictly below 3 | Its precise value or distribution within the range |
| Instrument saturates at the upper end of its range | If saturation is confirmed and the channel is valid, retain a lower bound on the unclipped input signal at that instant | Two readings at the maximum represent equal original signals, or conversion to the underlying quantity remains accurate beyond the range |
| Results released in bands | Range corresponding to the band and inclusion of endpoints under the applicable version | All values in the band are equally likely, or the midpoint was observed |
| Report says “not detected” | Detection was not established under this method and its decision conditions | The component is absent, or the true quantity necessarily lies below a hard upper bound |
| Estimate with a coverage interval | Point estimate, interval, coverage probability, and conditions of assessment | Values outside the interval are impossible |

When the measurement record remains but the value is known only to lie on one side of a limit or within an interval, the observation is *censored*. If entities below a threshold never enter the data, investigate *truncation* or selection. Use rosters, execution logs, and delivery scope to identify omitted entities. Editing values in retained rows cannot recover excluded entities.

A detection limit depends on the probabilities of false positive and false negative decisions under a specified measurement procedure. A limit of quantification also depends on fitness for purpose, including requirements for precision or measurement uncertainty. Detection may be established even when a sufficiently precise quantitative result cannot be reported (Joint Committee for Guides in Metrology, 2012, and International Union of Pure and Applied Chemistry, 2025).

For each constrained record, keep the original report, quantity constrained, unit, comparison operator or interval, endpoint inclusion, method version, and applicable date accessible. Determine limits per record if methods, instrument ranges, or dilution factors change. The smallest nonzero value in a column cannot substitute for individual reporting limits.

### 5.2 Identify substitutions in populated numerical fields

First inspect qualifiers and status records outside the numerical column. A source may use ordinary numbers for results below a limit, refused disclosures, parse failures, or estimates. Compare endpoint frequencies by source and version, then verify substitution rules against original records. Inferring substitution from a number alone risks discarding genuine readings with the same value.

A publisher may provide a uniform substitute for a specific analysis. For example, a public blood testing dataset replaces results below the lower detection limit with that limit divided by $\sqrt{2}$ and separately flags those observations (National Center for Health Statistics, 2024). Use that number to reproduce the specified reporting convention. Before describing a measured distribution, fitting relationships among quantities, or checking threshold crossings, establish what the flag and measurement method actually support.

Keep three representations traceable to their intended uses.

- **Reproduce published results.** Retain the published value, substitution rule, and version. When the source provides no exact value, keep the substitute separate from measured observations.
- **Describe the quantifiable subset.** Separate results meeting the quantification requirements. Report their proportion and the counts of constrained and unavailable results. This subset's distribution need not represent the full population.
- **Predict or estimate over the full range.** Preserve qualifiers, applicable limits, and states. First ask whether they suffice. Estimation of unreported values requires additional distributional evidence and the checks in [§8](imputation.md#8-decide-whether-and-how-to-impute) for use on new requests.

If the substitution rule is known but individual flags are lost, identify source records and versions from which flags can be restored. Mark provenance as unresolved for numbers that could still be either measured or substituted. When fitting representative values from these records, show how including or excluding them affects the result.

### 5.3 Distinguish display resolution, measurement error, and uncertainty

**Invert the display rule first.** Suppose positive numbers are rounded to the nearest 0.1 with exact ties rounded upward. A display of 12.0 implies a pre-rounding indication in $[11.95,12.05)$. Truncating extra decimal places instead gives $[12.0,12.1)$ for the same display. The latter establishes that the indication was at least 12.0. The former leaves that question open.

This interval constrains only the indication before rounding. Zero offset, sampling location, response lag, and acquisition errors can place the quantity being measured outside it. Repeated identical displays cannot establish that the underlying quantity was constant (Joint Committee for Guides in Metrology, 2008).

Before using a reported $12.0\pm0.2$, establish what 0.2 means.

| Meaning of 0.2 | Appropriate use |
|---|---|
| Verified upper bound on absolute error for this measurement | Derive the admissible range under the applicable conditions. For a nominal instrument tolerance, first verify conformance in this instance |
| Standard deviation of repeated measurements | Describe dispersion under the stated conditions. Check sample size, dependence, and systematic bias separately |
| Standard uncertainty of an estimate | Record uncertainty components and evidence about their correlations for propagation under [§7.3](bounds.md#73-propagate-absolute-error-bounds-and-standard-uncertainty-separately) |
| Expanded uncertainty | Retain the coverage factor, evaluation method, and coverage statement. It provides no direct absolute bound |
| Unknown meaning | Preserve the original wording and unresolved state. Defer precise decisions that depend on the error statement |

Before combining a display interval with an error bound, check whether the bound applies to the pre-rounding indication or the final report to avoid counting rounding error twice. Compare measurement resolution and residual uncertainty with the smallest difference the task requires. If hard bounds still allow both states, the evidence cannot decide between them. For probabilistic statements alone, assess the risk of error against the task's tolerance.

### 5.4 Retain partial category information and extraction results

When a category is known only at a higher level, preserve the verified level first. If the true category certainly belongs to a candidate set and all candidates share an attribute, that attribute is established. Where they differ, retain the possible values or a coarser common category. Agreement among candidates cannot guarantee correctness if the catalog may omit entries or only the highest-ranked candidates are returned.

**Treat upstream model outputs as versioned observations.** Image recognition, speech transcription, and generative extraction may produce candidates, scores, or abstentions. Determine whether a score refers to a character, an entire passage, the final field, or relative preference among candidates. A number between 0 and 1 alone is insufficient evidence of a calibrated probability of correctness (Guo et al., 2017, and Ovadia et al., 2019).

- Record separately a missing source item, a read failure, no candidate found, a candidate rejected, a candidate accepted, and independent verification. Mark an absent score as unreported.
- Within retention limits, record the source item and position, extraction model and configuration versions, candidates, selection rule, actual delivered result, and availability time. If repeated calls may differ, give priority in replay to the result from the original call.
- When changing versions, use the same independently verified source items to compare candidate coverage, rejection rates, field accuracy by score range, and downstream decisions. Sample rejected cases as well. Otherwise the evaluation covers accepted results only.

If the upstream model was trained on outcomes from this task, check whether development examples received their own labels indirectly through the extractor. If extraction requires an online call, also specify how to proceed after a timeout, malformed response, or low-confidence result.

## 6. Assess whether readings are reliable enough for their intended use

### 6.1 Select evidence that can distinguish suspected causes

For a suspect reading, identify the decision it could change and the magnitude of error required to change it. Then check whether the record refers to the correct entity, location, period, and unit. Only after these align can differences from a reference inform an assessment of measurement quality.

Genuine states in a distribution's tails may provide the signal needed for prediction. A faulty channel stuck at a common value may stay within the normal range indefinitely. When screening against historical distributions, choose references by operating condition, version, and applicable population. Check continuity and source status separately (National Institute of Standards and Technology and SEMATECH, “Detection of Outliers”).

| Concern | Evidence that distinguishes causes | Limits on use pending investigation |
|---|---|---|
| Outside the instrument's possible output range | Raw messages, units, sign bit, special codes, instrument range, and parser version | Suspend use under the current interpretation. If the original code indicates saturation or failure, assess it under that state |
| Outside the empirical range but within measurement capability | Operating phase, load, raw waveform, independent channels, and field records | Retain the flag and check for a rare genuine state |
| Constant over a long period | Resolution, sampling method, update sequence, original acquisition time, and changes in related channels | Distinguish stability, retransmission, and a stuck channel. Avoid counting repeated values as separate measurements until updates are verified |
| Conflicting records | Entity measured, sampling location, synchronization error, revision order, and shared upstream sources | Preserve provenance for each. Defer averaging or overwriting either with the other |
| Many readings shift together | Replacement and calibration records, reference materials, contemporaneous unchanged channels, and sample composition | Identify affected devices and periods. First rule out changes in actual operating conditions |

If two acquisition paths share a probe, conversion table, or extraction result, agreement can verify only steps after the paths diverge. To rule out shared error, a reference must independently test the suspect step. If the reference is itself imperfect, record its precision, applicable conditions, and potential shared sources of error.

### 6.2 Establish when quality assessments become available

Quality checks have input requirements of their own. For each check, list the raw values, references, and rule versions needed. Establish when the evidence was available, when computation finished, and when the prediction system could read the result. Following [§4.5](missingness.md#45-use-only-causes-supported-by-evidence-available-at-the-cutoff), withdraw evidence that arrived after the cutoff and redetermine the quality state available at the time.

Consider two checks for equally spaced samples. Once current and preceding values are available, the one-step change $x_t-x_{t-1}$ can be computed. To assess deviation of the middle point relative to the readings on both sides, compute

$$
x_t-\frac{x_{t-1}+x_{t+1}}{2}.
$$

Until the next reading becomes available, a one-sided change alone cannot distinguish a spike from a sustained level shift. For unequal sampling intervals, also verify the reference times. To estimate a linear trend at the middle time, weight the neighboring values according to the actual intervals. For real-time screening, establish thresholds and false alarm costs separately for the one-sided check (U.S. Integrated Ocean Observing System, 2020).

**Record execution status for each check.** Distinguish missing raw values, checks pending, checks blocked by missing references, passes, suspect results, and confirmed failures. Passing a range check establishes only that criterion. If another required check remains incomplete, overall verification remains open. Retrospective review can update the quality record. Historical reconstruction must still use the findings readable at the time.

### 6.3 Distinguish deterministic conversions from estimated corrections

**When the erroneous step can be reconstructed, recompute from the original evidence.** Use device, source version, effective period, and raw message to identify affected records. If a parser used a unit different from the protocol's, repeat the conversion under the protocol and check direction and order of magnitude against independent evidence. Inspect version boundaries and previously corrected records to avoid double conversion. If the original was truncated or rounded, conversion can recover only information that survived.

**When estimating an offset, first account for changes in the entity itself.** Let $x_0,x_1$ be readings from the channel under investigation before and after maintenance and $r_0,r_1$ contemporaneous independent reference readings. Suppose both measure the same entity with matching units and response scales, sampling times are comparable, and reference bias is stable. Estimate the change in the channel's bias relative to the reference by

$$
(x_1-x_0)-(r_1-r_0).
$$

If maintenance also changed the sampling location or the reference drifted, the difference may have another cause. Even a verified relative change requires a known baseline to establish absolute bias. One before-and-after difference cannot establish when the error began or how it accumulated (Wagner et al., 2006).

Record the original value, reference and its availability time, rule version, applicable entities and periods, direction of adjustment, corrected value, and residual uncertainty. Include uncertainty from estimation of the correction itself (Taylor & Kuyatt, 1994). When the evidence for correction arrived later, distinguish the retrospectively reconstructed measurement series from the series available for prediction at the time.

### 6.4 Decide what to retain, isolate, or disable for each use

One channel may identify an operating phase yet fail to establish the sign of the difference between nearby readings. List conclusions that still hold given current errors and concerns, then delimit the permitted uses.

| Verified conditions | Decision | Focus of review |
|---|---|---|
| Rare state is genuine and precision is adequate | Retain the original value and necessary operating conditions | Check for accidental removal of precursors to the target event |
| Concern unresolved but limited use justified | Attach quality status or deliver only reliable bounds and coarser judgments | Check whether the suspected fault also undermines the bound |
| Scope of error and basis for correction verified | Use a traceable correction and retain the original evidence | Applicability, residual error, and conditions for revocation |
| Value invalid but fault status reliable | Disable the value and retain the fault status known at the time if needed | Check whether invalid readings still enter means, differences, or normalization |
| Local desynchronization or shared source failure | Isolate dependent computations and select a path again under [§3](fallback.md#3-verify-prediction-coverage-and-decide-when-to-fall-back) | Check whether unaffected portions remain independently usable |

Clipping extreme values at quantiles can limit their influence on a model. It provides no evidence that a measurement error was corrected. Compare alternatives by sampling both excluded and retained cases and checking erroneous decisions, coverage, and predictive loss by source, operating condition, and key subgroup. Where a group lacks an independent reference, record that its errors remain unverified.
