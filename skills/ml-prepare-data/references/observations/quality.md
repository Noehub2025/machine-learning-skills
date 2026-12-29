# Trace shared failures and define usable inputs

Chapter III · §§1–2 · [§3](fallback.md) · [§4](missingness.md) · [§§5–6](measurements.md) · [§7](bounds.md) · [§8](imputation.md) · [Sources](imputation.md#references)

**When observations are incomplete, first ask whether the available evidence supports the calculation you need.** Knowing that a reading falls below a limit may settle a threshold decision. Conversely, a seemingly precise number may be stale, a substitute, or an erroneous reading. Its usefulness depends on what it represents, whether it is available at prediction time, and which distinctions the next calculation requires.

Group the inputs twice. **To investigate causes, group inputs by shared sources and computational dependencies. To set rules, group them by applicability, meaning, and intended use.** One source outage can affect hundreds of inputs. Even when they come from the same records, an event count, a total amount, and a mean amount per event may each require different treatment.

A **prediction request** is one occasion on which the task calls for a prediction. A **required output** $k$ is the smallest unit for which the system must deliver a separate result. Use a unique **result key** for that output throughout retrieval, computation, and delivery. The **input cutoff** $c_k$ determines which versions of the data the prediction may use. It may precede prediction time. A **feature family** is a group of features constructed under common rules for the same predictive purpose. Start with the full roster of required outputs. Keep outputs on the roster even when retrieval fails.

| Decision | Evidence | Result |
|---|---|---|
| [§1](#1-profile-the-inputs-and-locate-shared-problems) Which problems should we investigate together? | Sources, versions, how the inputs were produced, and which failed together | Shared causes, affected inputs and requests |
| [§2](#2-apply-shared-rules-according-to-how-inputs-are-produced-and-used) How should the model receive each group? | Meaning of the observations, operations that derive features, and model capabilities | Shared rules, local exceptions, and checks on the representation |
| [§3](fallback.md#3-verify-prediction-coverage-and-decide-when-to-fall-back) How should the system respond when data are insufficient? | Minimum requirements, time, quality, and capacity | Criteria for normal operation, degraded operation, fallback, or referral |
| [§4](missingness.md#4-distinguish-missing-values-inapplicability-and-unresolved-states) What do blanks and codes tell us? | Applicability, selection for collection, and when information became available | Justified states, denominators, and limits on use |
| [§5](measurements.md#5-interpret-measurements-limits-and-intervals) What quantity does a number or range constrain? | Original report, qualifiers, measurement and reporting rules | Point values, bounds, candidate sets, and their conditions of use |
| [§6](measurements.md#6-assess-whether-readings-are-reliable-enough-for-their-intended-use) Can a reading support its intended use? | Independent references, quality checks, and evidence for correction | What to retain, correct, or exclude |
| [§7](bounds.md#7-determine-what-follows-from-partial-information) What can subsequent calculations still establish? | Domains, joint constraints, and sources of error | Definite conclusions, feasible ranges, or evidence still needed |
| [§8](imputation.md#8-decide-whether-and-how-to-impute) Is imputation worthwhile? | Prediction target, basis for estimation, and deployment conditions | Comparison of alternatives and the record of observation handling in [§8.7](imputation.md#87-record-observation-handling-and-verify-acceptance) |

**Four checks for the first design**

1. Specify which cases require predictions, for which cases each quantity is defined, and when the data should arrive. Confirm that zero, unmeasured, inapplicable, and applicability unknown remain distinguishable.
2. Trace original values, qualifiers, and quality evidence to the time they were actually read. Remove later information and verify that the historical inputs and the choice of prediction method remain unchanged.
3. Follow the same normal, boundary, and failure cases from raw observations through the deployed system. Check derived values, states, membership, and denominators. Compare predictions and actions for each output.
4. Compare feasible alternatives on the same requests. Even when an entire source fails, specify the evidence that permits continued prediction and when to stop automatic prediction.

For a small project, use §§[1](#1-profile-the-inputs-and-locate-shared-problems), [2](#2-apply-shared-rules-according-to-how-inputs-are-produced-and-used), [3](fallback.md#3-verify-prediction-coverage-and-decide-when-to-fall-back) to develop the first design and [§8.7](imputation.md#87-record-observation-handling-and-verify-acceptance) to record the results. Consult §§[4](missingness.md#4-distinguish-missing-values-inapplicability-and-unresolved-states), [5](measurements.md#5-interpret-measurements-limits-and-intervals), [6](measurements.md#6-assess-whether-readings-are-reliable-enough-for-their-intended-use), [7](bounds.md#7-determine-what-follows-from-partial-information), [8](imputation.md#8-decide-whether-and-how-to-impute) as needed to resolve questions about meaning, reliability, derived calculations, or the basis for estimation. Where an unresolved issue could change a critical decision, use only the information the evidence supports.

## 1. Profile the inputs and locate shared problems

### 1.1 Trace how the inputs were produced to decide what to check together

Start with a group of inputs the prediction system actually receives. Trace them back to the source records, collection steps, join conditions, and rules that produced them. Then start with a source that could fail as a unit and trace forward to the affected feature families, models, and fallback methods. Record where a step maps distinct states to the same value. Look for additional evidence first at the earliest such step.

| Available data | Check together first | Then distinguish |
|---|---|---|
| Wide table with one row per entity or time point | Source, conditions for data entry, field purpose, version, and units | Quantities, identifiers, category codes, and special codes. First isolate target values and fields populated after the fact |
| Statistics over multiple windows from one event source | Actual periods covered, event identity, retransmissions, and revisions | Members, valid value counts, denominators, and empty-set conventions for each window |
| Documents, lists, and sparse inputs | Receipt of the source item, successful reading, and extent of processing | Confirmed empty content, no match, an unstored entry, and an unavailable source item |
| Multichannel signals, images, or vectors | File, frame, channel, processing version, and length | Valid positions, local corruption, truncation, and failure of the entire group |

If only a wide table is available, use column names, value types, dates on which columns occur together, and rows with shared gaps to propose groups. For a few members of each group, consult the source records or field definitions. In particular, check whether different eras, devices, and providers use the same conventions. Similar names offer a lead only. Isolate inputs of uncertain origin that might include information obtained later. Continue with the verified inputs.

### 1.2 Check both source records and derived results

Counting nulls in the final table misses two kinds of problems. An upstream process may have recorded a failure as an ordinary number. A later calculation may turn valid inputs into an undefined result. For each source, retain mappings from a few raw records to their final positions and compare the following statistics across batches (Breck et al., 2019).

| Stage | Initial statistics | Changes to explain |
|---|---|---|
| Source delivery | Expected and received distinct key counts, late arrivals, failures, and periods covered | A partition stops arriving, or an entire group starts using different codes within the same version |
| Reading and parsing | Raw blanks, known special values, qualifiers, zeros, nonfinite values, common values, and endpoints | Qualifiers disappear, suspicious values cluster at one endpoint, or blanks suddenly disappear |
| Aggregation of individual records | Expected members, confirmed members, members with valid values, and denominators | Events remain in the data, yet missing amounts also reduce the event count |
| Variable-length and sparse inputs | Proportion of source items obtained, proportion of empty sets, lengths, truncation counts, valid positions, and failed channels | The shape stays the same while usable content declines |
| Transformations and model inputs | Range of results, undefined cases, overflows, retained states, and their positions | Zero denominators, nonpositive arguments to logarithms, swapped positions, or placeholders included in aggregates |

Define admissible values for each use. Ordinary real-valued inputs generally must be finite. If one endpoint of an interval is unavailable, explicitly mark that side as having no known bound. A finiteness check will miss faults encoded as unusual integers and stale readings in the correct units.

Make comparable checks by source, period, device, and version. When the overall missing rate rises, check for increases within device types, then for changes in the mix of devices. Without a historical baseline, start with delivery manifests, unit constraints, relationships between totals and components, and independent sources for the same batch. Use distributional patterns to propose screening rules. Establish whether a rule should hold from domain knowledge or measurement evidence.

### 1.3 Choose full checks or samples according to the consequences of error

**Check every condition that affects eligibility for prediction, timing, critical inputs, or the number of outputs across the entire batch.** For high-dimensional data, collect inexpensive counts and ranges first, then investigate suspicious findings. Many checks can share one pass. Where the same entity may span partitions or membership needs verification across partitions, perform a separate calculation using the full key (Schelter et al., 2018).

- **Combine partition statistics.** Counts and sums are additive for disjoint partitions with the same definitions. Given at least one valid value, divide the sum of all valid values by their total count to obtain the overall mean. Simply averaging partition means gives each partition equal weight. Partition medians generally cannot recover the overall median.
- **Check coverage.** One required output may depend on records spread across several files. Combine its members and coverage intervals before counting distinct keys. Approximate statistics can locate suspect partitions. Check for omissions and duplicates key by key at delivery.
- **Narrow the joint checks.** First count combinations of available major sources by required output. Inspect individual fields and positions for anomalous sources. For sparse inputs, start with stored members, valid lengths, and retrieval status. There is no need to expand every unstored position.
- **Sample to investigate causes.** Compare source records from the anomalous group, a contemporaneous normal group, and periods before and after a change. A sample can explain how an error arose. To report the proportion affected, count against the full roster or estimate it under an explicit sampling design and report the uncertainty.

Use only authorized development data to choose processing rules. In each validation round, estimate representative values, scales, and data-dependent thresholds on the training portion, then fix them before applying them to the held-out portion. In temporal validation, also respect the fitting cutoff. Keep the final independent evaluation data out of rule selection, threshold setting, and estimation of imputation values.

### 1.4 Respond according to the scope and nature of the error

Find the first divergence. If source records are missing, check collection and delivery. If intact records fail to enter an example, check identity, timing, and filters. If records remain but change meaning, check parsing, conversion, and aggregation. Verify the repair on the same source records. Confirm that all affected inputs have been recomputed and that previously correct members retain their meaning.

| Finding | First action | Conditions for continued use |
|---|---|---|
| Mismatched entities, unclear units, future information, or unidentified special values | Isolate potentially affected sources, versions, and periods | Identify unaffected portions or verify a repair against independent evidence |
| One fault affects many inputs or an important subgroup | Investigate shared dependencies and recalculate joint coverage and demand for alternatives | Verify a way to handle affected requests |
| One column or version deviates from the shared rule | Narrow the exception and inspect other group members | The exception has a testable condition and normal members escape repeated modification |
| Scattered missing values with known collection conditions | Apply the shared rule and record supporting counts and states | The model preserves the required distinctions and the cases fall within the validated range |

There is no universal missing-rate threshold for dropping a column. A reading required only at reinspection may be missing for most entities. Conversely, a completion time routinely written back later may be present in every record yet unavailable at prediction time. Give priority to issues that change factual conclusions, affect many requests, or leave a class of entities without a usable method.

### 1.5 Measure the impact of joint availability

Feasibility depends on which inputs can be used together for the same prediction. Among required outputs to which both groups apply, let $A$ and $B$ denote the events that the respective groups meet their minimum requirements. Assume their usable states are mutually compatible and all other requirements hold. If both groups are necessary, coverage is $P(A\cap B)$. If either group suffices on its own, coverage is

$$
P(A\cup B)=P(A)+P(B)-P(A\cap B).
$$

If each group is usable for 90% of the applicable outputs, joint availability can range from 80% to 90%. Availability of at least one group can range from 90% to 100%. Multiplying marginal rates assumes independence and yields no direct measurement of coverage. Where individual records exist, report counts for both available, only the first, only the second, and neither. If both groups are required and cannot be used together when both have reduced availability, subtract those cases from the intersection.

For a single fault, report separately the numbers of affected input positions, required outputs, prediction requests, and independent outages. A prolonged outage may affect many requests yet provide only one instance of a failure. Use [§3](fallback.md#3-verify-prediction-coverage-and-decide-when-to-fall-back) to test combinations that have never occurred but could disable every method.

## 2. Apply shared rules according to how inputs are produced and used

### 2.1 Choose an initial representation for each group

Begin with a simple method that preserves essential information and works for actual requests. A model that supports missing values can retain original readings and missing positions. A model that requires complete inputs can use a fixed value or a representative value from training as a placeholder, together with necessary state information. For sources that frequently fail as a unit, also prepare a method that relies only on the remaining data. Hold the roster, input cutoff, and available training data fixed in comparisons (Perez-Lebel et al., 2022).

**Specify what a substitute number is meant to do.** A placeholder satisfies a computational requirement. An estimate approximates an unknown quantity. A correction restores or adjusts a reading on the basis of a verifiable error. Even if all three produce the same number, the conclusions they support differ. Preserve each value's origin so that placeholders stay out of statistics on measured values.

| Input group | Rule the group can share | Evidence to retain separately |
|---|---|---|
| Ordinary continuous quantities | Identify valid values and preserve missing positions or insert the prescribed placeholder | Units, scope of estimation, valid sample size, and representative value for each quantity |
| Categories and ordered levels | Distinguish valid categories, unknown values, inapplicability, and categories outside the vocabulary | Dictionary, version, ordering, and admissible states for each variable |
| Event statistics over multiple windows | Recover event membership and coverage intervals by source | Valid members and denominators for each event type, window, and statistic |
| Sequences, channels, and representations of content | Preserve retrieval status and valid extent of each source item | Source version, channels, positions, truncation, and extent of processing failures |

Continuous variables may share a rule for median imputation, but each column generally needs its own estimate. For multichannel data, decide whether to estimate by channel, by position, or across the whole object. Pool estimates only when units, reference populations, and intended uses permit it. A column without a single valid observation has no estimable median in this batch. See [§2.5](#25-test-first-occurrences-of-missingness-empty-columns-and-consistency-across-deployment).

### 2.2 Assess coverage by source and usability by operation

Establish which members should be present before checking their values. For event data, determine completeness by entity, event type, and window. Reuse a coverage assessment across types if they share delivery and verification procedures. Check them separately if transmissions, permissions, or outage scopes differ.

Suppose every valid event should have an amount. For one window, retain the confirmed event count $n$, the count $m$ of events with verified point values suitable for the operation, and the sum $s$ of those values. Preserve constraints on amounts known only through bounds and use [§7](bounds.md#7-determine-what-follows-from-partial-information) to derive what follows. The table assumes false reports and duplicates have been removed and the task defines the sum over an empty set as zero.

| Evidence available at the time | Event count for the full window | Total amount for the full window | Mean amount per event for the full window |
|---|---|---|---|
| Complete coverage, $n=0$ | 0 | 0 | Undefined |
| Complete coverage, $n=m>0$ | $n$ | $s$ | $s/n$ |
| Complete coverage, $n>m$, no constraints on the remaining amounts | $n$ | Undetermined | Undetermined. If $m>0$, $s/m$ is the mean only among known amounts |
| Incomplete coverage, $n>0$ | At least $n$ | Undetermined from the observed portion alone | Defined, value undetermined |
| Incomplete coverage, $n=0$ | Undetermined | Undetermined | Even the existence of a positive denominator is uncertain |

If every omitted contribution is nonnegative and included records cannot be reversed, $s$ is a lower bound on the total. Derive the bounds again if negative adjustments are allowed or membership remains in dispute. Missing amounts do not reduce the confirmed event count. Filling them with zero before averaging turns a missing basis for pricing into an assertion that an event incurred no charge.

Intersect a source's time gaps with each window to identify affected windows. Use a window as usual if it does not overlap a gap and meets all other requirements. An overlapping window may still establish that an event occurred at least once. Supply an outage indicator only if the outage was known by the cutoff. If completeness was merely unconfirmed, preserve that weaker state.

### 2.3 Check individual results against the plan

For each group rule, identify applicable sources and versions, required data, expected outputs, and exceptions. Separate exceptions from the general rule first. When several rules apply, specify their order and whether each preserves the previous state. Overwriting blanks with defaults can prevent later rules from identifying missing values.

Check a batch of results in this order.

1. **Account for every input.** List inputs processed, deliberately deferred, unassigned, rewritten more than once, or unexpectedly added. When one input intentionally yields several outputs, check each output's meaning, unit, and name.
2. **Verify positions.** Choose source records that distinguish the calculations. Derive expected values independently from their definitions and check each actual position. With one event in a window, the sum and mean coincide and cannot reveal swapped columns. Add a record with multiple events and a nonzero total.
3. **Measure the scope of impact.** Count affected positions, required outputs, and requests separately. A source outage and a local value failure may affect the same request. Take the union using full keys before counting requests that actually require a change of method.
4. **Check what should stay unchanged.** Hold other data fixed and change only one source's unit, availability time, or local state. Dependent estimates and derived results may change. Raw observations from independent sources should remain unchanged.

When only a processed table is available, record which conclusions the available evidence can verify and which steps remain unobserved. Limit the permitted uses of unverifiable records. Successful processing of the entire batch alone cannot establish the original meaning of the data.

### 2.4 Choose representations the model can use

**List the states the task must distinguish, then check which operations let the model use them.** Keep those distinctions in the verification records. Consider only task-relevant information available and permitted at the time as model inputs. When several fields always arrive together, start with a single source indicator. If one channel can fail independently, retain a local indicator for it. Many indicators supported by few examples increase the burden of estimation (Van Ness et al., 2023).

| Model or operation | Representation to consider first | Limit to verify |
|---|---|---|
| Linear score requiring finite inputs | Suitable placeholder, state indicators, and interactions if needed | An additive indicator changes the intercept while leaving the slopes on other variables fixed |
| Trees that split on individual columns | If the model supports routing missing values, retain reliable values and missing positions. Add reasons where useful | A single null cannot distinguish unmeasured, withdrawn from use, and inapplicable. Check first occurrences of missingness separately |
| Distances, nearest neighbors, and similarities | Comparable dimensions, scales, minimum overlap, and eligibility as a reference | Shared placeholders can create spurious similarity. With only irrelevant dimensions in common, even a small distance may be meaningless |
| Neural networks for tabular data | Estimate scales on reliable values and combine values with validity indicators | Placeholders in standardization can change the reference for the whole batch. Extreme placeholders can affect activations and gradients despite indicators |
| Multichannel sequences | Values, observation positions, time since the last valid observation, and a never-observed state | Distinguish a missing measurement at a real time point, a disconnected channel, and padding |
| Category embeddings, sets, and attention | Distinguish known categories, unseen categories, missing values, and padding. Specify participation in each computation separately | Zeroing values alone may still affect weights and denominators. Specify an output when all positions are invalid |

**Test whether the representation can express the required relationship.** Let $m=1$ when $x$ is missing and $m=0$ otherwise. Let $\tilde x$ equal $x$ when observed and a placeholder $c$ otherwise. Another input $z$ is always available. Consider the score

$$
b+\beta\tilde x+\gamma z+\delta m.
$$

When $x$ is missing, the intercept becomes $b+\beta c+\delta$ and the coefficient of $z$ remains $\gamma$. If dependence on $z$ should also change, consider an interaction $mz$ or separate models by state. If no such missingness occurred in development, reserving an indicator alone cannot teach the model its effect (Le Morvan et al., 2020).

**Express partial information in terms of what it establishes.** For an upper bound alone, provide its value, direction, and whether the endpoint is included. Do not assume a lower bound of zero. If only a threshold decision matters, supply the confirmed conclusion or an undetermined state directly. For time since the last event, distinguish an exact elapsed time, a lower bound, confirmed absence of any prior event, and insufficient history. For sequences, retain the actual times underlying the intervals so that carrying forward an old value does not create a new observation (Che et al., 2018). See Chapter VI, §§[3](../history/windows.md#3-define-sequence-boundaries-windows-and-comparable-positions), [6](../history/gaps.md#6-establish-what-incomplete-histories-can-support) for historical coverage and interval calculations.

**Check masks at each step.** A mask specifies which positions participate in a particular operation. The model may need to use genuine missingness. Positions added solely for padding should generally be excluded. The inserted number alone cannot distinguish these cases.

- For lookup or embedding, verify that a valid category coded zero, an out-of-vocabulary value, a genuine missing value, and padding remain distinguishable.
- When computing weights, check whether excluded positions still contribute to normalization. Two equally weighted values of 6 and 0 average to 3. If the second is padding, the result after exclusion should be 6. A group with no valid positions cannot use the normalization for a nonempty group.
- Check the participating positions and denominator separately for feature aggregation and loss computation. A position excluded from the loss may still affect others through upstream means, scales, or attention weights.

**Apply the mask before an operation that could fail.** Computing logarithms across an entire batch and then selecting valid results can produce apparently normal forward outputs. During backpropagation, the computation may still evaluate undefined derivatives at excluded positions. Multiplication of infinity or a not-a-number value (NaN) by zero can produce NaN. Once accumulated into gradients of shared parameters, it can affect the entire update.

Operate only on valid positions where possible. If the whole batch must be processed, first give excluded positions operands for which both the function and its derivative are finite. For example, temporarily set those inputs to 1 before taking logarithms, then exclude the corresponding results using the mask. This temporary operand serves computation alone and must stay out of observation counts. If valid positions fall outside the domain, investigate the values or the transformation itself. Trace the operations in order and intervene before the earliest step that could produce a nonfinite value.

For acceptance, fix parameters, valid inputs, masks, and sources of randomness. Vary the raw content of excluded positions. Compare with a computation using only valid positions. Check that valid outputs, loss, and gradients of shared parameters are finite and agree within a prespecified tolerance. Separately test whether a fully excluded batch skips the update or follows the designated alternative.

### 2.5 Test first occurrences of missingness, empty columns, and consistency across deployment

A numerical output establishes only that the computation can run. Before deployment, confirm that its meaning agrees with development and count the real examples supporting each state. Fix the model, valid content, and sources of randomness, then vary the following factors separately.

| Case requiring a separate test | Check | Response to a failed check |
|---|---|---|
| A value never missing during fitting is missing at prediction | Inspect the state position, actual default, branch, and output. Establish whether behavior was specified or arose incidentally during training | Without evidence of adequate quality, use a validated method requiring fewer inputs or restrict automation |
| A column is empty throughout the eligible fitting data | Check the basis for fitted parameters, whether the position was removed, and whether subsequent columns shifted | Defer use or reserve the designated position. Avoid ad hoc changes to deployed parameters when values first appear in a new batch |
| Conversion between sparse and dense storage | Test an explicit zero, an explicit missing value, an unstored position, and a valid nonzero value. Inspect whether compression drops explicit zeros or expansion fills unstored positions with zero | Repair the first change of meaning. If unstored entries denote zero by convention, separately record receipt of the source as a whole |
| Empty set, failure of all channels, or exclusion of every position | Inspect normalization, pooling, and delivery status | Apply the task's empty-input rule. Prevent undefined calculations from producing ordinary predictions |
| Change of placeholder or additional padding | Vary only positions designated to have no effect. Check valid outputs and relevant intermediate quantities | For discrepancies beyond tolerance, inspect the scope of normalization, valid lengths, positions, and participation rules |

If a placeholder contributes to the score by design, changing it changes the representation and requires a separate fit for comparison. The invariance check in [§2.4](#24-choose-representations-the-model-can-use) applies only to positions the computation should ignore.

**Test with the deployed inference engine.** Fix model and preprocessing versions. Send the same raw records through the training framework in inference mode and through the actual service interface. Compare input positions, missing states, raw scores, calibrated outputs, and final actions by result key. Specify numerical tolerances in advance. Investigate any unexpected threshold crossing or change in selection, even when the score difference falls within tolerance.

For trees with a specified direction for missing values at each node, choose records that reach the node. Test missing values and values exactly at, just below, and just above the split threshold. If the model routes missing values left at some nodes and right at others, cover both cases. If export or conversion loses these directions, an ordinary numerical comparison of NaN with the threshold may send every missing value down the false branch. For a discrepancy, first compare values and states at the two interfaces, then locate the first node where the paths diverge.
