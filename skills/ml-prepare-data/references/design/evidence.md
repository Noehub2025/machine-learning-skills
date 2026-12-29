# Identify useful observations and domain evidence

Chapter I · §§1–2 · [§3](exploration.md) · [§§4–5](representation.md) · [§6](priorities.md) · [Sources](priorities.md#references)

**Feature design starts with a comparison. Given what we already know, which cases still warrant different predictions?** Identify the property or relationship that distinguishes them. Check whether the available observations reveal it. Then decide how the predictor can use it.

Each step leads to a distinct decision. If the source records omit a necessary distinction, investigate other sources or narrow the scope of the prediction. If aggregation obscures a distinction present in the records, change the representation. If the inputs preserve the distinction but the model would have to infer a known relationship repeatedly from sparse examples, consider computing it explicitly. Retain the current inputs when they already support the required judgment.

Use the target entities, prediction times, input cutoffs, target periods, output requirements and permitted uses defined for the task. A **feature family** comprises features constructed by a common rule to test the same predictive hypothesis. Start from the usable inputs already available. Decide which families to add, replace or defer. Specify which two input sets to compare first, what evidence would change the choice and how to respond when information is incomplete.

| Decision | Main evidence | Deliverable |
|---|---|---|
| [§1](#1-examine-the-data-available-for-each-prediction-request) Which data are usable? | Source records, how they arose, historical versions and joint coverage | Availability and gaps by source |
| [§2](#2-use-domain-knowledge-to-establish-a-basis-for-comparison) Which domain knowledge informs the design? | How outcomes arise, measurement principles, expert judgment and prior work | A basis for comparison and its conditions of use |
| [§3](exploration.md#3-develop-and-refine-predictive-hypotheses-through-exploration) Which distinctions warrant testing? | Conditional distributions, recurring structures and competing explanations | A predictive hypothesis relative to a common set of inputs |
| [§4](representation.md#4-design-feature-representations-for-the-required-outputs) How should the inputs represent those distinctions? | Required outputs, comparable units, references and information loss | Candidate feature families and checks at their boundaries |
| [§5](representation.md#5-decide-what-to-compute-explicitly-and-what-the-model-should-learn) Which relationships merit explicit computation? | Model form, empirical support and reusable knowledge | Fixed computations, original quantities to retain and relationships to learn |
| [§6](priorities.md#6-select-the-initial-inputs-and-define-when-to-reconsider-them) What takes priority, and when should the inputs stay unchanged? | Expected gain, availability, stability over time and incremental cost | Initial design, comparison, fallback and conditions for reconsideration |

**Match the depth of the review to the project.**

- In the first iteration, confirm the target entity, input cutoff, permitted uses and denominator for coverage. Replay a few prediction requests with the versions available at the time. Check the values against those expected at prediction and include at least one case with incomplete data. If the service does not yet exist, check calculations against source records and expected results. Identify deployment conditions still to verify.
- For low-risk exploration, existing specifications, group statistics and a few boundary checks may suffice for the record in [§6.6](priorities.md#66-record-and-review-the-initial-design). Interview practitioners first if definitions are disputed. Check historical versions and alternatives first if a source changes frequently. Complete the applicable reviews before adopting restricted attributes or supporting high-cost decisions. For services with deadlines, estimate costs initially and measure them under the intended load before deployment.

## 1. Examine the data available for each prediction request

### 1.1 Read the original records as of the prediction time

Sample **prediction requests** from the schedule or events that require a prediction. For each request, identify whom the prediction serves, the cutoff for acquiring inputs, the entity and period the result describes, and the required level of detail. Keep separate target identifiers when a request covers several targets. **Sample from the population the task requires the system to serve.** Sampling only from recorded observations can miss requests with no records and overrepresent entities with many observations.

Inspect a few complete source records and their histories. Include typical cases, new entities, sparse records, source interruptions and periods before and after changes in definition. Reconstruct what was visible for each entity at the cutoff. Compare it with the latest stored version to identify late arrivals, overwrites, retractions and retrospective entries. For outcomes, check how and when each outcome was confirmed and what establishes that an event did not occur. Later information can clarify the recording process. Only information available by the applicable cutoff can enter the inputs.

Start with the task definition or an existing list of requests. Use Chapter II, §§[1–2](../examples/requests.md#1-identify-which-entities-require-predictions-and-when), [6](../examples/labels.md#6-determine-which-outputs-each-label-can-describe), [7](../examples/coverage.md#7-verify-coverage-and-counts-after-joins-filtering-and-expansion) to construct all examples, verify mapping counts and align labels. Restrict exploration that can influence design decisions to data authorized for development. Reserve the independent final evaluation data for that evaluation.

### 1.2 Identify the units of observation and prediction and what they share

Several predictions may use one observation, and a prediction may depend on several observations. Trace each request back to the records that jointly support it. Then trace each record forward to the requests, entities or components that share it. The first pass identifies correspondences that computation must preserve. The second reveals repeated contributions to coverage statistics and comparisons that lack independent evidence.

| Data organization | Structure to check first | Evidence that early restructuring may obscure |
|---|---|---|
| Attributes and measurements in columns | Entity hierarchy, measurement batch, units, position and validity period | Whether values in a row can be paired and which columns derive from the same measurement |
| Events, states and continuous measurements | What each row denotes, trigger, order, segments and interruptions | Differences among event count, duration and sampling frequency |
| Detail and relationship tables | Participants, direction, membership, shared upstream entities and repeated paths | Multiple records of one activity versus separate activities |
| Text, images and signals | Source version, scope, coordinates, local units and channel alignment | What a negation applies to, local position and joint changes across channels |

Group fields that share a source, generation rule and conditions of availability. Apply common checks to the group. Separate fields that update independently, have distinct access restrictions or are collected only under particular conditions. A row's update time in a wide table rarely establishes the age of every value.

### 1.3 Measure availability across the full population

For each source, count entities and records. Examine the number of observations and time span per entity. Then check whether each prediction request has the evidence it needs. Compare ranges, common categories, duplication rates, time intervals and missingness across groups. Break these down by period, site, collection version and stage in the entity's history. When several columns change abruptly together, check collection and processing rules first. Constraints inferred from a batch can flag exceptions. Domain definitions and measurement specifications determine valid ranges (Breck et al., 2019).

**Define the counting unit first.** A **required output**, indexed by $k$, is the smallest unit within a request for which the system must deliver a separate result. A seven-day forecast of visitor counts with a value for each day has seven required outputs. In ranking, fix the scoring stage and the list of candidates to score. Each candidate in each request constitutes a required output.

For feature family $G$, let $K$ be the set of required outputs to which the family applies under the task definition. Before checking what the system retrieved, define the full specification, permissible reductions and the minimum conditions for use. Classify each applicable output using the information the service could access by its input cutoff. Record retrieval failures, timeouts and the path actually used separately under [Chapter III, §3.3](../observations/fallback.md#33-measure-actual-coverage-under-time-and-capacity-constraints).

| State | Criterion | Counts as usable for $G$? |
|---|---|---|
| Fully available | Meets the full specification. Providing the known part with coverage indicators qualifies if the specification calls for exactly that. | Yes |
| Usable with reduced information | Falls short of the full specification but meets the minimum. The predictor can identify and use this state. | Yes, reported separately |
| Unavailable | Fails the minimum conditions or leaves the predictor unable to use the available part. | No, even if other inputs support a successful fallback |

Let $A_G(k)$ equal 1 if the minimum conditions for use hold and 0 otherwise. Let $N_F$ and $N_D$ count outputs with full and reduced availability, respectively. For nonempty $K$ with known availability for every output,

$$
C_G=\frac{\sum_{k\in K} A_G(k)}{\lvert K\rvert}
=\frac{N_F}{\lvert K\rvert}+\frac{N_D}{\lvert K\rvert}.
$$

If the historical evidence cannot establish availability for every output, retain the unresolved cases and report bounds as in [Chapter II, §7.7](../examples/coverage.md#77-determine-which-outputs-to-deliver-for-each-use). Otherwise report $C_G$ and both components as fractions of all applicable outputs. Keep outputs with missing data in the denominator. Count inapplicable outputs separately according to the task definition. If a family applies only to a subgroup, also report that subgroup's share of all required outputs. When several families are indispensable, check their joint availability for each $k$, including whether the permitted reductions work together.

**Measure coverage separately for outputs and requests.** Determine whether $G$ meets the conditions for each applicable request, then report the fraction of requests that qualify. If every candidate must be covered, one missing candidate disqualifies the request. If some candidates can receive fallback scores, still report the original family's coverage separately and verify that the scores from different sources can be ranked together. Pooling candidates gives requests with more candidates more weight. Report empty candidate sets separately under the task rules. Also report the number of requests completed on time and how many required a fallback.

Check three further counts according to the proposed use.

- **Change.** Count entities with repeated observations, then those with at least one comparable pair, then those with a detectable change beyond measurement error. Identical values show only that the current resolution detected no change. A claim of stability requires a tolerance and measurement evidence.
- **Interactions and strata.** Count distinct entities, batches and periods for each combination. Check which conditions each entity actually experienced. Repeated exports, overlapping windows and slices of one source item do not add independent experiences in proportion to their row counts.
- **Outcome support.** With development labels, count required outputs with confirmed, pending and unobtainable outcomes. Among confirmed outcomes, check how many distinct entities and periods support each class or key region of the target distribution. Check the intersection with the coverage of the candidate features.

These counts delimit the questions the data can answer. If almost all measurable changes come from a few long-observed entities, use individual history as a conditional supplement and prepare inputs for entities with short histories. If the roster is incomplete, state the denominator and omissions. Defer claims about deployment coverage.

### 1.4 Determine how far existing measures and representations can be reused

For reported metrics, feature stores, analysis scripts and pretrained representations, trace the finished values for previously examined requests back to their raw inputs. Check membership, deduplication, denominators, references, truncation, update times, revisions and fitted state. Recompute the values in the expected order at prediction and find the first discrepancy.

Reuse the result directly when definitions, timing and conditions of use agree. If the aggregation scope differs, reuse verified identity mappings and event preparation, then recompute the aggregate. If processing removed necessary local detail, order or qualifying conditions, return to the version before that step. Set aside results with unverified historical provenance or fitting data for further investigation.

### 1.5 Choose what to investigate next

Frame each unexplained observation as a question whose answer could change the design. Record its scope, plausible explanations, available evidence and which decision each answer would affect. Give priority to shared dependencies, particularly entity membership, opportunity for observation, measurement definitions and availability times.

Work backward from the target as a separate check. If none of the records reveals an important pathway to the outcome, specify the missing observation, when it would have to be available and which inferences its absence limits. Investigate additional sources or reconsider the task requirements.

## 2. Use domain knowledge to establish a basis for comparison

Determine **what to observe, under which conditions comparisons are valid and which expert judgments can be expressed as fixed computations**. Trace the outcome process to identify relevant states. Trace the recording process to determine how those states are measured. A feasible feature requires a link between the two.

### 2.1 Identify early signs along the pathways to an outcome

Reconcile operational definitions, specialist definitions and the system's rules for recognizing the outcome. Distinguish when a state exists, first arises, progresses, is detected and is recorded. If several pathways lead to a common target, investigate early signs along each before deciding whether the same observations suffice.

For each major pathway, identify initial conditions, stages of action, accumulation and recovery, triggers and interventions that might alter the course. Determine the earliest appearance of a sign, how long it persists and when the existing system can observe it. **An explanation of an observed outcome suggests signs to investigate. Their predictive value also depends on whether they appear in time.**

When several conditions must coincide, record the participants, correspondence rules and range of applicability. If the direction of an association can change with stage, examine the stage and the input together. If the stage is identifiable only retrospectively, look for indicators available at prediction and assess their errors.

### 2.2 Derive the reference from the target's components and denominator

Totals, proportions, rates per unit of exposure and times to first occurrence require different evidence. Before borrowing a domain statistic, recover its numerator, denominator, start of observation, exit conditions and rules for counting recurrences. Compare each with the task definition.

| Required result | Contributions to distinguish | Implications for features |
|---|---|---|
| Total over a period | Number of participants, opportunities, contribution per opportunity and composition | Preserve scale and intensity. When they vary together, retain the conditions under which they interact. |
| Any occurrence during a period | Entry into the population at risk, actual exposure and probability of at least one occurrence | Distinguish lack of opportunity from nonoccurrence despite opportunity. Check how repeated events are combined. |
| Rate per unit of exposure | Event count, valid exposure and observation coverage | Retain the denominator or evidence of its reliability. Use compatible exposure definitions across entities. |
| Time to first occurrence or remaining duration | Time origin, elapsed duration, conditions for remaining event-free and loss to follow-up | Assess whether elapsed time changes subsequent risk. Examine entities with unknown time origins separately. |

This decomposition suggests features and exposes inappropriate conversions. Normalizing by size removes absolute scale. A per-unit measure alone loses information if capacity limits, composition or timing also affect the total. Actual future exposure is usually unknown at prediction. Consider known schedules, historical levels and estimates available at the cutoff separately. State how each differs from realized exposure.

### 2.3 Verify that a measurement represents the intended property

Name the property of interest separately from the recorded quantity. Check instrument specifications and collection and operating procedures for the measured entity, location, units, response time, precision, range, calibration and trigger. For derived values, also verify the formula, scope of the inputs and dates of version changes.

**Reliability and validity require different evidence.** Reliability concerns reproducibility under the same conditions. Validity concerns whether the measurement supports the intended interpretation of the property (Jacobs & Wallach, 2021). Examine repeated observations and agreement across instruments for reliability. For validity, compare with independent measurements, professional standards or known conditions that discriminate between explanations. A highly repeatable proxy can consistently measure a different process.

Compare the smallest distinction the task requires with measurement error, sampling interval and coverage. If the evidence establishes only direction, bounds or a threshold crossing, preserve that information. Finer bins or interpolation cannot establish which of several states within the same reported range actually occurred. See Chapter III, §§[5](../observations/measurements.md#5-interpret-measurements-limits-and-intervals), [6](../observations/measurements.md#6-assess-whether-readings-are-reliable-enough-for-their-intended-use), [7](../observations/bounds.md#7-determine-what-follows-from-partial-information) for representations.

### 2.4 Elicit rules that can be checked against records

Consult decision makers, operators and data maintainers separately about the reasoning, actual procedures and records. Show only information available by the cutoff. Ask each decision maker to identify the evidence independently. Vary one condition and ask whether the judgment changes, where it changes and when further evidence becomes necessary. Examine exceptions to routine rules and disagreements between assessors (Militello & Hutton, 1998, Kerrigan et al., 2021).

Specify the observations, how to match them, the reference, the applicable range and the exceptions. Reproduce the steps on real records and have practitioners check source locations and boundaries. Document any context experts used that the system did not retain. Separate operating conditions if they explain the disagreement. If experts disagree mainly about a threshold, retain the continuous value and its reference until a comparison supports fixing the threshold.

### 2.5 Examine what prior studies compared

Start with studies of similar entities, targets and lead times. Then consider adjacent tasks with the same measurements or mechanisms. Trace each finding through the variable definitions, methods, appendices and implementation to the comparison that supports it.

| Evidence | What it can suggest | What to verify locally |
|---|---|---|
| Mechanistic study or professional standard | States to observe, stages of action and comparable ranges | Whether signs appear early enough and specified limits matter for prediction |
| Measurement validation | Measurements, calibration, correspondences and error bounds | Whether local instruments, entities and processes fall within the validated range |
| Observational association | Potentially predictive properties and conditions | Outcome definition, selection, existing inputs and alternative explanations |
| Incremental predictive comparison | Additions or replacements worth checking first | Whether both designs used the same requests, data scope, baseline and model conditions |
| Replication across sites or periods | Variation covered by existing evidence | Additional changes likely at deployment |

If earlier work omitted an input, distinguish late availability, inadequate sample support, excessive cost and lack of improvement over the baseline. Only the last addresses incremental performance in that comparison. Reuse of a variable definition, a computation and fitted model parameters each requires its own evidence.

### 2.6 Resolve conflicting evidence and determine what transfers

Align the target, time origin, population, measurements and reference across sources. If a difference in conditions explains a disagreement, specify that condition as a limit on use. If a finding holds only far outside the local range, first check for enough local variation to distinguish the relevant cases. If comparable evidence still conflicts, preserve observations for which competing explanations predict different outcomes. Defer fixing a disputed direction, threshold or grouping.

Return to the data when the evidence identifies a potentially consequential distinction, a source that reveals it before the cutoff and the conditions under which the inference fails. Keep questions that do not affect the initial choice with the candidate they concern.
