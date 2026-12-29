# Choose relationships and verify pairings

Chapter V · §§1–2 · [§§3–4](search.md) · [§§5–6](support.md) · [§7](order.md) · [§8](reference.md) · [Sources](reference.md#references)

**Before combining several inputs into one quantity, identify the records that would produce the same value. If those records still require different predictions, retain the information needed to distinguish them.** A difference alone tells us how far apart two readings are but loses their common level. A ratio describes relative magnitude but loses overall scale. A single category formed from two identities identifies a particular pair. Assigning each pair its own independent coefficient makes it difficult to draw directly on experience with either member in other pairs.

For each group of inputs, decide which observations may enter the same calculation, which relationships merit explicit representation, and which original values, states, or references the model still needs. Even a correct formula may be useful only alongside the original inputs. If the existing representation suffices or the data cannot support the proposed relationship, retaining the original values, restricting use, or deferring the combination are all valid engineering decisions.

A **prediction request** is one occasion on which the application requires a prediction. A **required output** is the smallest unit for which a separate result is due. A result key identifies each required output. Within an output, a **position** is a unit of computation associated with a particular location, time, or member. Count a missing input at one position, the inability to produce a required output as planned, and failure to complete an entire request separately. The **input cutoff** determines which versions of the data are eligible for a prediction.

| Decision | Main considerations | Expected result |
|---|---|---|
| [§1](#1-identify-relationships-worth-representing) Which inputs are worth combining? | Prediction task, input roles, domain evidence, and counterexamples | Candidate groups with a stated purpose, original values to retain, and exceptions |
| [§2](#2-define-pairings-eligibility-and-coverage-at-every-expected-position) Which records in a batch belong together? | Roster of positions, pairing rules, versions, and validity | Traceable matches between members, results, and reasons for incomplete calculations |
| [§3](search.md#3-limit-candidate-generation-and-plan-the-first-comparisons) Which combinations should be tried first? | Model capabilities, actual cost, and comparisons that distinguish competing explanations | Initial comparisons, acceptance criteria, and stopping conditions |
| [§4](search.md#4-assess-predictive-interactions-on-the-relevant-scale) Does the predictive relationship exhibit an interaction? | Output scale, common support, and individual response curves | Verifiable differences across conditions and the extent of extrapolation |
| [§5](support.md#5-decide-what-rare-and-unseen-combinations-can-borrow) What can rare or unseen combinations borrow? | Opportunities, independent evidence, connections, and attributes | Pair-specific adjustments, scope for sharing, and treatment of new identities |
| [§6](support.md#6-translate-domain-knowledge-into-testable-calculations-and-constraints) How strongly should domain knowledge constrain the design? | Symmetries, dimensions, domain of each formula, and boundaries | Testable relationships under transformation and constraints on the model |
| [§7](order.md#7-choose-pairings-the-order-of-operations-and-numerical-limits) Which operations must come first? | Synchronization, reuse, weights, denominators, and errors | Order of operations, tolerances, and handling of failures |
| [§8](reference.md#8-choose-reproducible-references-and-verify-the-design) Where do references come from, and how should the design be checked? | Meaning, availability time, update rules, and dependencies of each reference | References that can be reconstructed at prediction time and the delivery record in [§8.6](reference.md#86-record-the-initial-use-of-interactions-and-prior-knowledge-and-check-it-against-an-example) |

**Four checks for the first design**

1. Start with the roster of required outputs. Specify the entity, role, unit, time, and permitted number of matches for each input. Establish correspondence independently of adjacent table positions and current row order.
2. Specify the domain, order of operations, and response to failure for each combination. Give one change that should leave the result unchanged, one it must distinguish, and one input for which the calculation is invalid.
3. Trace the origins of references, formula parameters, groupings, and candidate selection. Generate inputs for training rows, held-out requests, and live requests using the data eligible in each setting. Exclude explanations established only after the fact from earlier inputs.
4. For the same requests, identify complete results, results still usable in part, and those requiring another procedure. Compare with the original design to isolate the effects of new information, explicit computation, and removal of original values.

Before choosing a model, complete the input checks and cost estimates in §§[1](#1-identify-relationships-worth-representing), [2](#2-define-pairings-eligibility-and-coverage-at-every-expected-position), [3](search.md#3-limit-candidate-generation-and-plan-the-first-comparisons) as far as possible. Consult later sections as needed. Low-risk trials may share a single record. Before relying on mandatory constraints, near-zero denominators, rare combinations, or changing references, verify the relevant limits. List any unsubstantiated predictive gains or service capabilities as matters for later verification.

## 1. Identify relationships worth representing

### 1.1 Assign input roles according to the distinctions the prediction requires

Use the rationale for prediction developed in Chapter I, §§[2](../design/evidence.md#2-use-domain-knowledge-to-establish-a-basis-for-comparison), [3](../design/exploration.md#3-develop-and-refine-predictive-hypotheses-through-exploration) to write a testable statement for each candidate relationship. State which quantities must change, under what conditions, and whether the expected difference concerns a mean, probability, quantile, relative order, or decision. Correlation between two columns alone gives little reason to choose a particular operation.

Retrieve the full source records for each selected case, including records of missing inputs. Include ordinary cases, boundary cases, missing inputs, and changes in source version. Examine records for the same entity under different conditions separately from records for different entities under comparable conditions. The first comparison helps reveal changes of state. The second helps identify common scales, constraints, and compatibility. The two often require different references.

| Relationship of interest | Roles and conditions to establish | Candidates to compare | What the combination alone may miss |
|---|---|---|---|
| Change from one endpoint to another | Start, end, direction, and synchronization limits | Signed difference, absolute difference, or excess in one direction only | Common level, direction, or concurrent changes in background conditions |
| Distance of the current state from an allowed range | Quantity under review, lower and upper limits, applicable variants, and version | Margins to both limits, direction and extent of any violation | Width of the range and source of the standard |
| Intensity at comparable scale | Event, opportunity, exposure covered, and unit of counting | Rate per unit of exposure, proportion, and denominator | Total scale, precision of the estimate, and absence of opportunities |
| Whether the effect of a change varies with operating conditions | Continuous quantity, conditioning variable, and comparable ranges in both groups | Shared response with a conditional adjustment, or separate group curves | Group levels, unknown conditions, and behavior outside the range |
| Whether two entities can work together | Each identity and role, opportunities for contact, and interface attributes | Compatibility criteria, attribute differences, or adjustments for specified pairs | Experience with each member and evidence for unseen pairs |
| Requirements that one member must satisfy simultaneously | Member identity, ownership of attributes, and whether members may divide the work | Check all conditions jointly for each member, then aggregate as the task requires | Correspondences between members and their attributes lost in separate summaries |

In a wide table, group fields by role, position, and configuration version. In a long table, first determine how many records may match each role. Field names can suggest correspondences. Verify them against drawings, dictionaries, procedures, or independent source records. Record exceptions separately for groups with reversible direction, multiple valid references, or wiring that varies by equipment model. When a new version adds a column, establish which role it fills before extending the group.

### 1.2 Match the use of prior knowledge to the strength of the evidence

Prior knowledge can narrow the candidate set, prescribe a calculation, supply a reference, or constrain the final output. These uses differ in how much error in the assumptions they can tolerate (von Rueden et al., 2023). Choose an approach that expresses the established relationship while leaving the remaining assumptions open to testing.

| Evidence | What it can establish directly | What still needs checking |
|---|---|---|
| Definitions, authoritative dictionaries, and measurement conventions | Entity correspondence, units, direction, valid intervals, and exact identities | Whether source records and the current version satisfy the definitions and whether the target matches them |
| A mechanism with known conditions of application | Eligible variables, dimensionless groups, multiplicative relationships, or bounds | Whether the inputs represent the quantities in the formula, coefficients transfer, and values outside the domain have a defined treatment |
| Operating procedures and historical policies | Which conditions trigger an action and which pairs have an opportunity to occur | Whether observed outcomes already reflect an intervention and which conditions will change under a new policy |
| Domain experience and exploratory findings | Groups, directions, and local ranges worth comparing | Common support, alternative explanations, repeated searches, and independent verification |

Distinguish relationships proposed in advance from those inferred after inspecting outcomes. For the latter, record the fields, strata, and thresholds searched. A domain explanation added after discovering a rule in the same data supplies no independent evidence. For an unobserved operating condition, distinguish structural impossibility, exclusion by past policy, chance absence, and lack of recording coverage.

**Check the order of operations.** If the system reduces load immediately after a reading rises, the current load may already reflect that action. Whether the load is eligible depends on whether prediction precedes or follows the intervention. Even if the action is visible by the cutoff, reassess the relationship when the control policy changes.

**Recheck permitted uses after combining inputs.** Crossing two fields permitted individually can identify a person precisely or provide a strong proxy for a restricted attribute. Check authorization for joint keys, statistical tables, logs, and the scope of delivery. Across groups approved for review, compare pairing success, measurement errors, and fallback rates. If substantial differences emerge, investigate collection and linkage before deciding whether to retain the relationship.

### 1.3 Check what a combination preserves and loses

Let $x$ denote the inputs to combine, $z$ the other information retained, and $h(x,z)$ the derived quantity. Find two records that satisfy the domain constraints with $z$ held fixed and

$$
h(x_1,z)=h(x_2,z),\qquad x_1\ne x_2.
$$

If the task still requires distinguishing these records, supplying only $h$ and $z$ is insufficient. Restore a quantity that separates the records or revise the combination. If the two records cannot both occur under the stated conditions, correct the comparison first. Failure to find a counterexample does not establish sufficiency. In held-out data, also examine whether the original values still predict errors among records with similar derived values.

| Combination | Change that should leave it unchanged | Change it must distinguish | Information to consider restoring |
|---|---|---|---|
| $a-b$ | Add the same offset to both endpoints | Move one endpoint while holding the other fixed | One original endpoint or the common level |
| $x/L$ for $L>0$ | Multiply both quantities by the same positive factor | Change $x$ at fixed $L$ | Scale $L$, absolute margin, or support count |
| $\lvert x-r\rvert$ | Reflect $x$ about $r$ | Change the magnitude of the deviation | Sign and reference $r$ |
| $gx$ for $g\in\{0,1\}$ | Change a known $x$ when $g=0$ | Change $x$ when $g=1$ | Switch state and any original value that still matters when the switch is off |

These requirements concern the derived quantity. Raising both endpoints together can leave a difference unchanged while altering the absolute load on the equipment. Extending that invariance to the entire prediction requires separate justification from the task. Check whether finite precision, quantization, binning, or measurement error makes distinct results difficult to distinguish downstream.

### 1.4 Decide separately which original values and sources to retain

**Check recoverability.** When both inputs are available with sufficient precision, retaining $a$ and $d=a-b$ allows recovery of $b=a-d$. If only $b$ is available, both $a$ and $d$ are unavailable in the new representation. Demonstrating invertibility only on complete examples misses this loss of coverage.

**Check whether the model can use the information.** Retaining $x/L$ and $L$ permits recovery of $x$ by multiplication. A model limited to adding linear terms may be unable to perform that operation. Even a mathematically invertible change can alter penalties, distances, splitting costs, and sample requirements. See Chapter IV, §§[3](../transforms/matrix.md#3-check-which-distinctions-survive-each-transformation), [4](../transforms/scales.md#4-choose-units-scales-and-the-direction-of-comparison), [7](../transforms/categories.md#7-check-the-order-distances-and-mergers-induced-by-category-encodings) for scale, precision, and encoding checks on individual inputs.

**Trace the actual dependencies.** A column absent from the model inputs may still be required to compute a derived quantity. List sources, records retained for tracing, intermediate quantities, and model inputs separately. Savings on reading a source become possible only after removing the last operation that needs it. Manage records used for tracing according to access permissions and retention limits.

Initially, favor keeping original values and states with independent meaning. Test replacement if the extra distinctions in the original values should have no bearing on the task, or if the alternative preserves the necessary information in every required state and the model can use it. When evidence supports only a few combinations, retain shared representations for both sides and add adjustments only for those combinations.

## 2. Define pairings, eligibility, and coverage at every expected position

### 2.1 Define the unit of each result before assigning members to roles

Start from the roster of required outputs and the mapping to inputs established in [Chapter II, §2](../examples/requests.md#2-map-prediction-requests-to-examples-and-required-outputs). A single required output may still involve several positions. List expected positions according to the configuration, plan, or task scope applicable at the time. Then locate the inputs for each position. If the expected membership is itself unknown, mark the roster as incomplete. The number of records received cannot establish full coverage.

Let $k$ identify a required output and $j$ a position within it. Answer four questions for each calculation.

| Question | What to specify | How to handle exceptions |
|---|---|---|
| To whom does the result belong? | Result key, position, applicability, and whether one position may have several results | If several results are valid, add a member key or apply the prescribed aggregation. Avoid arbitrary selection |
| What role does each input play? | Direction, source, unit, entity identity, and correspondence to the position | Retain an available side when the other is missing. Suspend directional calculations if roles are unclear |
| Which records may participate together? | Common cycle or stage, permitted time difference, versions, and exclusivity | Record candidate counts, unmatched records, conflicts, and counts of repeated use |
| What evidence does each result require? | Values, limits, quality, error budget, and substitute sources | Decide for each result whether to supply a value, supply only a range, or use another procedure |

Matches can be one-to-one, one-to-many, or many-to-many. Retain pair keys when each member needs a separate comparison. A search for existence can stop at the first eligible match. Establishing absence requires coverage of the entire search space. If two tables of individual records share only a parent key, expanding all combinations is justified only when the task requires every pair to participate.

### 2.2 Select members and references from versions available at the time

One calculation often involves three times. The input cutoff is $c_k$, the time for which a rule or specification must apply is $\tau$, and the time represented by the observation is $t$. For a deviation at sampling time, usually set $\tau=t$. When comparing a future plan with known resources, $\tau$ may be later than $c_k$ provided that the plan was already available by the cutoff.

Suppose the cutoff includes records becoming available at that instant and validity intervals include their left endpoint only. Version $v$ becomes available at $a_v$, ceases to be available for use at $b_v$, and is effective during $[s_v,e_v)$. A candidate version must at least satisfy

$$
a_v\le c_k<b_v,\qquad s_v\le\tau<e_v.
$$

This expression assumes a separate record for each interval of availability. If historical versions remain accessible, apply the rules for taking effect, supersession, and withdrawal that held at the time. Adjust the test for a strict cutoff, several availability intervals, or separate approval requirements. Publication, ingestion, approval, and actual availability to the prediction system may occur at different times.

1. Reconstruct the identities, configurations, and versions visible at the time, then select records applicable at the time specified by the task. Even for a retroactive correction, check whether the correction was available by the cutoff.
2. Match eligible candidates according to direction, tolerance, and priority. If candidates tie for nearest, earliest, or highest priority, apply the operational tie rule first. Leave conflicts unresolved when the evidence offers no basis for a choice.
3. After selecting a version, check whether its contents are usable. If a superseding version becomes corrupted, revert only if the rules permit it and the earlier version was both applicable and available at the time. Record the version used and the reason.
4. If only a current snapshot exists and availability at the relevant time cannot be established, mark historical replay as unverifiable for that item. Failure to find a record today does not establish its absence at prediction time.

Apply the selection rules to every training and evaluation request. Removing records that arrived after a request's cutoff, appending future versions, or changing physical row order should leave existing matches for that request intact. For changes that should affect future requests, check requests on both sides of the effective time and the availability time separately.

### 2.3 Set usability conditions for each result

The same pair can support several calculations. Check shared conditions first, then add requirements specific to each use. Let $A,B$ be readings on the two sides and $L$ the applicable upper limit. Assume a directed difference and an exact constant $L$ in the same units as the difference.

| Quantity to supply | Additional evidence required | What may remain useful if the calculation fails |
|---|---|---|
| $d=A-B$ | Both readings belong to the same comparison and meet requirements for dimensions, origins, time separation, and quality | An original value from one side, verifiable intervals, and pairing status |
| $m=L-d$ | The difference is usable and the upper limit applies with sufficient accuracy for this purpose | Original readings, difference, and an indicator that the limit is missing |
| $q=d/L$ | This definition requires $L>0$. Precision after error propagation must suffice for the intended use of the ratio | A valid difference, limit, and margin |

A signed margin can be zero or negative. Whether the upper limit can be zero depends on the specification. Subtraction itself imposes no positivity requirement on the limit. A positive denominator alone cannot guarantee an accurate ratio. If the denominator is uncertain, use [§7.4](order.md#74-specify-the-denominator-its-uncertainty-and-minimum-conditions-for-use). When precision requirements differ, check each use separately. A value accepted for one reported result may be inadequate for another derived quantity.

Propagate states along dependencies. Distinguish calculations that are unnecessary, inputs that have yet to arrive, unresolved matches, values outside the applicable domain, defined results with inadequate precision, and usable results. Several reasons may coexist. If only one primary reason is supplied, preserve evidence to investigate the others. For quantities known only through bounds, use [Chapter III, §7.1](../observations/bounds.md#71-check-whether-the-required-result-is-already-determined) to assess whether the entire range supports the intended use.

Separate **states available at the time** from **causes established later**. At the cutoff, one can tell that a reading has yet to arrive. Its eventual delay in seconds is still unknown. The former may serve as an input if permitted. The latter can inform diagnostics or later requests only after the record arrives.

### 2.4 Count positions, required outputs, and requests separately

For each calculation, let $P_k$ be the set of expected positions for required output $k$. Set $M_{kj}=1$ when position $j$ meets the conditions for use and 0 when it is known to fail them. Let $n_k=\lvert P_k\rvert$ and $h_k=\sum_{j\in P_k}M_{kj}$. When the expected positions and their states can all be verified and the total number of positions is positive, the fraction of usable positions is

$$
C_{\mathrm{pos}}=\frac{\sum_k h_k}{\sum_k n_k}.
$$

Outputs with more positions carry greater weight in this fraction. To weight outputs equally, average $h_k/n_k$ over outputs with $n_k>0$ and report the number with no applicable positions separately. Neither calculation directly gives the number of outputs the model can produce.

**Check the positions required for each output.** A large fraction of usable positions can conceal a missing essential pair, an unobserved interval or an unrepresentative subset. Apply [§2.3](#23-set-usability-conditions-for-each-result) to each output, including those with no valid pairs. Distinguish cases where the calculation does not apply from those where the model must predict without it.

Report feature family availability $C_G$ over all applicable outputs under [Chapter I, §1.3](../design/evidence.md#13-measure-availability-across-the-full-population). If historical evidence is incomplete, use the bounds in [Chapter II, §7.7](../examples/coverage.md#77-determine-which-outputs-to-deliver-for-each-use). For requests that require several outputs, apply the delivery conditions to the entire request. Report the distribution of failed positions and count the distinct outputs and requests affected. Summing counts by cause can count a failure twice.

### 2.5 Check batch calculations against independent evidence

For every group of inputs sharing a rule, keep at least one record whose result can be computed independently from source material. Check members, units, and versions first, then intermediate quantities, states, result positions, and downstream actions. Another check pairs an original record with a modified version and tests the expected relationship between their outputs. This approach is known as **metamorphic testing** (Murphy et al., 2008).

| Check | Expected behavior |
|---|---|
| Change only the units | Convert original values, thresholds, error bounds, and parameters with units together. Results agree after conversion back to the original units |
| Change one input | Direction, increment, and affected positions are correct. Unrelated positions remain unchanged |
| Exchange records or roles | Physical row order has no effect. Exchanging directional roles reverses the sign, exchanges the outputs, or invalidates the pair as defined |
| Remove one side or withdraw a version | Reassess dependencies. If a substitute exists, check its selection, value, and state. Otherwise reduce or discontinue use as prescribed. Independent results stay unchanged |
| Change the cutoff or append late records | Requests crossing the availability time change as prescribed. Existing requests with earlier cutoffs remain intact |
| Vary batches, partitioning, or the order of concurrent operations | With membership, versions, and tie rules fixed, states agree by key and numerical values agree within tolerance |

Identities detect only some errors. If the margin and ratio both use the same incorrect upper limit, $m+d=L$ and $qL=d$ can both hold. For spot checks, obtain an independent reference from the configuration inventory and source records. The mapping that produced the result cannot establish its own correctness.
