# Test a predictive hypothesis against current inputs

Chapter I · [§§1–2](evidence.md) · §3 · [§§4–5](representation.md) · [§6](priorities.md) · [Sources](priorities.md#references)

## 3. Develop and refine predictive hypotheses through exploration

**For each candidate, state what is already known.** Let $B$ denote the inputs common to the designs under comparison and $G$ the observations or relationships that might supplement them. For a first model, start with verified, widely available routine inputs. If no inputs have been established, use known task conditions or the current decision rule as the reference. Reassess what $G$ adds whenever that reference changes.

### 3.1 Express domain judgments as conditional comparisons

Choose a property that could affect the outcome through a process described in [§2](evidence.md#2-use-domain-knowledge-to-establish-a-basis-for-comparison). Hold the main known conditions fixed and identify where meaningful differences could remain. These may concern level, composition, timing, local position, deviation from a reference or a relationship between two entities under particular conditions.

Try to identify two groups of observations **similar in the reference conditions but different in the property of interest**. Specify whether the expected difference concerns a mean, event probability, quantile or candidate ordering. State the direction and applicable range when domain evidence supports them. If the evidence suggests only a localized difference, identify where to look and leave its direction open.

If a fixed rule derives $G$ entirely from $B$, identical $B$ always gives identical $G$. Use [§5](representation.md#5-decide-what-to-compute-explicitly-and-what-the-model-should-learn) to compare model performance with and without explicit access to that relationship.

### 3.2 Determine the strength of inference the records support

Look for direct measurements, quantities determined by the records and indirect indicators. Verify the scope of a direct measurement. For a calculation, verify membership, correspondence and units. For an indirect indicator, identify the process connecting it to the property of interest and other processes that could produce the same records.

Hold all records visible by the cutoff fixed and vary the underlying state. If two states consistent with both the records and the known constraints yield different values of the quantity of interest, the records do not identify it uniquely. If the task requires only a bound, a direction or an event indicator, check whether that conclusion holds in every compatible state. Use what the evidence establishes directly. State the additional assumptions needed for any estimate.

Name a potentially predictive proxy after what it measures. Document the limits of its relationship to the underlying state. If direct measurements exist for a subset, examine bias and failure conditions where both measures are available before extending the findings to entities with only the proxy.

### 3.3 Choose exploratory analyses that address the question

Explore both existing hypotheses and unanticipated structure. First examine relationships among inputs without labels. Use outcomes authorized for development to prioritize promising distinctions. Reserve independent evaluation for a separate step (Tukey, 1980).

| Question | Comparison on development data | Decision informed |
|---|---|---|
| Does internal structure differ at similar overall levels? | Hold total or size fixed and compare components, concentration, spatial distribution and local extrema. | Whether to retain composition, subdivisions or local features |
| Do several quantities vary together consistently? | Plot paired values or aligned curves. Recheck common trends and deviations by operating condition. | Whether to retain absolute levels, a common reference, deviations or a combination |
| Where do processes become comparable? | Align by clock time, time relative to an event and progress through a stage. Examine recurrences and exceptions. | Coordinate and scope of the comparison. Exclude alignments unknown at prediction. |
| Does variation reflect individual behavior or a shared environment? | Compare the same entity across periods and comparable entities within a period. | How to distinguish an individual baseline, a recent deviation and the shared context |
| Where do current predictions fail? | Compare existing predictions with outcomes. Examine bias, tails and sample support by candidate value. | Which conditions a feature should capture or whether to correct the baseline first |

Trace prominent local patterns to the original records. Check entity counts, sources, coverage and measurement rules within each group. If the pattern disappears in a comparable period or when one large batch is removed, investigate its concentration before generalizing.

### 3.4 Look for differences conditional on existing inputs

With development labels, stratify by the known conditions most relevant to the hypothesis. Compare only where the candidate varies and observations support both sides. For each stratum, report the outcome statistic, effective denominator, number of distinct entities and coverage. For continuous conditions, compare neighboring ranges. Check for residual differences within coarse strata and too few comparable entities in fine strata. If the candidate coincides exactly with a period or source and never varies within it, the data cannot separate their contributions.

**Distinguish between-entity differences from within-entity changes.** For observation $x_{it}$ of entity $i$ at time $t$, estimate its usual level $b_{it}$ from prior comparable experience. Examine how typical levels across entities relate to outcomes. Then examine whether signed deviations $x_{it}-b_{it}$ within an entity also relate systematically to outcomes. If the relationships differ, retain both reference and deviation and record reference coverage. Between-entity differences cannot establish a within-entity relationship when entities have experienced no comparable changes.

**Check the precision of the individual reference.** Record the effective sample size and span of history used to estimate $b_{it}$. Short histories and highly correlated measurements can produce unstable references. Row counts can overstate independent information. Examine the relationship between deviations and outcomes by history length. Consider retaining history length or shrinking estimates with little support toward a comparable group's level. Estimate both the group reference and the degree of shrinkage from eligible fitting data.

When entities are selected for extreme measurements, repeated measurements can move closer to the mean even with no change in the underlying state. Using the same initial value for selection and the change calculation compounds the risk of misinterpretation. Check the initial value with independent replicates and examine comparable entities selected without reference to extreme values. This helps distinguish regression to the mean from spontaneous recovery (Barnett et al., 2005).

**Examine interactions.** When domain knowledge suggests that one input's effect varies with another, examine direction, magnitude and shape within each condition. Opposing directions or an effect confined to a particular combination can produce a weak marginal association. Ranking columns individually can eliminate complementary variables together (Guyon & Elisseeff, 2003, §3.3). If few examples support some combinations, look for attributes or relationships that generalize across them.

**Look for structure the existing predictor misses.** Use comparable predictions recorded at the time or generate development predictions for each example from a model fitted without it. Group the results by candidate value.

- For a mean, compare average residuals across groups.
- For a probability, within narrow ranges of predicted probability compare each group's observed event frequency with its mean prediction.
- For a quantile, estimate separately the fractions of outcomes strictly below and at or below the prediction. Allowing for sampling uncertainty, check whether the target quantile level falls between them. This accommodates ties.

If errors vary with the candidate, check entity composition, label coverage and the handling of existing inputs first. Underfitting can also produce this pattern. The discrepancy alone does not establish the value of a new source.

### 3.5 Investigate observation, selection and intervention

Even a stable association can reflect both the state of an entity and operational procedures. Check who is observed, whose outcomes become known, who receives an intervention and whose records will still be generated after deployment.

| Possible source of association | Evidence to examine | Implication for the candidate |
|---|---|---|
| Observation schedule | Triggers, sampling frequency, extra measurements requested by staff and bulk retrospective entry | Represent the measurement and the act of observing separately. Prepare an alternative independent of the old schedule if procedures will change. |
| Selective outcome observation | Populations with and without outcomes, selection rules and independent adjudication | Limit conclusions to supported populations. A selection indicator cannot recover unobserved outcomes. |
| Proxy labels | Correspondence with the target, independent measures and policy changes | Distinguish predicting a record from inferring the underlying outcome. Recheck the label definition if necessary. |
| Human intervention | Grounds, decision time, execution and consequences of the action | Specify whether the target refers to the current policy or a different intervention. |
| Behavioral changes after deployment | Upstream rules due for retirement, records generated in response to old scores and measures people can manipulate | Check whether the source will persist, seek independent evidence and define when to review the design. |

Selective labels can make the observable population differ from the population that requires predictions (Lakkaraju et al., 2017). Interventions can change outcomes. Removing the action field cannot recover a counterfactual outcome. If the task concerns another intervention, reconsider the target and the basis for inference (van Geloven et al., 2020). Replacing a system or changing people's behavior can also invalidate predictive relationships (Sculley et al., 2015, Hardt et al., 2016).

**Compare observation opportunities and measurement error separately across subgroups.** Where group membership is reliable and its use is permitted, apply common eligibility rules. Compare $C_G$, full and reduced availability, label confirmation and fallback rates. Where independent references exist, compare signed and absolute errors under similar operating conditions and value ranges to distinguish systematic shifts from error magnitude. Report effective denominators, independent entities and uncertainty. If references exist only for selected cases, restrict conclusions accordingly. Similar coverage alone cannot establish comparable accuracy.

### 3.6 Use discriminating evidence to revise hypotheses

For a promising direction, state the main explanation and the alternative most likely to change the decision. Examine conditions under which the two predict different observations. If the difference moves with collection rules, investigate observation procedures. If it recurs only at a particular stage, limit the candidate to that stage. If the explanations always agree on observable predictions, preserve the observable relationship and defer embedding a disputed explanation in the formula.

**Record the origin and timing of the hypothesis.** Mark comparisons, directions or shapes specified before examining the relevant development outcomes as prespecified. Mark findings selected through stratification, windows, thresholds or error analysis as exploratory. Even with a prior domain rationale, a subgroup or threshold chosen afterward remains exploratory.

> [Origin and date] Under [conditions], given [common inputs], [property or relationship] may further affect [required output]. The evidence is [observations available by the cutoff]. If [counterevidence or failure condition] holds, [revise or defer the proposal].

For a fixed transformation, identify the relationship the model may struggle to learn from the original inputs. Specify how to compare explicit computation with learning from those same observations. Without labels, check structure, measurement and availability. Leave predictive value open.

Repeatedly inspecting development results and revising candidates can inflate performance estimates for the selected design even if the final test set remains untouched (Blum & Hardt, 2015). Record the main subsets and transformations explored and the reasons for selection. Fix the definitions of exploratory findings before checking them on an unused development batch or a later period. Retain the exploratory qualification if no independent data remain. For formal significance testing, provide the validation team with the scope of the search to account for multiple comparisons.

Use [Chapter IX, §§1–2](../fitting/scope.md#1-separate-prediction-time-information-from-fitting-data) to restrict fitting data when estimating references, transformations or screening rules.
