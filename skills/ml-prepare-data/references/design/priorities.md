# Prioritize feasible features and decide when to stop

Chapter I · [§§1–2](evidence.md) · [§3](exploration.md) · [§§4–5](representation.md) · §6 · [Sources](#references)

## 6. Select the initial inputs and define when to reconsider them

Exclude designs that violate task constraints before ranking feasible alternatives. The initial design should cover the required requests and identify which decision the next comparison can change. If the existing inputs suffice, proceed to modeling without additional feature calculations.

### 6.1 Estimate incremental value and stability over time

For each family, specify which requests could benefit and what limitation it addresses. Identify the missing facts a new source supplies, the relationship an explicit transformation makes easier to express or the detail and dependencies a replacement can remove. For inputs serving few requests, quantify those requests' weight in the task loss.

**Distinguish gains when a feature is available from gains for the complete design.** If the task averages losses over requests, fix the evaluation population. Let $A$ be the event that the family meets the conditions for the whole request under [§1.3](evidence.md#13-measure-availability-across-the-full-population) and $A^c$ its complement. Let $L_0$ and $L_1$ denote losses on the same request for the original design and the new design including fallback. For $0<P(A)<1$, the expected improvement is

$$
E[L_0-L_1]
=P(A)\,E[L_0-L_1\mid A]
+P(A^c)\,E[L_0-L_1\mid A^c].
$$

Use the same request population for $P(A)$ and both conditional expectations. For a family restricted to a subgroup, include out-of-scope requests in $A^c$ when assessing overall performance. Neither availability within the subgroup nor the output-level fraction $C_G$ gives $P(A)$ in general. If the original procedure and loss remain unchanged on $A^c$, the second term vanishes. Examine it when only some outputs use fallback, a shared model has been retrained or waiting incurs a loss.

Specify the loss for timeouts and incomplete requests in advance. If this is infeasible, report completion and performance on completed requests separately. The latter cannot establish performance on all requests.

For fixed task weights, apply the same weighting scheme throughout. For metrics that do not decompose over requests, retain the complete evaluation unit. Multiplying a local metric by coverage cannot replace an overall comparison. Before gains can be estimated, check coverage of requests for which errors are costly.

**Assess stability over time separately.** For long-lived features, identify a comparable reference period and periods when changes are likely.

1. Check operational definitions, versions, units, collection procedures and delays in availability. Repair mappings or isolate incompatible versions if meanings changed.
2. Compare similar seasons or operational stages. Examine distributions, unknown codes, counts of valid references and rates of full and reduced availability by group. Check whether changes in population composition explain aggregate shifts.
3. Once outcomes have matured, reassess differences in loss relative to the baseline, errors in key subgroups and relevant calibration measures over a common range of values. Limit use or keep an alternative if gains occur only in a particular version or stage.

After detecting distribution shift, determine whether it affects prediction (Rabanser et al., 2019). Outcomes conditional on the inputs can change even when the input distribution remains stable. Record the reference period, monitoring signals, triggers and responses. Base thresholds on historical variation, independent sample size and tolerable task loss.

### 6.2 Verify the conditions for use and specify fallbacks

**Permitted uses and dependencies.** Check access for training, prediction and auditing separately. Trace restrictions through derived representations, automatic crosses, external services and upstream models. If individual decisions require explanation, retain traceability to records permitted at the time. When replacing a system, determine whether its scores, reviews and retrospective entries will still arrive in time.

**Proxies for restricted attributes.** Removing the restricted field can leave location, device, time and interaction features that jointly reveal it. First check whether candidate inputs carry that information. Then examine whether the predictor uses it (Datta et al., 2017).

- With reliable group data authorized for audit, compare out-of-sample predictions of the restricted attribute from common inputs alone, candidate features alone and both together. Compare against predictions based on group proportions and inspect subgroup errors. Incremental gain alone can miss a strong proxy already present in the common inputs.
- Trace strong signals to fields, combinations or fallback branches. Compare actual predictions, subgroup errors and fallback rates before and after removal, coarsening or replacement. Recheck measurement differences under [§3.5](exploration.md#35-investigate-observation-selection-and-intervention). Predictability warrants investigation. A single test can neither establish actual proxy use nor rule out risk.
- Manage audit-only fields separately. If authorization, reliable groups or evidence are missing, document what could not be verified and refer the issue to the responsible party under project rules. Do not substitute inferred groups for observed membership.

**Timing and versions.** Distinguish the period described by a record, when a particular version became available to the prediction system and the entity and period to which it applies. Reconstruct what was available by the cutoff before assessing applicability. A plan can concern the future. An actual event may become visible much later. With only retrospectively revised values, occurrence time alone cannot establish availability for old requests (Kapoor & Narayanan, 2023).

**Maturity of historical outcomes.** Before using an outcome as known, confirm that it met the adjudication criteria by the current cutoff. Compare final event proportions across comparable cohorts with complete follow-up and reporting. For recent evidence, separate confirmed events, pending cases and elapsed observation time. Alternatively, use a shorter, fully observed horizon and document the change of target (Chapelle, 2014).

A return within 30 days of purchase can be confirmed on day 5. Nonreturn usually cannot. Assuming confirmed returns are irrevocable, coding every pending case as a nonreturn gives only a lower bound on the final proportion. Restricting analysis to resolved cases can overrepresent early returns. Define the final proportion by sales cohort separately from the volume of returns recently received. See [Chapter VI, §6.4](../history/gaps.md#64-distinguish-occurrence-confirmation-and-the-population-underlying-historical-rates) for outcome confirmation, populations and bounds.

**Values available in practice.** For the same requests, compare the source items, members, versions, fitted state and update times in offline replay and the intended prediction path. Compare contributors before results. Even if sampled values agree, identify when different sources could produce different results. See [Chapter XI, §§3.1–3.2](../computation/comparison.md#31-choose-a-comparison-before-deciding-whether-values-should-agree) for replay and consistency checks.

| Condition at prediction | Behavior to specify |
|---|---|
| New entity without history | Use available attributes, plans or peer references. Check training support for this stage. |
| Complete observation with no events | Count zero. With no opportunities, a proportion per opportunity remains undefined. |
| Missing measurements, incomplete coverage or inadequate quality | Check minimum conditions under [§1.3](evidence.md#13-measure-availability-across-the-full-population). Supply scope and status with any usable part or switch inputs. Retain the original family's availability status. |
| Upstream delay, timeout or incompatible version | Define the validity period and compatibility of earlier values or switch to verified backup inputs and model. |
| Indispensable evidence missing | Delay, refer or abstain according to task rules. If an answer is mandatory by a deadline and no fallback qualifies, this design cannot serve the task alone. |

Fallback conditions must be observable at prediction. Verify each branch's inputs and model. Include waiting, switching and backup calculations in the deadline. Record availability at the cutoff separately from execution timeouts and fallback use. Account for all requests, including late and incomplete ones.

### 6.3 Estimate incremental and avoidable costs

Trace the reads and calculations common inputs already require, then identify the work each new family adds. Several outputs can share a read or encoding. Removing one column saves the full cost only if no remaining output needs that operation. Z. Xu et al. (2012) incorporate feature extraction costs into prediction budgets.

| Cost | Quantities for estimation | Decision to check |
|---|---|---|
| Sources and storage | Data scanned and transferred, historical versions, state per entity | What already exists, what must be added and what a replacement can eliminate |
| Updates and recomputation | Refresh frequency, entities affected per change, cost per calculation | What is reusable and how much late corrections or encoder upgrades invalidate |
| Training and search | Example count, dimensionality, sparsity, intermediate results and repeated fits | Whether full extraction must be repeated and whether peak memory and total training cost fit the budget |
| Prediction | Candidates per request, accesses, work per entity or pair | What can be precomputed and what requires both entities and target conditions |

For throughput, total the work per request by resource and compare it with available capacity to identify bottlenecks. For response time, follow the dependencies the request must wait for. Parallel work can shorten waiting while still consuming resources. Before moving expensive work after screening, check whether screening would exclude entities identifiable only through that work.

For tail latency, measure end-to-end times per request under the target load and compute the required percentile over those times. Include queuing, batching, cache misses, timeouts and fallback. Different requests can be slow at different stages. The sum of stage-specific 99th percentiles generally differs from the end-to-end 99th percentile (Dean & Barroso, 2013).

### 6.4 Establish common inputs and prioritize comparisons

1. **Establish the common inputs.** Use verified inputs available on time in a form the model can use, with necessary fallbacks. Reuse existing measures together when they jointly meet the requirements. Otherwise construct a basic representation covering the required requests.
2. **Resolve shared uncertainties first.** Check any historical version, comparable reference or upstream service on which several families depend. If a condition fails, revise the scope for the affected families together.
3. **Prioritize missing distinctions.** Favor reliable observations that distinguish cases important to the outcome but hard to separate with common inputs. Among similar sources of evidence, favor coverage of key subgroups, temporal stability and low incremental cost. Compare complementary families together when they have meaning only in combination.
4. **Match the comparison to the decision.** For explicit computation, hold original data, versions, request scope and model conditions fixed. For a new source, compare performance where both designs have usable inputs, then assess fallback use and loss across all required requests. Simultaneous changes to source, representation and model support a comparison of complete designs only.

**When one forecast issued at a common cutoff covers several targets, align inputs separately to each target.** A weekly forecast issued after a store closes on Sunday uses information available at Sunday's cutoff for all seven days. Friday's published opening schedule can inform Friday's prediction. Thursday's actual footfall cannot. To test explicit alignment, add a same-weekday reference and count of valid days for each target using the same daily history. Extending the history changes the information range. Reissuing the forecast after closing on Thursday changes the prediction time.

Identify the first two input sets to compare, what they share and what result would change the choice. Use [Chapter X, §§1.1–1.3](../selection/search.md#11-start-with-the-decision-the-comparison-can-change) to specify the change, its acceptance criteria and a comparable baseline. Record how the hypothesis arose, which alternatives were explored and what evidence remains independent. Reuse an applicable validation assessment. For unresolved questions about partitioning, comparison design or interpretation, use the [validation handoff](../cooperation.md#eligibility-and-evaluation).

### 6.5 Decide when to retain existing inputs or seek more evidence

| Finding | Current decision | Reconsider when |
|---|---|---|
| The representation retains necessary distinctions the model can use directly. | Keep it. Complete alignment, availability and interface checks. | A relationship is consistently missed or a new model struggles to express it. |
| Original quantities suffice and simplification lacks support. | Retain them. Defer fixed thresholds, groupings or a single summary. | A reliable boundary emerges or simplification demonstrably reduces a material cost. |
| A promising candidate lacks a condition for use. | Retain the feasible design. Identify affected entities and reasons for deferral. | Versions become recoverable, key combinations gain support or a dependency becomes affordable. |
| All available records coincide for states that must be distinguished. | State the limit. Seek observations, change prediction conditions or revisit requirements. | A source distinguishes the states before the cutoff or the task permits a coarser distinction. |

The first three decisions can yield identical initial inputs but different follow-up actions. The fourth concerns feasibility. Flag any gap affecting a mandatory output for which no fallback qualifies.

### 6.6 Record and review the initial design

Record the task and common inputs once. Document the following decisions for each family whose features are computed or compared together or require a common fallback. Assign review responsibilities according to the project. One person can cover several roles. Identify reviewers, evidence locations and open checks. Reference existing specifications where applicable.

| Review item | What to record | Evidence for acceptance | Suggested reviewers |
|---|---|---|---|
| Task and reference | Entity, trigger, cutoff, target period, output and common inputs | Requests and required outputs can be reconstructed. Label adjudication and maturity are clear. | Operations or domain specialists, modelers |
| Hypothesis and evidence | Prespecified or exploratory status, date, scope examined and other explanations | The missing distinction is explicit. Exploratory rules have a stated independent verification status. | Domain specialists, modelers |
| Sources and coverage | Versions, permissions, minimum conditions, full and reduced coverage | Denominators include failed retrievals. Request and output coverage have separate checks. | Data and operations teams |
| Measurement and proxy risk | Subgroup coverage, error against references, restricted attributes and audit scope | Scope, differences and actions are clear. Unverified issues are listed separately. | Domain specialists, modelers, audit leads |
| Representation and responsibilities | Units, references, order, originals, fixed and learned parts | Inputs and expected results illustrate distinctions, invariance and corresponding transformations. | Modelers, domain specialists |
| Stability over time | Volatile dependencies, reference period, signals and triggers | Changes in definition, distribution and performance on mature outcomes can be distinguished. Assign a reviewer. | Data team, modelers |
| Replay and fallback | Versions, retrieval deadline, cold start, missingness, timeouts and backup models | Inputs can be checked at the same cutoff. Each branch can be identified and executed. Failures are recorded. | Data and platform teams, modelers |
| Resources and constraints | Dependencies, avoidable costs, update volume and deadlines | Shared costs count once. Estimates and measurements are distinguished. | Platform and data teams |
| Decision | Retain, add, replace, defer or acquire more data, with comparator | State what changes and what evidence would reverse the choice. | Operations team, modelers |

Attach a few verifiable source records and expected inputs. Report unverified predictive gains as hypotheses. Report established conditions of use and representation properties as findings.

#### Example record for seven daily footfall forecasts per store

The following constructed data check the calculation and fallback in [§6.4](#64-establish-common-inputs-and-prioritize-comparisons). The values and thresholds serve only this check. Verify them on project data before adoption.

| Review item | Initial decision | Reviewer |
|---|---|---|
| Task and reference | Each store uses a Sunday 22:00 cutoff after closing and delivers seven daily footfall forecasts for the following week by 22:15. Use the reconciled daily count as the label. Keep it pending until reconciliation. | Operations |
| Hypothesis and comparison | Prespecified. Explicit weekday alignment may reduce the need for a tree model to learn the same relationship separately for each target day. The baseline uses daily counts, opening and coverage status for 28 calendar days, target calendar information and published opening plans. Add only weekday references and valid-day counts. Keep history, examples and fitting method unchanged. | Domain specialists, modelers |
| Source and representation | The 28 days include the current Sunday. For each target, use the four previous occurrences of its weekday. Include only dates confirmed open with complete, available counts. Return median footfall and valid-day count $n$. Include confirmed zero counts on open days. | Data team, modelers |
| Availability and fallback | With $n=4$, the reference is fully available. With $n=2$ or $3$, it is usable with reduced information and the model reads $n$. For $n<2$, omit the reference and use the baseline model for that day. Deliver all seven forecasts. | Operations, modelers |
| Measurement and stability | Compare counter errors against manual counts, reduced availability and fallback rates separately for new and established stores. Use comparable trading weeks before a counter update as the reference. Recheck after each version change and disable incompatible references. Use store totals only, with no individual customer records. | Operations and data teams |
| Cost and decision | Reuse the same 28 days without adding a source. Compare mean absolute error over all seven days per request, including fallback days. Check timely completion, holidays and new stores separately. Defer wider use if only the old counter version benefits. The time required for both models and fallback remains to be measured. | Modelers, platform team |

Suppose the valid-day counts are $(4,4,3,4,2,4,1)$ from Monday to Sunday. The table lists three checks with historical dates ordered from most to least recent.

| Target | Four prior occurrences of that weekday | Expected inputs and behavior |
|---|---|---|
| Monday | 80, 90, 110, 120 | $n=4$, median 100, fully available |
| Friday | 80, 120, late report of 160, closed | $n=2$, median 100, reduced availability. Replaying the original request after the 160 arrives leaves the result unchanged. |
| Sunday | Open with a confirmed count of 0, missing report, closed, missing report | $n=1$, reference unavailable. Use the baseline. Count the valid zero and exclude missing reports and closures. |

Four outputs have full availability, two have reduced availability and one lacks a usable reference. Thus $C_G=6/7$. The request fails an all-seven-days coverage requirement for the family. If all six enhanced forecasts and the baseline Sunday forecast arrive by 22:15, record an on-time completion with partial fallback.

## References

### Domain knowledge, measurement and predictive evidence

- Barnett, A. G., van der Pols, J. C., & Dobson, A. J. (2005). [Regression to the mean: What it is and how to deal with it](https://doi.org/10.1093/ije/dyh299). *International Journal of Epidemiology*, 34(1), 215–220.
- Blum, A., & Hardt, M. (2015). [The Ladder: A Reliable Leaderboard for Machine Learning Competitions](https://proceedings.mlr.press/v37/blum15.html). ICML.
- Clark, T. G. et al. (2003). [Survival Analysis Part I: Basic concepts and first analyses](https://doi.org/10.1038/sj.bjc.6601118). *British Journal of Cancer*, 89(2), 232–238.
- Gneiting, T. (2011). [Making and Evaluating Point Forecasts](https://doi.org/10.1198/jasa.2011.r10138). *Journal of the American Statistical Association*, 106(494), 746–762. [Open manuscript](https://arxiv.org/abs/0912.0902)
- Guyon, I., & Elisseeff, A. (2003). [An Introduction to Variable and Feature Selection](https://www.jmlr.org/papers/volume3/guyon03a/guyon03a.pdf). *Journal of Machine Learning Research*, 3, 1157–1182.
- Jacobs, A. Z., & Wallach, H. (2021). [Measurement and Fairness](https://doi.org/10.1145/3442188.3445901). FAccT. [Open manuscript](https://arxiv.org/abs/1912.05511)
- Kerrigan, D., Hullman, J., & Bertini, E. (2021). [A Survey of Domain Knowledge Elicitation in Applied Machine Learning](https://doi.org/10.3390/mti5120073). *Multimodal Technologies and Interaction*, 5(12), 73.
- Militello, L. G., & Hutton, R. J. B. (1998). [Applied cognitive task analysis (ACTA): A practitioner’s toolkit for understanding cognitive task demands](https://doi.org/10.1080/001401398186108). *Ergonomics*, 41(11), 1618–1641. [Full text](https://web.mit.edu/16.459/www/Militello98.pdf)
- Tukey, J. W. (1980). [We Need Both Exploratory and Confirmatory](https://doi.org/10.1080/00031305.1980.10482706). *The American Statistician*, 34(1), 23–25.

### Representations, feature construction and model capabilities

- Cohen, T., & Welling, M. (2016). [Group Equivariant Convolutional Networks](https://proceedings.mlr.press/v48/cohenc16.html). ICML.
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). [Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?](https://proceedings.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html). NeurIPS Datasets and Benchmarks.
- Kanter, J. M., & Veeramachaneni, K. (2015). [Deep Feature Synthesis: Towards Automating Data Science Endeavors](https://doi.org/10.1109/DSAA.2015.7344858). IEEE DSAA. [Full text](https://groups.csail.mit.edu/EVO-DesignOpt/groupWebSite/uploads/Site/DSAA_DSM_2015.pdf)
- McElfresh, D. et al. (2023). [When Do Neural Nets Outperform Boosted Trees on Tabular Data?](https://proceedings.neurips.cc/paper_files/paper/2023/hash/f06d5ebd4ff40b40dd97e30cee632123-Abstract-Datasets_and_Benchmarks.html). NeurIPS Datasets and Benchmarks.
- Rendle, S. (2010). [Factorization Machines](https://doi.org/10.1109/ICDM.2010.127). ICDM. [Full text](https://cseweb.ucsd.edu/classes/fa17/cse291-b/reading/Rendle2010FM.pdf)
- Sclar, M. et al. (2024). [Quantifying Language Models’ Sensitivity to Spurious Features in Prompt Design or: How I Learned to Start Worrying about Prompt Formatting](https://arxiv.org/abs/2310.11324). ICLR.
- Xu, Y. et al. (2020). [A Theory of Usable Information Under Computational Constraints](https://arxiv.org/abs/2002.10689). ICLR.
- Zaheer, M. et al. (2017). [Deep Sets](https://proceedings.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html). NeurIPS.
- Zhang, T. et al. (2023). [OpenFE: Automated Feature Generation with Expert-level Performance](https://proceedings.mlr.press/v202/zhang23ay.html). ICML.

### Data availability, selection bias and engineering costs

- Breck, E. et al. (2019). [Data Validation for Machine Learning](https://proceedings.mlsys.org/paper_files/paper/2019/file/928f1160e52192e3e0017fb63ab65391-Paper.pdf). MLSys.
- Chapelle, O. (2014). [Modeling Delayed Feedback in Display Advertising](https://doi.org/10.1145/2623330.2623634). KDD.
- Datta, A. et al. (2017). [Proxy Non-Discrimination in Data-Driven Systems](https://arxiv.org/abs/1707.08120). arXiv:1707.08120.
- Dean, J., & Barroso, L. A. (2013). [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/). *Communications of the ACM*, 56(2), 74–80.
- Hardt, M. et al. (2016). [Strategic Classification](https://doi.org/10.1145/2840728.2840730). ITCS. [Open manuscript](https://arxiv.org/abs/1506.06980)
- Kapoor, S., & Narayanan, A. (2023). [Leakage and the Reproducibility Crisis in Machine-Learning-Based Science](https://doi.org/10.1016/j.patter.2023.100804). *Patterns*, 4(9), 100804. [Open manuscript](https://arxiv.org/abs/2207.07048)
- Lakkaraju, H. et al. (2017). [The Selective Labels Problem: Evaluating Algorithmic Predictions in the Presence of Unobservables](https://doi.org/10.1145/3097983.3098066). KDD.
- Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). [Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift](https://papers.neurips.cc/paper_files/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html). NeurIPS.
- Sculley, D. et al. (2015). [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf). NeurIPS.
- van Geloven, N. et al. (2020). [Prediction meets causal inference: The role of treatment in clinical prediction models](https://pmc.ncbi.nlm.nih.gov/articles/PMC7387325/). *European Journal of Epidemiology*, 35(7), 619–630.
- Xu, Z., Weinberger, K. Q., & Chapelle, O. (2012). [The Greedy Miser: Learning under Test-Time Budgets](https://icml.cc/2012/papers/592.pdf). ICML.
