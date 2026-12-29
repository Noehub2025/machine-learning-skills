# 5. Decide how far to trace the effects of a change

## 5.1 Establish the scope of a change before tracing use

First ask **what changed for which object, from what time, and for which uses**. [Chapter III §4](../delivery/versions.md#4-determine-which-version-remains-valid) distinguishes supplementation, replacement, and withdrawal. Data provenance standards also distinguish derivation from another item, revision of the original, and invalidation time. Knowing that one version derives from another cannot settle whether the earlier version remains usable. [41]

| Change | First fact to check | Unsupported inference |
|---|---|---|
| Additional explanation or evidence | Does the addition change the population, qualifications, or grounds for confidence in the original finding? | An unchanged value removes the need to notify anyone who relied on the earlier interpretation. |
| A designated replacement | Which fields, objects, periods, and users does it cover? When does it take effect for open requests? | The most recently generated version supersedes all historical results. |
| Withdrawal or suspension of use | Does it prohibit new use from now on, or has a defect at the time of earlier use been established? | Withdrawal revokes instructions already issued, or every historical use violated the terms. |
| Only a receipt or use record arrives | Which operation does the record cover? When did it occur and when did it become visible? | Evidence arriving today establishes that the action occurred today or that proof was supplied on time. |

Keep the original decision and its basis. If later evidence establishes an input error, distinguish the judgment supportable at the time from a fresh judgment using corrected facts. If new acceptance terms cover only requests arising after their effective date, retain the original rules for earlier requests still open. When adding later evidence, indicate which finding it can change.

**What happens to work in progress during a version change?** Check separately the delivery terms still in force, the active process, the model and data actually used, and approval for a particular result. A workflow system can bind a running instance to a deployed version while independent activities use other versions. Migrating an instance to a new process may leave existing jobs and input values intact. [42, 43] For each step spanning the change, specify which approach applies.

| Approach | Conditions | Checks at handover |
|---|---|---|
| Keep the original version through closure | The version remains authorized, required dependencies can remain available through closure, and original results remain valid at subsequent use. | Record the fixed combination of versions. Check what resumptions, retries, human reviews, and independent calls actually read. Current permissions and deadlines still govern continued work. |
| Migrate at a specified step | The recipient and authorizing party accept the scope of migration. Each pending item, completed activity, and external effect can be mapped to the new version. | Identify the transition point and successor. List reusable results, inputs to recompute, and approvals to renew. Check jobs still running under the earlier version and late receipts to avoid duplicate execution. |

Different steps may use different approaches. Check compatibility where versions meet. If use of the old version is prohibited and evidence for migration is inadequate, pause the affected action, retain outstanding duties, and arrange referral as agreed. A change of processing version alone leaves the original request’s acceptance rules intact.

## 5.2 Find potentially affected work, then establish actual dependencies

A machine learning result can reach other work through live calls, batch files, caches, exported lists, manual excerpts, or training material. Some users outside formal interfaces may be unregistered. Data problems may emerge only during later labeling, updates, or evaluation. [44, 45]

**Trace forward from the change and back from consequential decisions.** Identify the deliveries, users, and subsequent activities directly supplied by the changed item. Then trace the actual sources of actions, formal approvals, affected objects, and findings that must be covered. Where the two accounts disagree, first check for unregistered uses, incorrect version links, and unrecorded handovers.

| Evidence | Supported finding | Next step |
|---|---|---|
| The definition allows use. | The work may be affected. | Check the actual route, version, and objects covered this round. |
| A party obtained the result or had access. | There was an opportunity for use. | Check reading, forwarding, or automatic consumption. Access alone cannot establish adoption. |
| A calculation, filter, approval, or action used the result. | Actual use occurred. | Identify the particular part used and which properties matter downstream. |
| The change affected the basis for a later decision, or current evidence no longer supports it. | Review the decision or obtain more evidence. | Consider consequences and authority when deciding whether to suspend use, recompute, renew approval, notify, or remedy. |
| Evidence rules out an effect on whether the work should proceed, its objects, and its required basis. | Review can end along this relationship. | Record the grounds and limits. Check other routes and any independent duty to notify. |

Process metadata can identify data and models used and results produced in one execution. More detailed provenance can identify rows, columns, or cells involved in data preparation. Both depend on the scope of collection. [46, 47] Sampling, filtering, lost records, delayed reporting, and narrow queries can also leave gaps in traces. [48] Before treating a fruitless search as evidence of nonuse, establish that this kind of use would necessarily leave a record that could still be linked and retrieved. Otherwise retain the potentially affected populations, versions, and periods for data audit to verify.

**Look beyond objects present in the old result.** Even a field omitted from delivery can affect filtering, joins, grouping, ranking, or branch choice. [49] After a correction to candidate eligibility, reconstruct the affected pool of competitors. Previously unselected candidates may enter and selected candidates may lose their places. Checking only the intersection of the two lists misses precisely these changes.

## 5.3 Reassess values, decisions, and the basis for evaluation separately

**1. If the format remains compatible, does the meaning?** A result may still parse after a change to defaults, units, category order, forecast period, or interpretation of a score. Interface specifications distinguish compatibility in transmission from compatibility in meaning. [50] If the task requires a probability, an order-preserving transformation may lose the probability interpretation. Even when only order matters, check the candidate pool, ties, and cutoff rules.

**2. Do individually usable results still work together?** In similarity retrieval using fixed representations, one side of the comparison is the current query and the other is a stored representation. If only one side changes, verify that the mixed versions still support the agreed similarity comparison. Equal vector dimensions establish only that certain operations can run. Tests of the complete old and new combinations leave the mixed combination untested. Research on backward compatibility of representations treats comparability across versions as a distinct question. [51] When evidence for the required combination is missing, identify the retrieval results needing review before asking solution design how to proceed.

**3. Does a downstream model depend on the earlier relationship between scores and outcomes?** In a cascade, predicted probabilities, bin identifiers, or labels from an upstream model may serve as downstream features or as a starting point for correction. The downstream model may have learned to compensate for a systematic bias. Correcting that upstream bias alone can cause a second adjustment for the same bias even when the field, prediction target, and unit stay unchanged. [44]

1. **Which decisions depend on the old version?** Ask whether the same requests would cross a bin boundary or decision threshold, change rank or follow a different review route if the upstream output alone changed. Keep eligibility, available information, downstream version and rules fixed for this question. Similar aggregate distributions can hide changes for individual objects.
2. **Which claims still have evidence?** A change in score frequencies alone cannot establish miscalibration. For comparable populations, look for checks that use the same score ranges across versions. Within each range, check the number of observations and compare the mean predicted probability with the observed event rate. Examine upstream and final probabilities separately, especially near decision thresholds and in important groups. Previous evidence does not automatically cover the new combination. [52, 53]
3. **Who should review the gap?** Give `ml-design-validation` the affected uses and versions. Ask whether the evidence supports the required probability interpretation, discrimination and final decisions. If the mapping alone is in doubt, take an unresolved choice of calibration method to `ml-design-approach`. If a transformation erased a distinction, consult `ml-prepare-data`. Refer changed model relationships or lost ranking quality to the model specialist. The specialists determine whether to recalibrate or retrain and keep fitting records separate from independent evaluation. Retain official thresholds until an authorized change.

**4. Does an unchanged decision leave every other use unchanged?** A binary decision at a fixed threshold can stand if the corrected and original values provably fall on the same side and the boundary rule, exceptions, and authority remain unchanged. If the score also controls queue order, explanations to recipients, sampling for review, or later allocations, trace each use. Research on model updates reports cases where total errors decline but some previously correct decisions become wrong. [54] Check aggregate results, the objects whose decisions changed, and whether actions already in effect can still be corrected.

**5. Which requests reach later stages, and which candidates compete within each request?** Suppose one hit suffices for success. Let $C$ mean at least one initial candidate in this round meets the hit criterion, and let $H$ mean the final delivered list contains at least one hit. Use the same requests, weights, and hit definition for both probabilities. If later stages can select only from the initial candidates and $\Pr(C)>0$, then

$$
\Pr(H)=\Pr(C)\Pr(H\mid C).
$$

This follows because $H$ requires $C$. Without any qualifying initial candidate or permission to add one, a final hit is impossible. When new candidates may enter, use $\Pr(H\cap C)+\Pr(H\cap C^{\mathrm c})$ and retain the second term. If additions are prohibited and all members of a specified set must be found, the corresponding necessary condition is that all entered the initial pool.

Even an unchanged ranking model can produce different final results when the first-stage retriever changes. [55] To interpret a change in the conditional hit rate $\Pr(H\mid C)$, check two levels.

- **Across requests.** Identify requests that gained a qualifying candidate and those that lost their last qualifying candidate. Identical coverage $\Pr(C)$ can conceal a change in which requests satisfy $C$.
- **Within a request.** Even if exactly the same requests satisfy $C$, compare candidate counts, qualifying counts, deduplication, and competitor scores. Suppose items receive individual scores, there are no ties, and the top $k$ are selected. Keep the original highest-scoring qualifying item and its score. Suppose it remains the highest-scoring qualifying item after the change. If the number of nonqualifying items ahead of it rises from fewer than $k$ to at least $k$, a hit becomes a miss with no change in candidate coverage.

Tell validation which claim is at issue. A comparison of rankers requires the same requests, actual candidates, features and comparison rules for each. A comparison of complete processes must allow each process to supply its own candidates and include every original request, even when no qualifying item was retrieved.

**6. Did the consequence change, or did the opportunity to observe it change?** An earlier result may determine who receives review or an intervention and which records enter the next training round. An update can change both actual outcomes and the scope of observation. Research on selective labels and on predictions that affect later outcomes illustrates these two mechanisms. [56, 57] Trace old and new decisions, actions, and opportunities for feedback under [Chapter IV §3.2](../actions/evidence.md#32-separate-changes-in-outcomes-from-changes-in-observation-and-delays-in-feedback) and [Chapter IV §3.3](../actions/evidence.md#33-does-the-original-reference-still-apply-once-people-use-the-prediction). Even a change to one selection rule calls for identifying which historical comparisons, correction relationships, and later updates remain supported. If only feedback arrival time changed, check which updates and evaluations it reached. Preserve the original account of information visible at decision time.

## 5.4 When to retain a finding and when to extend the review

Dependency analysis identifies inputs that could influence a result. Conservative analysis can include routes that had no effect in this instance. In incremental computation, recalculation can sometimes stop when a step passes the same result downstream after recomputation. [58, 59] For the user, equivalence also depends on meaning, permission, validity period, and approval.

Check three conditions along each relationship. The first two permit stopping recalculation along that route. Ending review for the use also requires the third. Record which effects have been ruled out and why.

1. **The scope of dependence is known.** Identify the fields, applicable objects, process conditions, and version relationships the use requires. Rule out any changed part bypassing this check and entering a later decision directly.
2. **The required properties still hold.** Check the effects of the earlier result and the rules that apply in its absence. If a correction restores eligibility to previously excluded objects, investigate work that never started for them. Establish that the relevant properties passed downstream are unchanged or that the changes fall within the tolerances of every later use. Even locally acceptable errors can accumulate or move a later result across a decision boundary. When removing one piece of evidence leaves another sufficient combination, verify that the combination was available at the required time. After a model change or migration of work in progress, check the actual combination. Separate approvals for the old and new versions cannot establish its suitability.
3. **No separate duty has arisen.** A change of version, withdrawal, or earlier external effect may require notice, renewed review, new approval, or a remedy. Keep those duties open separately after the computational check ends.

**Local judgments and approval of a complete version can have different scopes.** A judgment about one passage may remain sound while approval of the full document covers only the original version. Engineering systems offer several rules for earlier approvals, including dismissal after a change in the reviewed differences or separate approval of the latest change. [60] Establish the applicable agreement with the responsible party. If approval of the whole version lapses, retain supported local checks and seek fresh approval of the whole.

When replacement is known but use of the earlier version is unclear, first address imminent actions that would be hard to reverse. Identify who has authority to notify recipients, suspend action, or refer the case and what should trigger each response. Preserve every part of the scope still potentially affected. If one route has no effect but another can carry the same change downstream, continue along the other route. For effects already realized, distinguish the extent to which the parties can correct content, restore state, and compensate for losses.

## Sources

[41] W3C (2013). [PROV-DM: The PROV Data Model](https://www.w3.org/TR/prov-dm/). *W3C Recommendation*, §§5.1.8, 5.2.1, and 5.2.2.

[42] Temporal Technologies. [Worker Versioning](https://docs.temporal.io/worker-versioning). *Temporal Documentation*, “Pinned Workflows” and “Activity behavior across versions.”

[43] Camunda. [Process instance migration](https://docs.camunda.io/docs/8.8/components/concepts/process-instance-migration/). *Camunda 8 Docs*, v8.8, “Jobs, expressions, and input mappings.”

[44] Sculley D, Holt G, Golovin D, et al. (2015). [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html). *NeurIPS*, 28, “Unstable Data Dependencies,” “Undeclared Consumers,” and “Feedback Loops.”

[45] Sambasivan N, Kapania S, Highfill H, et al. (2021). [“Everyone wants to do the model work, not the data work”: Data Cascades in High-Stakes AI](https://doi.org/10.1145/3411764.3445518). *CHI ’21*, downstream effects of data problems.

[46] TensorFlow. [ML Metadata](https://www.tensorflow.org/tfx/guide/mlmd). *TFX Guide*, executions, artifacts, and provenance.

[47] Chapman A, Missier P, Simonelli G, et al. (2021). [Capturing and Querying Fine-grained Provenance of Preprocessing Pipelines in Data Science](https://doi.org/10.14778/3436905.3436911). *Proceedings of the VLDB Endowment*, 14(4), 507–520.

[48] OpenTelemetry Authors. [Traces Data Model](https://opentelemetry.io/docs/specs/otel/trace/data-model/). *OpenTelemetry Specification*, release candidate, “Partial and incomplete traces.”

[49] OpenLineage. [Column Level Lineage Dataset Facet](https://openlineage.io/docs/1.53.0/spec/facets/dataset-facets/column_lineage_facet/). *OpenLineage Specification*, v1.53.0, direct and indirect effects.

[50] Google (2019). [Backwards compatibility](https://google.aip.dev/180). *API Improvement Proposals*, AIP-180, interface and semantic compatibility.

[51] Shen Y, Xiong Y, Xia W, et al. (2020). [Towards Backward-Compatible Representation Learning](https://doi.org/10.1109/CVPR42600.2020.00640). *CVPR*, 6367–6376.

[52] Guo C, Pleiss G, Sun Y, et al. (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). *ICML*, PMLR 70, 1321–1330, §§2 and 4.

[53] Ovadia Y, Fertig E, Ren J, et al. (2019). [Can You Trust Your Model’s Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html). *NeurIPS*, 32, predictive uncertainty under distribution shift.

[54] Yan S, Xiong Y, Kundu K, et al. (2021). [Positive-Congruent Training: Towards Regression-Free Model Updates](https://doi.org/10.1109/CVPR46437.2021.01407). *CVPR*, 14299–14308.

[55] Lu J, Hall K, Ma J, et al. (2024). [HYRR: Hybrid Infused Reranking for Passage Retrieval](https://aclanthology.org/2024.lrec-main.748/). *LREC-COLING*, 8528–8534, Table 3.

[56] Lakkaraju H, Kleinberg J, Leskovec J, et al. (2017). [The Selective Labels Problem: Evaluating Algorithmic Predictions in the Presence of Unobservables](https://doi.org/10.1145/3097983.3098066). *KDD*, 275–284.

[57] Perdomo JC, Zrnic T, Mendler-Dünner C, Hardt M (2020). [Performative Prediction](https://proceedings.mlr.press/v119/perdomo20a.html). *ICML*, PMLR 119, 7599–7609, §§1 and 2.

[58] Cheney J, Ahmed A, Acar UA (2011). [Provenance as Dependency Analysis](https://doi.org/10.1017/S0960129511000211). *Mathematical Structures in Computer Science*, 21(6), 1301–1337.

[59] Mokhov A, Mitchell N, Peyton Jones S (2020). [Build Systems à la Carte: Theory and Practice](https://doi.org/10.1017/S0956796820000088). *Journal of Functional Programming*, 30, e11, §2.3.

[60] GitHub. [About protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches). *GitHub Docs*, options for renewed review and approval after changes.
