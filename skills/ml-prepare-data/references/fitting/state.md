# Release, update and reassess fitted state

Chapter IX · [§§1–2](scope.md) · [§§3–4](exclusions.md) · [§5](scores.md) · §§6–7 · [Sources](#references)

## 6. Distinguish training values, held-out values and deployed state

### 6.1 Retain training features separately from mappings for new requests

One feature definition can produce two artifacts. Training values preserve the estimate available under each row's exclusion rules. The fitted state for transforming new inputs may use more eligible data at finalization. Applying only the latter to the original training set generally cannot recover the out-of-fold values.

| Feature | Downstream training rows | Evaluation holdout | New requests after finalization |
|---|---|---|---|
| Shared imputation, selection or projection | Apply state learned from the current training data. | Apply the same state. | Use the finalized state paired with the downstream model. |
| Target encoding | Use an independent reference, out-of-fold mapping or time-specific estimate. | Use a mapping fitted on eligible training data and the fallback for unseen values. | Use the active production mapping or state updated on the specified schedule. |
| Upstream score | Train on eligible out-of-sample scores. | Use the refitted model or prespecified combination of fold models. | Follow the evaluated generation procedure with matching preprocessing and calibration versions. |
| Dynamic historical statistic | Use each row's cutoff and available update batches. | Advance under the same rule, incorporating only permitted feedback already received. | Read the active state first. Incorporate later feedback under the update rule. |

The scikit-learn target encoder can generate out-of-fold training values and store a full-training mapping for subsequent transformations during the same fit (scikit-learn, *Target Encoder* user guide). With default cross-validation, its stacking classifier fits the final classifier on out-of-fold base predictions and fits the base models used for new examples on the full training set. When supplied with prefitted models, it does not regenerate out-of-fold scores. Verify whether the base models trained on the outcomes of the rows receiving scores (scikit-learn, *StackingClassifier*).

**Repeat the complete training procedure if finalization expands the training set.** Records from a completed evaluation can participate only when authorized for subsequent training. Reestablish fitting eligibility, regenerate the required out-of-sample columns, fit the downstream model and construct the corresponding production state. The original evaluation pertains to the design evaluated then. Records incorporated into training can no longer provide independent evidence for the new version.

**Check reuse after a refit.** When a fitted rule changes, identify cached outputs that depend on the old rule. After reloading the new state, check that the same inputs give the expected values and fallback behavior. Check [model compatibility](#63-schedule-updates-by-the-effective-time-of-each-state) before reuse.

### 6.2 Choose between one refitted state and several retained states

**Refit on more eligible data** when the estimand remains the same, additional data can improve precision and the output retains its meaning. Category statistics may require less fallback and less shrinkage. Upstream scores can become more concentrated, more extreme or closer to true probabilities. Test the effect on downstream decisions using data excluded from the relevant fits.

**Retain fold models and combine their outputs.** Keep each branch's corresponding imputation, encoding, projection and calibration state. Determine whether to combine raw scores, probabilities, final predictions or decisions from complete models. Establish comparable scales first. When a training row receives one out-of-fold score but a new request receives the average of many models, variability and extremes can change. Retaining fold models alone cannot prevent this discrepancy.

For calibration, retain paired classifiers and calibrators per fold and average their probabilities at prediction. Alternatively, fit one calibrator to out-of-fold scores and pair it with a classifier refitted on all training data. The latter requires the relationship between score and outcome to remain sufficiently similar after refitting (scikit-learn, *Probability Calibration*). Compare both complete prediction procedures on held-out requests.

To locate discrepancies between feature versions, use identical raw inputs for requests excluded from both fits. Compare by category size, whether the entity is new, label source and fallback path. Then measure the effect on a fixed downstream model. If coordinates or meanings changed, the old downstream model can help diagnose the discrepancy. Decide on adoption by evaluating the complete refitted design.

### 6.3 Schedule updates by the effective time of each state

**Separate evaluation of a fixed state from evaluation with continual updates.** To assess fixed state throughout a holdout period, exclude that period's labels from updates. To evaluate a continually learning service, incorporate earlier outcomes after confirmation and authorization. An update may affect only requests after it takes effect. Preserve earlier recorded inputs and predictions. These procedures assess different capabilities. With delayed feedback, record prediction time, feedback arrival and learning time separately (Grzenda et al., 2020).

For simultaneous requests, generate all inputs from the state preceding the batch, then update from feedback actually received. If the service can adapt first using the full batch of unlabeled inputs, document that exception and its order. Writing back the first row's outcome for the second row in storage order can create information unavailable in the actual prediction sequence.

**Downstream dependencies determine which states can change independently.**

- Refresh evolving historical counts, confirmed outcome rates or inventory levels under the specified rule. Downstream training should reproduce comparable refresh intervals and reporting delays.
- Changes in category codes, selected columns, centers, scales or projection directions can invalidate coefficients and split thresholds even when column counts agree. Unless a known transformation preserves equivalence, refit the affected transformations and downstream model together or retain the previous versions.
- If an upstream model, prior or calibration function changes, evaluate an isolated update when the target remains unchanged and scores are comparable. If the update changes the scores appropriate for downstream training, regenerate those columns. Exclude in-sample predictions of the new model from that reconstruction.

**Release closely coupled state and model versions together.** A new vocabulary paired with an old model can assign an existing code to a different category despite matching column counts and types. Package vocabularies, scaling parameters, projections, fixed target encoding tables and their dependent models in immutable versioned bundles. Pin snapshots of large external tables in the bundle manifest. On loading, check all versions or content digests and switch the complete set only after every check passes. Use one consistent set per request. Reject mismatched combinations and retain an authorized complete previous version or use a fallback. The TensorFlow Extended (TFX) training guide illustrates exporting preprocessing with a model.

**Specify when additions, revisions and retractions take effect.** For additive statistics, reverse the original contributions of expired or revised records before adding eligible new values. Address every affected window when windows overlap. When the stored state cannot support accurate updates, recompute from eligible records or refit. Within permitted retention periods, keep the previous state and historical outputs as delivered. Distinguish information available then from subsequent revisions.

**Deleting a source record leaves derived state to address.** Define retention periods, deletion scope and refitting conditions for each state. Trace deletion requests through vocabularies, encoding tables, out-of-fold columns, indexes, caches, upstream and downstream models and rollback copies. When a record's influence on fitting must be removed, reverse its contribution or rebuild affected state. Refit models that cannot be reliably updated using the remaining eligible data. Disable restoration of versions no longer permitted. Refitting alone cannot remove disclosure risks from past releases or caches (Chourasia & Shah, 2023). See [Chapter XI, §5](../computation/reuse.md#5-trace-changes-to-affected-outputs-and-choose-how-to-recompute-them) for the dependencies to revisit after changes.

## 7. Assess whether the learned relationship still applies

### 7.1 Locate changes in inputs, state and labels

More unseen categories in production may reflect new entities, a stale vocabulary, renamed fields or a mapping that was never published. Refitting indiscriminately could adapt the model to an input fault. Reproduce earlier values for the same requests first, then investigate the possible source of the change (Zinkevich, *Rules of Machine Learning*, Zhang et al., 2023).

| Observation | First comparison | Possible action |
|---|---|---|
| Higher unseen, missing or fallback rate | Raw fields against parsed results, source versions, mapping coverage and fraction of new entities | Repair inputs or state versions. Evaluate fallback separately for genuinely new groups. |
| Feature value changes for identical input | References, weights, shrinkage, update batches and coordinate definitions across versions | Find the earliest change and decide whether downstream refitting is necessary. |
| Different share of known entities or distribution of category sizes | Group frequencies, history lengths and eligible label counts under fixed state | Estimate the effects of changes in request composition and within-group performance separately. |
| Sudden changes in outcome rate or prediction error | Confirmation rates at a common horizon, reporting delay, review channels and policy version | Check for immature outcomes or changes in how labels are obtained. |
| Different outcomes for the same feature value in comparable mature cohorts | Outcomes, errors and uncertainty by feature value, group and period | Consider updating the prior, recalibrating, revising the estimation population or refitting the system. |

**With no new labels, only some questions can be resolved.** Input distributions, lookup success rates, scores and category sizes can reveal changes in the reference population. In general they cannot determine prediction error in a new population or establish that a relationship still holds (Rabanser et al., 2019, Garg et al., 2022).

Specify assumptions for any unlabeled correction. Under label shift, the conditional input distribution given the true class must remain stable. Direct inversion of a classifier's confusion matrix to estimate new class proportions requires the original population to cover every class present in the new population and the fixed classifier's source confusion matrix to be invertible. Near-singularity amplifies sampling error (Lipton et al., 2018).

A small representative sample of genuine labels can help correct a prediction-based risk estimate. Report the sampling design and uncertainty (Zhang et al., 2026).

### 7.2 Compare outcomes with the same definition and maturity

Group requests by prediction cohort. After the required label horizon, compare outcomes with **feature values actually used at prediction**. Grouping by feedback date can concentrate quickly confirmed outcomes in earlier cohorts. Recomputing old values with today's mapping can introduce later labels into explanatory variables.

For a target encoding that estimates event probability, compare observed proportions by estimated value and eligible sample size over a common range of support. For an upstream score intended only to rank, compare ranking performance on the same candidate population. For probabilities or scores that trigger actions at a threshold, also examine calibration where applicable, errors near the threshold and their costs. Stable ranking alone cannot establish accurate probabilities.

**Separate population composition from within-group error.** Consider periods 0 and 1 and a fixed partition into mutually exclusive groups covering all requests. Let $p_{tg}$ be the share of requests in group $g$ during period $t$ and $e_{tg}$ the group's mean error under a common loss. For weighted requests, use the same weights for shares and errors. When every group has comparable results in both periods, the change in mean error $E_t=\sum_g p_{tg}e_{tg}$ satisfies

$$
E_1-E_0
=\sum_g(p_{1g}-p_{0g})e_{0g}
+\sum_g p_{1g}(e_{1g}-e_{0g}).
$$

The first term changes the shares while holding earlier group errors fixed. The second uses the new shares to weight changes in group errors. This decomposition applies to mean per-request losses. It does not apply directly to the pooled area under the receiver operating characteristic curve, the F1 score or root mean squared error.

**Overall error can rise even when both groups improve.** Suppose error rates fall from 10% and 40% to 5% and 30% in groups A and B, respectively. B's share rises from 20% to 80%. Overall error rises from $0.8\times 10\%+0.2\times 40\%=16\%$ to $0.2\times 5\%+0.8\times 30\%=25\%$. Composition adds 18 percentage points, of which within-group improvements offset 9.

**The attribution depends on the order of calculation.** Changing shares first assigns the interaction $\sum_g(p_{1g}-p_{0g})(e_{1g}-e_{0g})$ to within-group change. Changing group errors first assigns it to composition. In the same example, the latter order gives $+15$ and $-6$ percentage points for composition and within-group change, respectively. The total remains $+9$ percentage points.

When both change substantially, consider a symmetric decomposition. Replace $e_{0g}$ in the first term by the mean of the two periods' group errors and $p_{1g}$ in the second by the mean of the two shares. This splits the interaction equally (Kitagawa, 1955, Das Gupta, 1993). Report the weighting scheme. These terms describe differences without establishing their causes.

For a comparison confined to groups present in both periods, renormalize their shares within each period and restrict conclusions to that common population. For the overall difference, keep original shares, apply the identity to common groups, add current weighted errors for entering groups and subtract earlier weighted errors for departing groups. A group with requests but no labels differs from an absent group. Leave its error unknown rather than assigning zero. If only some outcomes are observable, assess whether they represent the group.

A policy can change who receives labels or alter the outcomes through intervention. Even without leakage, a relationship fitted under the old policy may fail under a new one. For important populations, seek eligible outcomes under the new policy, independent sampling or a separately justified estimate. Repeatedly updating from the model's own predictions as if they were outcomes cannot supply this evidence (Lakkaraju et al., 2017, Perdomo et al., 2020).

### 7.3 Retain, update or retire features according to the cause

**Retain the design** when inputs and state behave as expected and performance on mature outcomes still meets requirements. Report coverage and errors separately for new entities or small groups where changes concentrate. If evidence is insufficient, state that the question remains open and use a supported fallback.

**Update a component** when stale data, a prior or a changed probability scale accounts for most of the discrepancy. First assess whether updating that component alone restores performance. Older training data may fit current requests poorly (Cai & Ye, 2025). Shortening the fitting window may also reduce mature labels. Account for label delays and fallback rates when comparing windows.

**Refit or retire** when the outcome definition, observation process or main predictive relationship changes. Redetermine eligibility, reconstruct affected training features and refit dependent models. Switch to a design independent of the feature if its outcomes are no longer available as required, coverage remains inadequate or gains fail to persist under actual update conditions.

To assess incremental value, refit designs with and without the feature under the same training and update conditions ([Chapter X, §1.3](../selection/search.md#13-establish-comparable-conditions-before-selection)). If another input could replace it or contribute only in combination, use [Chapter X, §4.1](../selection/value.md#41-hold-the-other-inputs-fixed) to compare both changes. When several rows share an entity or outcome, identify the independent unit for the validation assessment.

Compare retention, component updates and full refitting on the same subsequent requests with the same label definitions. Include costs of waiting for labels, reconstructing historical inputs, switching models and making incorrect decisions. Distribution shift can trigger investigation. The expected gain, uncertainty and cost of an update determine whether it is worthwhile (Regol et al., 2025).

## Review and handoff checklist for fitted features

Record features together when they share fitting eligibility and update rules. Identify exceptions for steps that use other labels, external state or fallback mappings.

| Review item | Question to resolve at handoff | Decision or evidence |
|---|---|---|
| Prediction and timing | Which entity and period? How are input cutoff, label availability, fitting cutoff and effective time determined? | |
| Eligibility | Which records determine statistics, columns, projections and upstream models? How are weights, priors and shrinkage set after sampling? | |
| Pretraining and external data | Which sources, versions and possible task overlaps apply? Which parts are fixed and which choices used current data? | |
| Isolation unit | Which copies, related outcomes, entities and periods are held out together? What history may remain? | |
| Training values | Which transformations share state and which require out-of-sample values? Do priors, early stopping, auxiliary targets and calibration respect the same holdout? | |
| Support and fallback | What is returned for rare categories, pending outcomes, unseen categories, absent classes or insufficient initial history? | |
| Comparability | Do coordinates, targets, units, probability scales and fallback behavior correspond across folds and production versions? | |
| State and updates | Which training values and production state are stored? Which states ship with models? How are versions verified, switched together and rolled back? | |
| Effective time and retention | When do late or revised outcomes take effect? Which changes trigger refitting? How long is each state retained? | |
| Sharing and deletion | When can estimates from few contributors be shared? Which derived states, caches and rollback copies does a deletion request affect? | |
| Continued applicability | What evidence comes from inputs and what comes from mature outcomes? Which changes justify retention, updates or retirement? | |

## References

The source manuscript records December 2026 as the access month for online materials.

### Research papers

- Ambroise, C., & McLachlan, G. J. (2002). [Selection Bias in Gene Extraction on the Basis of Microarray Gene-Expression Data](https://doi.org/10.1073/pnas.102102699). *Proceedings of the National Academy of Sciences*.
- Austin, G. I., Pe’er, I., & Korem, T. (2025). [Distributional Bias Compromises Leave-One-Out Cross-Validation](https://doi.org/10.1126/sciadv.adx6976). *Science Advances*.
- Bosch, N. et al. (2025). [Multi-layer Stack Ensembles for Time Series Forecasting](https://proceedings.mlr.press/v293/bosch25a.html). *AutoML*. §§3.2 and 4.2.
- Breiman, L. (1996). [Stacked Regressions](https://doi.org/10.1023/A:1018046112532). *Machine Learning*.
- Bro, R., Acar, E., & Kolda, T. G. (2008). [Resolving the Sign Ambiguity in the Singular Value Decomposition](https://doi.org/10.1002/cem.1122). *Journal of Chemometrics*.
- Cai, H., & Ye, H.-J. (2025). [Understanding the Limits of Deep Tabular Methods with Temporal Shift](https://proceedings.mlr.press/v267/cai25j.html). *ICML*.
- Cawley, G. C., & Talbot, N. L. C. (2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html). *Journal of Machine Learning Research*.
- Chapelle, O. (2014). [Modeling Delayed Feedback in Display Advertising](https://doi.org/10.1145/2623330.2623634). *KDD*.
- Chourasia, R., & Shah, N. (2023). [Forget Unlearning: Towards True Data-Deletion in Machine Learning](https://proceedings.mlr.press/v202/chourasia23a.html). *ICML*.
- Dal Pozzolo, A. et al. (2015). [Calibrating Probability with Undersampling for Unbalanced Classification](https://doi.org/10.1109/SSCI.2015.33). *IEEE Symposium Series on Computational Intelligence*. Eqs. 3–4.
- Dal Pozzolo, A. et al. (2018). [Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy](https://doi.org/10.1109/TNNLS.2017.2736643). *IEEE Transactions on Neural Networks and Learning Systems*.
- Deng, C. et al. (2024). [Investigating Data Contamination in Modern Benchmarks for Large Language Models](https://aclanthology.org/2024.naacl-long.482/). *NAACL*.
- Garg, S. et al. (2022). [Leveraging Unlabeled Data to Predict Out-of-Distribution Performance](https://arxiv.org/abs/2201.04234). *ICLR*. §3.1.
- Gorla, A., & Puduppully, R. (2026). [The Illusion of Generalization in Tabular Language Models](https://proceedings.mlr.press/v306/gorla26a.html). *ICML*.
- Grzenda, M., Gomes, H. M., & Bifet, A. (2020). [Delayed Labelling Evaluation for Data Streams](https://doi.org/10.1007/s10618-019-00654-y). *Data Mining and Knowledge Discovery*.
- Kaufman, S. et al. (2012). [Leakage in Data Mining: Formulation, Detection, and Avoidance](https://doi.org/10.1145/2382577.2382579). *ACM Transactions on Knowledge Discovery from Data*.
- Kitagawa, E. M. (1955). [Components of a Difference Between Two Rates](https://doi.org/10.1080/01621459.1955.10501299). *Journal of the American Statistical Association*.
- Lakkaraju, H. et al. (2017). [The Selective Labels Problem: Evaluating Algorithmic Predictions in the Presence of Unobservables](https://www.cs.cornell.edu/home/kleinber/kdd17-selective.pdf). *KDD*.
- Lipton, Z. C., Wang, Y.-X., & Smola, A. J. (2018). [Detecting and Correcting for Label Shift with Black Box Predictors](https://proceedings.mlr.press/v80/lipton18a.html). *ICML*.
- Liu, Y. et al. (2026). [ExAnte: A Benchmark for Ex-Ante Inference in Large Language Models](https://aclanthology.org/2026.eacl-long.72/). *EACL*.
- Magar, I., & Schwartz, R. (2022). [Data Contamination: From Memorization to Exploitation](https://aclanthology.org/2022.acl-short.18/). *ACL*.
- McMahan, H. B. et al. (2013). [Ad Click Prediction: A View from the Trenches](https://research.google/pubs/ad-click-prediction-a-view-from-the-trenches/). *KDD*. §4.6.
- Micci-Barreca, D. (2001). [A Preprocessing Scheme for High-Cardinality Categorical Attributes in Classification and Prediction Problems](https://doi.org/10.1145/507533.507538). *ACM SIGKDD Explorations Newsletter*.
- Mitchell, M. et al. (2019). [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993). *Conference on Fairness, Accountability, and Transparency*.
- Moscovich, A., & Rosset, S. (2022). [On the Cross-Validation Bias due to Unsupervised Preprocessing](https://doi.org/10.1111/rssb.12537). *Journal of the Royal Statistical Society, Series B*.
- Pargent, F. et al. (2022). [Regularized Target Encoding Outperforms Traditional Methods in Supervised Machine Learning with High Cardinality Features](https://doi.org/10.1007/s00180-022-01207-6). *Computational Statistics*.
- Perdomo, J. et al. (2020). [Performative Prediction](https://proceedings.mlr.press/v119/perdomo20a.html). *ICML*.
- Prokhorenkova, L. et al. (2018). [CatBoost: Unbiased Boosting with Categorical Features](https://proceedings.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf). *NeurIPS*. §3.2.
- Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). [Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift](https://proceedings.neurips.cc/paper_files/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html). *NeurIPS*.
- Rabinowicz, A., & Rosset, S. (2022). [Cross-Validation for Correlated Data](https://doi.org/10.1080/01621459.2020.1801451). *Journal of the American Statistical Association*. §2.3–2.4.
- Regol, F. et al. (2025). [When to Retrain a Machine Learning Model](https://proceedings.mlr.press/v267/regol25a.html). *ICML*.
- Roberts, D. R. et al. (2017). [Cross-Validation Strategies for Data with Temporal, Spatial, Hierarchical, or Phylogenetic Structure](https://doi.org/10.1111/ecog.02881). *Ecography*.
- Robinson, J. et al. (2024). [RelBench: A Benchmark for Deep Learning on Relational Databases](https://proceedings.neurips.cc/paper_files/paper/2024/file/25cd345233c65fac1fec0ce61d0f7836-Supplemental-Datasets_and_Benchmarks_Track.pdf). *NeurIPS Datasets and Benchmarks*. Supplement on filtering related records by example time.
- Smith, H. L. et al. (2024). [Out of (the) Bag—Encoding Categorical Predictors Impacts Out-of-Bag Samples](https://doi.org/10.7717/peerj-cs.2445). *PeerJ Computer Science*.
- Tschalzev, A. et al. (2026). [TabPrep: Closing the Feature Engineering Gap in Tabular Benchmarks](https://arxiv.org/pdf/2606.02384). arXiv:2606.02384, preprint, Appendix C.2.1.
- Varma, S., & Simon, R. (2006). [Bias in Error Estimation When Using Cross-Validation for Model Selection](https://doi.org/10.1186/1471-2105-7-91). *BMC Bioinformatics*.
- Wolpert, D. H. (1992). [Stacked Generalization](https://www.sciencedirect.com/science/article/pii/S0893608005800231). *Neural Networks*.
- Zhang, G. et al. (2026). [Prediction-Powered Risk Monitoring of Deployed Models for Detecting Harmful Distribution Shifts](https://proceedings.mlr.press/v306/zhang26g.html). *ICML*.
- Zhang, H. et al. (2023). [“Why Did the Model Fail?”: Attributing Model Performance Changes to Distribution Shifts](https://proceedings.mlr.press/v202/zhang23ai.html). *ICML*.
- Zhao, H. et al. (2023). [On Pitfalls of Test-Time Adaptation](https://proceedings.mlr.press/v202/zhao23d.html). *ICML*.

### Engineering guides and technical documentation

- Das Gupta, P. (1993). [Standardization and Decomposition of Rates: A User’s Manual](https://www.census.gov/library/publications/1993/demo/p23-186.html). U.S. Census Bureau, P23-186. Reference periods and symmetric decomposition.
- Office for National Statistics (United Kingdom). [Policy on Protecting Confidentiality in Tables of Birth and Death Statistics](https://www.ons.gov.uk/methodology/methodologytopicsandstatisticalconcepts/disclosurecontrol/policyonprotectingconfidentialityintablesofbirthanddeathstatistics). Small groups and disclosure by differencing related tables.
- scikit-learn. [Common Pitfalls and Recommended Practices](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage). Fitting restrictions and evaluation holdouts.
- scikit-learn. [Novelty and Outlier Detection](https://scikit-learn.org/stable/modules/outlier_detection.html). Scoring new and training examples.
- scikit-learn. [Probability Calibration](https://scikit-learn.org/stable/modules/calibration.html). Calibration data, cross-fitting and combining branches.
- scikit-learn. [StackingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html). Training scores for the final classifier and refitting base models.
- scikit-learn. [Target Encoder](https://scikit-learn.org/stable/modules/preprocessing.html#target-encoder). User guide on training values and mappings for later transformations.
- scikit-learn. [TargetEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html). Class reference on priors, missing and unseen categories, and internal holdout coverage.
- TensorFlow. [Designing TensorFlow Modeling Code for TFX](https://www.tensorflow.org/tfx/guide/train). Exporting preprocessing transformations with a model.
- XGBoost. [Python API Reference](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.XGBClassifier). Early-stopping validation data, best iteration and classifier prediction behavior.
- Zinkevich, M. [Rules of Machine Learning: Best Practices for ML Engineering](https://developers.google.com/machine-learning/guides/rules-of-ml/). Google. Rules 29 and 31.
