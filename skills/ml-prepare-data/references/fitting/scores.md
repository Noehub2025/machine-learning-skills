# Use upstream model outputs without leaking outcomes

Chapter IX · [§§1–2](scope.md) · [§§3–4](exclusions.md) · §5 · [§§6–7](state.md) · [Sources](state.md#references)

## 5. Use upstream model outputs as downstream features

### 5.1 Reproduce upstream errors that new requests will encounter

When a downstream model relies on the magnitude, ranking or reliability of upstream predictions, its training inputs must reflect the errors that arise on new requests. The more readily the upstream model memorizes examples, the more in-sample scores can exaggerate its capabilities. Stacking commonly uses out-of-sample predictions to learn how to combine base models (Wolpert, 1992, Breiman, 1996).

Determine whether upstream fitting was completed independently before training the downstream model. An upstream model fitted on eligible independent data can remain fixed when scoring training rows if their outcomes did not influence adaptation, selection or calibration. When the models share labeled data, generate out-of-sample scores under the conditions of the downstream requests.

**Trace future outcomes for the same row even with an auxiliary target.** An auxiliary label may summarize, revise or retrospectively adjudicate the primary label. Even without such a link, a short-term outcome observed after the cutoff and a long-term target can share an unobserved cause. Memorizing the short-term outcome can transfer this information through in-sample scores. Prefer out-of-sample scores for these features on the same training rows. Respect the main task's input cutoff when scoring.

Some intermediate quantities belong only in training targets or optimization. Subtracting a baseline prediction from the observed value to form a residual target intentionally uses the label. Using that residual as an input for the same request requires evidence that the actual value was available before prediction. Usually only confirmed errors on earlier requests can inform later predictions.

### 5.2 Apply the same exclusion throughout the scoring process

Remove the scoring batch and related records requiring isolation before building the upstream model. Handle its target encodings, feature selection, calibration and parameter selection according to their roles. Check even precomputed out-of-fold inputs for dependence on the current batch's outcomes.

**Separate holdouts at two levels can still return a label to its own row.** To score A at the second level, suppose training excludes A but includes B. If a model that saw A's label generated B's first-level score, that score can carry information about A into the second-level model and change A's own input. Every score may be out of fold at its own level while the complete process fails to isolate A.

For strictly out-of-sample second-level scores, consider these designs.

| Design | How to generate inputs at higher levels | Main cost |
|---|---|---|
| Rebuild upstream features inside each holdout | Fix the second-level holdout. Generate first-level out-of-fold scores for second-level training within the remaining data alone. Fit the second level, then supply first-level predictions for the holdout to that fitted model. | Repeated fits at each level. Inner partitions have fewer entities and less support for rare categories. |
| Train successive levels on separate data | Fit the base level on one batch. Train the middle level on its predictions for a second batch. Train the final model on middle-level predictions for a third. | Fewer labels per level. Recheck score comparability after refitting on other batches. |
| Advance chronologically | Each level uses eligible inputs already generated and outcomes confirmed by its cutoff. Earlier scores train the next level. Later scores can then train higher levels. | Sufficient history and enough batches of returned outcomes |

In chronological training, scores for fitting the middle level and later scores for the final model can come from different versions. Bosch et al. (2025, §4.2) fitted an intermediate model on earlier windows, predicted a later window to train the top layer and only then refitted the intermediate model on more windows. Check what was available for each score and whether refitted scores remain compatible with the original combination rule.

### 5.3 Trace feedback through calibration, thresholds and model selection

To calibrate probabilities separately, fit a calibrator to independent or out-of-fold base-model scores and their labels. If the base model fitted the calibration rows' labels, its scores may fit those labels too closely and lead the calibrator to underestimate uncertainty on new cases (scikit-learn, *Probability Calibration*).

**Identify the population the probability describes.** With every positive retained and each negative sampled randomly with fixed probability $r$, $0<r\leq 1$, let $q$ and $p$ be the conditional probabilities of a positive given the same inputs in the sampled and original populations. Then $p=rq/(1-q+rq)$ (Dal Pozzolo et al., 2015, Eq. 4). The score must estimate $q$. This correction does not apply directly to raw decision scores or shrunken target encodings. If retention varies with inputs, a common $r$ is inappropriate. Skip this correction if weighting or calibration already targets the original population.

**When calibrated probabilities become training features, hold the row out of calibration too.** If its label influenced the calibration curve, applying that curve to the row does not yield a fully out-of-sample probability. Prepare calibration data within the eligible upstream training set or use an earlier independent calibrator. Trace feedback similarly when using upstream errors to choose score thresholds, confidence intervals or whether to activate a branch.

Group or time restrictions may leave a fold without one class. Check whether fitting the classifier and calibrator remains feasible. If support is insufficient, consider a longer permitted history, an independent reference or omitting the probability. Combine classes only when the downstream target can change to the broader event. Never insert its probability into the original event's column or substitute zero for a probability that cannot be estimated.

### 5.4 Verify column meaning before combining outputs across folds

| Output | Basis for combining | When to change the procedure |
|---|---|---|
| Class probability or risk score | Compatible event, positive class, horizon, units, observation mechanism and calibration | Raw decision scores and probabilities from different folds remain different even under a common column name. |
| Vector of class scores | Align by the task's class identifiers. Specify outputs for missing classes. | Matching internal class codes across folds may put different events in one column. |
| Regression prediction or quantile | Common target transformation, horizon and quantile level, with outputs on a common scale | Exponentiating a mean on a log scale does not generally yield the original-scale mean. |
| Learned coordinate, cluster identifier or leaf identifier | A reproducible common basis or independent evidence of correspondence | Independently fitted first coordinates, clusters or leaves may have different meanings. Column position alone is insufficient. |

**Even one algorithm can yield different score scales.** Different stopping iterations, depths and base rates can change the center and spread of raw scores. Compare score quantiles across folds in comparable populations. Then examine observed rates at the same score. For probabilities, compare calibration curves. For common calibration, fit each fold's calibrator to independent or out-of-fold scores and labels within $A_B$, then apply it to $B$. Keep the labels of $B$ out of adjustments for that fold. Preserve differences due to genuine changes in base rates.

Principal components differing only in sign can represent the same change in opposite directions. Even after sign alignment, directions fitted in different folds can differ (Bro et al., 2008). For shared coordinates, use a common transformation fitted on eligible data when permitted. If each fold model must learn its own transformation, complete prediction in each model's own space and pass on comparable task scores, or retain a matched downstream model per fold.
