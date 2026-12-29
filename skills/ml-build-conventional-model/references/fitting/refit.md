# Choose the final fit

Chapter X · [§1–2](selection.md) · [§3](stages.md) · [§4](penalties.md) · [§5–6](stopping.md) · **§7** · [§8–9](update.md) · [§10–12](release.md)

Decide between retaining a fitted model and using additional data. Check the training budget, score distribution and every downstream use.

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. The LightGBM and CatBoost comparisons use source or documentation.

## 7. After selection, should you retain the fit or pool data and refit?

### 7.1 Choose which fitted model or models to deliver

Exclude final independent evaluation data from fitting, budget selection, calibration, and threshold adjustment. Pooling here applies only to development data eligible for reuse under the plan. If certain records must supply independent calibration scores, training the base model on them first would invalidate its in-sample predictions for that purpose.

| Option | What to preserve | When to use it | Main cost and check |
|---|---|---|---|
| Keep the selected fit | Complete transformers, parameters, state, and prediction calls | Exact reproduction of the selected function matters or there is no reliable refit budget. | The stopping set did not estimate base parameters. Check the gap between the training cutoff and current requests. |
| Set a fixed budget from development data, then pool and refit | Rule, budget, objective conversions, and final training eligibility | Multiple fold trajectories or stable historical budgets are available and new information is valuable. | No fresh independent stopping signal remains. Check why the new curve might differ and how downstream scores change. |
| Reserve a new eligible stopping set and repeat selection | Stopping rule and information available at each step | The window grows rapidly, the distribution changes, or training speed or tree structure is unstable. | Holding out data reduces the fitting sample. Prespecify trial limits and availability times. Reserve final evaluation data separately. |

If `ml-design-approach` selects a combination of fold predictions, check the cost and inputs of every member. Retain each fold’s transformations and predictor, specify the scale for combination, and measure serving costs across models. Each development row typically helped fit models from other folds, so the average prediction across all fold models is no longer out of fold for that row.

**What the refit evidence supports.** [Zabërgja et al. (2025, preprint version 3, Appendix C, Tables 15–16)](https://arxiv.org/abs/2402.03970v3) compared two procedures across 68 classification datasets. The mean difference in test area under the receiver operating characteristic curve for XGBoost was 0.0144 and the median was 0.0029, favoring refitting. The refit procedure performed inner cross-validation on the outer training data before pooling and fitting. The other procedure used one 70/30 split of those same outer training data and retained the selected fit. The basis for tuning, final training size, and computational cost changed together. The comparison supports considering refitting while leaving the marginal benefit of adding rows at a fixed configuration unresolved.

### 7.2 Derive a usable budget from different validation curves

Let $L_k(t)$ be validation loss under the prescribed definition in fold $k$ at round $t$, with $a_k>0$ and $\sum_k a_k=1$. When rounds mean the same thing across folds and deployment permits only one shared count, define

$$
\bar L(t)=\sum_k a_k L_k(t),\qquad
B=\min\operatorname*{arg\,min}_{t\in\mathcal T}\bar L(t).
$$

Here $\mathcal T$ contains candidates with reliable results in every fold. The outer $\min$ breaks ties in favor of the earliest round. For additive loss averaged over records, let $a_k$ be the fold’s share of total validation weight. Equal row weights imply weighting by validation row count. Use different $a_k$ for equal weighting of periods. For nonadditive metrics, first aggregate predictions or sufficient statistics as prescribed.

Changing the order of minimization and averaging gives

$$
\sum_k a_k\min_{t\in\mathcal T}L_k(t)
\ \le\ \min_{t\in\mathcal T}\sum_k a_kL_k(t).
$$

For any common $t$, each fold minimum on the left is at most $L_k(t)$. With finitely many rounds and positive weights, equality requires at least one common optimal round. The left side permits a separate choice after observing each fold. It cannot serve as the reported loss of the shared-round procedure on the right. The median of fold-optimal rounds minimizes the sum of absolute deviations from those counts, with no guarantee of minimizing validation loss.

**Unequal budgets.** Folds that stop early have no subsequent observed losses. Averaging only active folds changes the evaluation population across rounds. Carrying the last observed loss forward defines a new rule that freezes the fold’s function early. To compare a common round count, train in synchrony and stop on the aggregate curve, or save fold trajectories to the same limit before applying the selection rule. If later states for stopped folds are unrecoverable, restrict conclusions to common coverage or refit the missing portions. See [XGBoost 3.2 on cross-validation and early stopping](https://xgboost.readthedocs.io/en/release_3.2.0/python/sklearn_estimator.html#early-stopping).

**Tight budgets.** Prespecify a maximum acceptable increase $d\ge0$ in development loss. Choose the earliest round satisfying $\bar L(t)\le\bar L(B)+d$ and the required output and resource constraints. This trades cost against development loss. Independent evidence is still needed for a noninferiority claim. Record both training and serving work alongside trajectories. With more samples, one pass contains more sample updates. An equal number of boosting rounds may yield different counts of trees and nodes. Record equal training time, equal update counts, and equal target accuracy separately.

### 7.3 Measured check separating round count from training data

Use [scikit-learn’s handwritten digits](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_digits.html) for ten-class classification. Keep the 64 raw pixel columns. Stratify by class into 1,347 development rows and 450 outer evaluation requests, preserving splitter order and the sample partition used for random forests in [Chapter VI §8.3](../forests/stability.md#83-recompute-predictions-on-public-data-using-the-first-b-trees-of-each-forest) and neighbor classification in [Chapter VII §9.1](../neighbors/refresh.md#91-use-exact-results-to-choose-which-changes-to-investigate). Split development data into five stratified folds with 270, 270, 269, 269, and 269 validation rows. Use seed 42 for the outer split and `StratifiedKFold(5, shuffle=True, random_state=19)` for the development folds. Fix XGBoost at `multi:softprob` with ten classes, `hist`, depth 3, `eta=0.25`, `base_score=0.5`, `reg_lambda=1` and `min_child_weight=1`. Use all rows and columns, one thread and seed 19. Use the recorded `mlogloss` for development. For outer evaluation, renormalize the predicted probabilities in double precision.

The aggregate curve first reached its minimum at the 120-round limit. Extending the limit to 240 tested this boundary. Under both limits, the round-120 prefixes in each fold gave elementwise identical probabilities on the same 450 inputs. Both checks appear below. Repeated use of this partition for mechanism checks throughout the series rules out treating it as an untouched project acceptance set.

**Start with development data alone.** Aggregate XGBoost 3.2.0 multiclass mean log loss at each round by validation row count. Update only on strict improvement and initially allow training to reach the limit.

| Search limit | Fold-optimal rounds | Median | Common optimum | Mean loss at common round | Weighted mean of fold minima |
|---:|---|---:|---:|---:|---:|
| 120 | 113, 120, 120, 87, 107 | 113 | 120 | 0.101785 | 0.101482 |
| 240 | 113, 240, 240, 87, 107 | 113 | 136 | 0.101518 | 0.100637 |

The common curve set no new minimum after round 136. Mean losses at rounds 113, 136, 160, and 240 were 0.101978, 0.101518, 0.101902, and 0.102329. Replaying the recorded curve with patience 20 and strict improvement selected round 136 and stopped at 156. Two individual optima still reached the limit. The benefit of extending those fits remains open and provides no general reason to add trees to every model. If deployment selects rounds separately by region, establish objectives and stopping evidence for each region.

**Cost choices on the same curve.** A sensitivity calculation with $d=0.0005$ permits development loss up to about 0.102018. Round 112 gave 0.102074. Round 113 first qualified, saving 230 scalar-leaf trees relative to round 136. With $d=0.001$, round 104 first qualified. Both tolerances illustrate the method only. Agree on a tolerance before project use and check critical class losses and serving costs on independent requests.

**Cross training scope with round count.** The first fold trained on 1,077 rows and selected 113 rounds. All five folds together selected 136. Read both prefixes under both training scopes with identical original hyperparameters. Row one retains the first fold’s selected function as the reference. Row two changes only the round count. The last two rows refit on all development data. Multiclass Brier loss sums over classes and averages over requests without dividing by class count. Log loss uses natural logarithms. Changed decisions count requests whose highest-probability class differs from row one. XGBoost stores these models in the Universal Binary JSON format, a binary encoding of JavaScript Object Notation (JSON) identified here by its `.ubj` extension.

| Training rows | Rounds | Outer log loss | Brier loss | Errors | Changed decisions | Physical trees | Bytes in the `.ubj` prefix file |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,077 | 113 | 0.169250 | 0.077600 | 26 | 0 | 1,130 | 994,772 |
| 1,077 | 136 | 0.168042 | 0.076869 | 26 | 1 | 1,360 | 1,164,489 |
| 1,347 | 113 | 0.146704 | 0.063989 | 16 | 14 | 1,130 | 1,012,423 |
| 1,347 | 136 | 0.145557 | 0.063105 | 16 | 14 | 1,360 | 1,182,820 |

1. At 113 rounds, adding the first fold’s validation data reduced log loss by 0.022546. Of 14 changed decisions, 12 corrected errors and two introduced errors. File size changed even with the same tree count.
2. With all 1,347 rows fixed, increasing rounds from 113 to 136 reduced log loss by only another 0.001147. No top class changed, but probabilities changed. Recheck calibration, rejection, and cost-based decisions.
3. With 1,077 rows fixed, changing rounds left the error count unchanged while one predicted class changed. Even when acceptance concerns discrete actions alone, compare requests individually as well as totals.

**Recompute individual losses.** At 113 rounds, replace the first fold’s training rows with all development data. Original row 1562 has true class 9. Its prediction changed from 7 to 9, and its true-class probability increased from 0.060515 to 0.420918. Its log loss changed by $\log(0.060515/0.420918)\approx-1.940$. Row 1500 has true class 1 and was misclassified as 3 both times. Its true-class probability fell from 0.343817 to 0.086621, increasing loss by about 1.379 with zero contribution to the difference in accuracy. Both identifiers are zero-based original row numbers.

**Resource accounting.** Five folds at 240 rounds took 1,200 boosting rounds. Adding a full fit of 136 rounds gave 13,360 scalar-leaf trees. An independent rerun of the 120-round check adds 6,000 trees. Keeping two prefixes of the first fold requires no further training. Saving and reloading all four prefixes as separate `.ubj` files gave the sizes in the table and elementwise identical predictions after reload. The byte counts cover sliced models only. They exclude validation trajectories, full checkpoints, runtime memory, and inputs. Neither tree counts nor file sizes determine request latency under concurrency.

### 7.4 Compare parameter conversions on the same refit

To compare budgets on shared prefixes, verify that the later fit preserves all earlier updates. Measure losses under the same probability convention. Without a prescribed floor, a zero true-class probability gives infinite log loss. Identify affected requests and avoid undefined loss differences. If the protocol specifies a floor, apply it to both versions and count each use.

**The same added data permit different choices of what to preserve.** Apply §4.5 with the ratio $s=1347/1077$ of full to first-fold training sizes. At 113 rounds on all development data, vary the quadratic leaf penalty and minimum child curvature sum. These sensitivity checks examine parameter meaning and played no part in the earlier selection.

| `reg_lambda` | `min_child_weight` | Log loss | Brier loss | Errors | Decisions changed from first row here |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.146704 | 0.063989 | 16 | 0 |
| $s$ | 1 | 0.146803 | 0.063252 | 16 | 2 |
| $s$ | $s$ | 0.148661 | 0.065474 | 18 | 6 |

The first row also verified probability equality between a direct 113-round fit and the first 113 rounds of a longer trajectory. This equality depends on the boosting mode, schedule, and deterministic settings here. The other rows illustrate why adding observations need not increase gradients and curvature in every leaf proportionally. Keeping the second column at 1 preserves an absolute minimum child curvature. To increase that threshold proportionally to the total, include the rule as a separate selection candidate. Choosing a conversion after inspecting these outer scores requires additional evaluation data for a generalization claim.

### 7.5 Record a separate conclusion for the final fit

State where the selected rule came from, which samples were pooled, which transformations were reestimated, which records remain independent, the actual budget, and activation time. Outer folds evaluating selection followed by pooling and refitting supply evidence for that procedure at the corresponding training sizes and under those data conditions. Evidence for retaining the original fit does not automatically transfer to pooling. Apply §2.6 to distinguish average performance of the procedure from the performance of this fitted model.

If the base refit includes the former stopping set, earlier independent predictions still belong to the old model. They can help explain the original refit decision but cannot serve as independent calibration samples for the new model. Identify the predictor and calibration map that will serve each request ([Chapter XI §6.2](../predictions/calibration.md#62-specify-which-fitted-objects-handle-each-new-request)). To check whether the old map remains applicable ([Chapter XI §10.3](../predictions/replay.md#103-change-the-model-with-calibration-fixed-then-the-calibrator-with-the-model-fixed)), provide both models’ scores on common eligible requests, label availability, execution paths, and distribution changes. Without independent labels, check transformation and result consistency and leave calibration unconfirmed.
