# Separate population shift from an execution error

Chapter XII · [§1–2](triage.md) · **§3–4** · [§5–6](fit.md) · [§7–8](pipeline.md) · [§9–10](change.md) · [§11–12](resources.md)

Check errors within comparable groups and changes in their frequencies. For a delivery discrepancy trace one affected request and one control.

[3. Separate changes in population mix, distribution and model performance](#3-separate-changes-in-population-mix-distribution-and-model-performance) · [4. Trace execution to the first difference that could explain the symptom](#4-trace-execution-to-the-first-difference-that-could-explain-the-symptom)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0.

## 3. Separate changes in population mix, distribution and model performance

### 3.1 Decompose loss first

Use the same task definition, follow-up, weighting convention and grouping rule in both periods. Group using information available at the time. Partition the population into mutually exclusive, exhaustive strata. Let $p_{ts}$ denote the target share of stratum $s$ in period $t$ and $L_{ts}$ its mean loss. For losses additive over evaluation units, with support in every stratum in both periods, add and subtract $\sum_s p_{1s}L_{0s}$ to obtain

$$
L_1-L_0=\underbrace{\sum_s(p_{1s}-p_{0s})L_{0s}}_{\text{change in mix}}
+\underbrace{\sum_s p_{1s}(L_{1s}-L_{0s})}_{\text{change in within-stratum loss}} .
$$

The first term replaces shares at old losses. The second replaces losses at new shares. The order matters. Replacing losses first moves the interaction $\sum_s(p_{1s}-p_{0s})(L_{1s}-L_{0s})$ from the second term to the first. State the reference path. Compare [Kitagawa (1955)](https://doi.org/10.1080/01621459.1955.10501299) on composition and group-specific rates. The ordered identity alone gives neither term a causal interpretation.

**Arithmetic check. How can every group improve while overall loss rises?** Group requests by whether usable history existed before the request. Lower loss is better.

| Request | Previous share | Previous loss | Current share | Current loss |
|---|---:|---:|---:|---:|
| With history | 0.80 | 0.10 | 0.50 | 0.08 |
| Without history | 0.20 | 0.40 | 0.50 | 0.36 |
| Overall | 1 | 0.16 | 1 | 0.22 |

Reweighting old group means with current shares gives $0.25$. The mix contributes $+0.09$ and within-group changes contribute $-0.03$, totaling $+0.06$. Operations genuinely incur higher loss under the current mix even though each group improved. Next, compare inputs and fallbacks for requests without history. Restoring the previous group performances under today's mix would add 0.03 loss.

Does the preferred alternative depend on the mix? Suppose a feasible alternative has group losses of 0.11 and 0.25. Let $u$ be the share without history. Relative to the current model, its mean loss difference is $0.03(1-u)-0.11u$. It wins when $u>3/14$. At 0.20 the current model still wins. At 0.50 the alternative leads by 0.04. This assumes group losses transfer to the target environment and both procedures meet output and cost requirements. Compare them on the same cohort first. A historical subgroup average cannot establish realized performance for a new procedure.

### 3.2 Which averages can be recomputed?

To assess deterioration at a fixed mix, specify common shares $q_s$ and compute $\sum_s q_sL_{ts}$ in each period. Normalize existing row weights within each stratum to sum to one before multiplying by $q_s$. If a stratum with $q_s>0$ lacks usable outcomes in either period, the comparison is not directly identifiable. Report the difference over common support, the uncovered target share and the loss bounds in §2 separately. Name the restricted population explicitly after excluding difficult strata.

| Measure | Recompute at a common mix | Common error |
|---|---|---|
| Mean error or cost per order | Combine stratum means using target shares. | Weighting again by stratum size after applying stratum weights |
| Global $F_1$ | Compute per-unit contributions of true positives ($TP$), false positives ($FP$) and false negatives ($FN$) by stratum. Combine each using $q_s$, then evaluate $2TP/(2TP+FP+FN)$. | Averaging stratum $F_1$ scores changes the metric. |
| Global area under the receiver operating characteristic curve (AUC) | Recompute ordering over reweighted positive–negative pairs, retaining cross-stratum pairs and ties. | Averaging within-stratum AUCs discards cross-stratum order. |
| Fixed slots per shift | Replay complete shifts or rebuild shifts with the target mix before allocating slots. | One person's priority affects another's action. Existing actions cannot move independently across people. |

Model-defined groups such as “routed to fallback” can change membership across versions. Decomposition over each period's actual groups remains descriptive, but identically named groups can contain different requests. Fix the original requests and compute destinations under both rules. If a request lacks eligible neighbors, do not invent a primary prediction for comparison.

### 3.3 Investigate a detected distribution change

Let $X$ denote information available at decision time and $Y$ the agreed outcome. Confirm field definitions, units, labeling rules and eligibility across periods. Several of the following changes may coexist.

| Possible change | Discriminating observation | When to set the explanation aside |
|---|---|---|
| The input mix changes while outcomes conditional on inputs remain stable. | Reweight old losses to current inputs and check against new losses where support overlaps and labels are final. | Systematic conditional bias exceeds estimation error after reweighting, or a new region lacks historical examples. |
| Class priors change while inputs conditional on class remain stable. | With the same classifier and final labels, compare score distributions by true class across periods. Then try prior adjustment. | Conditional distributions change, or score distributions for distinct classes are too similar for stable inversion. |
| Risk changes given the same information. | Freeze the old predictor and mapping. Compare conditional residuals in comparable regions, then check whether refitting restores quality. | A field changed meaning or label generation and inclusion changed. |
| Only the set of observed requests changes. | Recompute from an independent list and spot checks. Compare inclusion probabilities and regions of underreporting. | Differences persist under the same observation rules. Inspect mix, model and execution. |
| Actions feed back into outcomes. | Fix candidates and inputs. Check which records received interventions in each period and which subsequent outcomes became visible. | Without evidence for the alternative action, retain descriptive findings and leave the policy comparison open. |

Fix predictor $f$. If only the input distribution changes and every set with zero probability under the old input distribution also has zero probability under the target distribution, then

$$
E_1[\ell(f(X),Y)]=E_0[w(X)\ell(f(X),Y)],\qquad
w(x)=\frac{dP_1^X}{dP_0^X}(x).
$$

This requires $P_1(Y\mid X)=P_0(Y\mid X)$. For estimated weights, report the largest weight, the fraction of total weight held by the largest few records and $(\sum_i w_i)^2/\sum_i w_i^2$. The last quantity measures concentration. Repeating the same source invalidates its interpretation as a count of independent observations. When clipping weights, show the unclipped comparison, total weight removed and effect on the conclusion. [Sugiyama, Krauledat and Müller (2007)](https://www.jmlr.org/papers/v8/sugiyama07a.html) give conditions for importance-weighted validation under covariate shift. [Chen et al. (2021)](https://proceedings.mlr.press/v139/chen21i.html) estimate distribution changes from interpretable slices, with accuracy limited by slice quality and sample size.

A shift in class priors requires different assumptions. Define $C_{ij}=P_0(\hat Y=i\mid Y=j)$ and let $\pi_1$ be the new class shares. With a fixed classifier and stable $P(X\mid Y)$, predicted class shares should equal $C\pi_1$. [Lipton, Wang and Smola (2018)](https://proceedings.mlr.press/v80/lipton18a.html) use this relationship to estimate label shift. Two true classes inducing identical prediction distributions give identical columns of $C$, so predicted shares cannot distinguish their prevalence. Near singularity, test how far small sampling errors move the solution. An input drift alert alone provides insufficient grounds for adjusting probabilities.

### 3.4 Why can the same constraint yield opposite trends?

Suppose the delivered function is $H(a,z)=a-2z$. At fixed $z$, a unit increase in $a$ raises the output by one. If $E[Z\mid A=a]=a$, the group mean is $-a$. Standardize $Z$ over common support to a shared distribution with mean $m$ and the mean becomes $a-2m$. All three calculations use the same function. The first checks monotonicity in the specified coordinate, the second describes actual groups and the third compares groups at a common mix. If the paired inputs holding $z$ fixed cannot occur in practice, clarify which changes the constraint allows. None of these observational calculations establishes the effect of intervening on $a$.

**Decide whether to refit.** Two-sample tests can identify differing cohorts and representative examples. [Rabanser, Günnemann and Lipton (2019)](https://papers.nips.cc/paper_files/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html) study detection and harm separately under several artificial perturbations. A change confined to fields irrelevant to both model and labeling may be easy to detect while loss stays fixed. Conversely, take a uniformly distributed binary input in both periods and a fixed classifier $\hat Y=X$. A change from $Y=X$ to $Y=1-X$ raises error from zero to one with no signal in an input test. Locate the change and verify its effect on delivery before reweighting, replacing the model or collecting labels. For incomplete labels, use §12.2 to distinguish operational failures requiring immediate action from shifts awaiting investigation. When predictions affect outcomes, also examine the feedback studied by [Perdomo et al. (2020)](https://proceedings.mlr.press/v119/perdomo20a.html).

## 4. Trace execution to the first difference that could explain the symptom

### 4.1 Start with one failed request and one normal request

To explain why a batch was released, retrieve the first request requiring that decision. Select another request from the same period and entry point with similar risk and no anomaly. Replay each through the reference and actual procedures. **The reference procedure specifies the agreed calculation. The actual procedure shows what ran at the time.** A previous version makes a useful comparison, though both versions may have read the same incorrect table. Prepare at least one request whose action you can derive independently from raw facts.

First verify request identity, event time, the revision readable then and response identity. When retries disagree, identify the response the caller used. Trace its active dependencies upstream, then recompute in execution order. A request can depend on several paths. Two independent branches can both fail. Log arrival order cannot establish dependency order.

| Trace | Hold fixed and compare | First response to a discrepancy |
|---|---|---|
| Raw data to model input | Fix request and as-of time. Match fields by identity and check source, units, meaning of missingness, category encoding, column order and historical lookup version. | Supply the same eligible input to both implementations, then restore their own retrieval procedures. If only the latter diverge, inspect retrieval and transformation. |
| Fitted state to raw score | Fix inputs. Check the serving replica, active model, round count, initial score, external index and cache version. | Specify rounds explicitly and replay each without the cache. If archived state still fails to reproduce the result, check the environment and unsaved dependencies. |
| Score to delivered prediction | Pass identical raw scores through target reconstruction, class alignment, calibration, constraint adjustment, fallback and serialization in order. | Inject the same valid intermediate value between adjacent steps to check for independent downstream differences. |
| Delivered prediction to actual action | Align returned values, values read by the caller, available actions, tie rules, competing requests and remaining slots. | Check the decision-time queue and confirmation of execution. Replaying one batch alone cannot identify whom it displaced. |
| Execution to report | Align actual leaves, explanations, action receipts and reports. Verify each join key and deduplication rule. | If execution was correct, identify affected explanations, reports and consumers. Check whether erroneous records entered the next fit. |

[LinkedIn's Pro-ML system (Kumar et al., 2021)](https://www.linkedin.com/blog/engineering/analytics/model-health-assurance-at-linkedin) records the dependency graph, step configurations and artifacts for each run. Relate these records to the live replica for the request. Two machines may load the correct model files while one keeps the previous vocabulary. The release record alone can look entirely correct.

**Identical field distributions can conceal incorrect values.** Swapping two batch readings $(2,8)$ preserves the mean, extrema and histogram. Referring values above 5 for review reverses both actions but leaves one referral. [Breck et al. (2019, §4)](https://proceedings.mlsys.org/paper_files/paper/2019/file/928f1160e52192e3e0017fb63ab65391-Paper.pdf#page=6) describe Google's use of key-based joins on sampled records to compare training and serving values field by field, alongside separate distribution checks. [Google's engineering rules 29 and 31](https://developers.google.com/machine-learning/guides/rules-of-ml/) warn that querying a changing table again during training can retrieve values newer than the original request. Without saved inputs or historical versions, today's reconstruction can show that retrieval methods differ but cannot establish which value the live service read.

**How can a strong offline result change on shadow requests?** To check quickly for information that arrived after the decision, start with historical requests scored by the original procedure whose labels are now final. Score the original inputs and today's retrieved inputs separately. The shadow service scores a copy and withholds its recommendation from the caller. For new traffic awaiting labels, compare fields, scores and proposed actions. Accuracy must wait. Run these three checks independently as needed.

| Check | Low-cost method | Limits |
|---|---|---|
| Can one column predict the business outcome? | On eligible history, compute binary AUC per column, retaining direction. Include missingness indicators. For continuous targets inspect correlation and single-column prediction error. Fit learned encodings or predictors on training data alone and evaluate on separate entities or periods. | Reverse ordering can leak information. A high score can reflect a legitimate signal. Low scores cannot rule out leakage from combinations. |
| Which value was readable at prediction time? | Fix requests, model and outcome window. Move the lookup cutoff from the later snapshot back to decision time $t$, then to $t-h$. Retrieve only suspect fields and their derived values, and locate the first changed rows. | Earlier valid information can become stale. Moving a timestamp while reading the same overwritten table cannot restore history. |
| Can the inputs identify their source? | Label offline rows 0 and shadow rows 1. Fit a source classifier within comparable periods and entry points. Hold out entire entities, keeping both versions of a request in the same fold. Exclude direct markers such as filenames, extraction times and sequence numbers. Remove suspect column groups in turn, refit and compare held-out AUC. | Successful discrimination shows that source information remains. Failure can reflect mismatched rows, low power or changed outcomes conditional on inputs. |

This source classification approach is often called **adversarial validation**. [Pan et al. (2020, Uber)](https://arxiv.org/abs/2004.03045v2) used it to detect differences between training and inference distributions. When two versions of the same request exist, direct comparisons by key usually give a shorter path to diagnosis. For cohorts from different seasons, retrieve old and new inputs for the same period first to separate seasonality from retrieval failures.

**Measured check. The clearest source indicator has no effect on the decision.** A model reads only a binary risk flag $Z$ and refers cases with value 1. At closure, the historical table overwrites $Z$ with the final outcome $Y$. The shadow system retains the value at decision time. An unused format flag $W$ varies with the export program. Deliberately restore it once to test whether the source classifier takes a shortcut. Arrays simulate three snapshots. The first eight entities train the source classifier and the last eight test it. The business rule is fixed independently of these requests.

For the eight held-out requests, $Z$ from the latest table, decision time and one window earlier gives business AUCs of 1, 0.75 and 0.5, with 0, 2 and 4 errors. Querying after the fact removes errors on rows 4 and 5. One enters and the other leaves, so each referral list contains four requests. Both sources have identical distributions of $Z$. Using it alone gives a source AUC of 0.5. At decision time, three of four positives and one of four negatives have $Z=1$. Of 16 positive–negative pairs, nine are correctly ordered and six tie, each earning half credit. Business AUC is $(9+6/2)/16=0.75$. Adding $W$ raises source AUC to 1, and $W$ alone also gives 1. Removing $W$ clears the source alert without correcting any referral.

**Establish leakage.** Recover event time, first readable time and revision order for each version of rows 4 and 5. Suppose inspection ended at 09:55 but the service could first read the result at 10:08. Filtering only for inspections completed by 10:00 would backfill an unavailable result into the 10:00 request. Use only versions eligible and readable then. If offline evaluation read an unavailable version, isolate affected results and trace its use in training, model selection and calibration. Repeat the affected steps with repaired historical snapshots and verify on independent requests. Without revision records, retain leakage as a hypothesis. See [Kaufman et al. (2012)](https://doi.org/10.1145/2382577.2382579) on the information available during learning and actual prediction.

### 4.2 How much can the first difference explain?

Turn “the field changed” into a falsifiable explanation. Suppose a unit conversion omitted a factor of 60, possibly releasing shipments that required review. List requests passing through that conversion, those whose model inputs changed and those that crossed an action boundary as a result. Check slot use and fallback for the remaining requests in the cohort. If many other requests changed action despite using neither the field nor any shared resource or state, seek a second explanation.

**Bound the possible impact first.** For $n$ equally weighted requests, suppose the step can affect losses only in set $A$, with every loss in $[0,1]$. Even if all affected losses rise from 0 to 1, the mean rises by at most $\lvert A\rvert/n$. If only 12 of 1,000 requests take the suspect branch, execute separately and have no downstream effects, the branch can explain at most 0.012 of an increase of 0.04. The bound requires no independence among outcomes. With fixed nonnegative weights, use the affected weight share. For shared slots, within-group score normalization or history writes, include indirectly affected requests in $A$. Unbounded log loss and whole-group ranking metrics need different bounds.

Repair only the conversion. Hold fit version, other raw fields and action rules fixed, and regenerate all affected downstream values. If abnormal requests recover and controls stay fixed, quantify recovery. If inputs recover but probabilities still differ, follow the downstream calculation. When the conversion also affected training examples, changing only scoring inputs tests execution. Compare a consistent refit separately.

**Check for shared upstream causes.** Stale background statistics can alter base scores, retrieval eligibility and calibrator selection together. Align changes by upstream version. Restore one eligible snapshot and check whether all three recover. If two recover, retain the third discrepancy for investigation. [Sculley et al. (2015, §§2–3)](https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf) discuss undeclared consumers of predictions and changes to upstream signals. Follow actual reads into other dependent models when assessing impact.

### 4.3 Measured check. Which errors can five requests distinguish?

Use a single tree to examine rule export in [Chapter VIII §6.6](../specialized/rules.md#66-which-result-governs-after-rule-export) and numerical precision in [Chapter XI §9.2](../predictions/replay.md#92-determine-when-a-numerical-difference-can-change-the-action). Of five records with a single input of 0, one is positive. Of three with input 1, one is positive. Allow one split. The left and right leaves have positive class probabilities $1/5$ and $1/3$, and both favor class 0. Refer probabilities of at least 0.30 with unlimited slots. **All predicted classes agree, yet the leaf determines referral.**

Use dense inputs in scikit-learn 1.7.1. The split is 0.5. Query its immediate single-precision predecessor, the split itself, double-precision $0.5+2^{-26}$, its immediate single-precision successor and a missing value. Call the fitted object first, then implement three deliberately altered comparisons using the same two leaves.

`apply` returns leaf identifiers $(1,1,1,2,1)$. All five predicted classes are 0. Row numbers below start at 1. The last three rows are controlled recalculations. No external converter ran.

| Change one condition with tree and action threshold fixed | Referred rows | Decisive query |
|---|---|---|
| Native prediction converts to single precision, tests $x\le 0.5$ and sends missing values left. | 4 | Row 4 confirms correct routing just above the split. |
| Preserve double precision. | 3, 4 | Row 3 exceeds the split in double precision but equals it in single precision. |
| Convert to single precision and use $x<0.5$. | 2, 3, 4 | Row 2 already equals the split, distinguishing a changed predicate from changed precision. |
| Route only missing values to the right. | 4, 5 | Row 5 changes while all four finite inputs stay fixed. |

**When two requests go to review, retrieve rows 3 and 5 first.** They distinguish the two faults with identical counts. If no row of the table matches, inspect interacting changes or other branches. For converted files, check the actual operator version. [Open Neural Network Exchange (ONNX) `ai.onnx.ml.TreeEnsemble` version 5](https://onnx.ai/onnx/operators/onnx_aionnxml_TreeEnsemble.html) encodes less-than and less-than-or-equal separately. The `nodes_missing_value_tracks_true` attribute controls missing values and defaults to the false branch when omitted. Identify which original child corresponds to the true branch.

**Row 5 reveals another discrepancy invisible in referral counts.** The observed path matrix marks leaf 2 instead of leaf 1 returned by `apply`. With no missing values during training, the [splitter](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_splitter.pyx#L464-L475) routes them to the larger left child. [Prediction](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_tree.pyx#L941-L1000) reads this flag. The [dense path implementation in this version](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_tree.pyx#L1101-L1119) directly compares the missing value with the split, and the less-than-or-equal test returns false.

Row 5 returned probability 0.2 and triggered no review. Here the error affects only the recorded path. A downstream consumer reconstructing the probability from that path would obtain $1/3$. Recheck its actions and resulting labels. If an exported scorer itself returns $1/3$, suspend that scoring path. Repairing a report cannot undo actions. [The scikit-learn 1.8 release notes, item 32280](https://scikit-learn.org/1.8/whats_new/v1.8.html) document a fix to missing-value paths. The measurement here covers only 1.7.1. After upgrading, run a regression check with the same requests.

### 4.4 Trace structural violations when the numbers look plausible

Start with a violating pair of raw requests. Vary only the permitted original variable, regenerate history summaries, ratios and interactions, and record model coordinates, raw scores, calibrated results, fallback eligibility and final actions. Adding one directly to a single model column could create an input the actual procedure never produces.

Suppose two paths return $x$ and $x-0.2$, switching to the second at $x=1$. Increasing the input from 0.99 to 1 lowers the output by 0.19. If both paths are valid at both inputs, hold each path fixed and observe a 0.01 increase on each. Switching paths alone at $x=1$ subtracts 0.20, accounting exactly for the observed drop. Replacing the upper path by $x+0.2$ restores global nondecreasing behavior but leaves a discontinuity. With no overlap in applicability, report only measured values on either side of the boundary and the condition violated.

If a fixed path also violates the requirement, examine candidate splits, bounds passed to children, final leaf values and ensemble weights on the same pair. Candidate splits and inherited bounds usually require a training trace or logging during reproducible training. A finished tree generally reveals only final splits, leaf values and aggregation. After changes to loss or leaf estimation, verify that the quantity constrained in optimization still matches the delivered quantity. If individual trees comply but the ensemble fails, check input-dependent weights or downstream transformations first. Results obtained by removing hard constraints serve only for diagnosis. If the defect originates in a tree, check the supported constraints in [Chapter III §7.3](../inputs/constraints.md#73-establish-guarantees-for-trees-and-other-piecewise-models). If each path passes separately, check [Chapter XI §9.4](../predictions/replay.md#94-check-monotonicity-across-the-main-and-fallback-paths) before changing the trees.

### 4.5 What can endpoints alone establish?

[Qiu et al. (2022, §§3.3–3.4)](https://proceedings.mlsys.org/paper_files/paper/2022/file/c04f25be56ab86371563568dce31808f-Paper.pdf#page=5) replay inputs through a reference procedure and compare neural networks layer by layer on end devices. Apply the same logic to trees. If encoded vectors are the last known match and returned probabilities the first visible difference, tree execution, aggregation and calibration remain possible causes. Recording the uncalibrated score may best divide this interval. Later agreement cannot establish continuous agreement upstream because rounding or clipping can erase differences.

Send a copy of the request to a candidate procedure, isolate writes and retain both responses. [Amazon SageMaker AI shadow testing](https://docs.aws.amazon.com/sagemaker/latest/dg/model-validation.html) duplicates part of the traffic and withholds candidate responses from callers. This reveals how recommendations differ. When decisions change outcomes or their observability, outcomes under the original action cannot stand in for outcomes under the alternative.

If a new encoder changes column identities and the old predictor cannot interpret them, forcing all four old–new combinations yields invalid comparisons. Compare the two compatible complete procedures. Identify the earliest changed interface and effects that remain inseparable. Roll back temporarily if justified, after verifying that the previous procedure still meets current eligibility and withdrawal requirements.
