# Isolate training examples and fit target encodings

Chapter IX · [§§1–2](scope.md) · §§3–4 · [§5](scores.md) · [§§6–7](state.md) · [Sources](state.md#references)

## 3. Generate out-of-sample features within the eligible training data

### 3.1 Separate evaluation holdouts from holdouts for generating training features

An **evaluation holdout** measures how the complete design performs on new requests. A **training-row holdout** supplies features for a subset of downstream training rows. The first protects the evaluation. The second lets the downstream model learn from values more like those it will receive on new requests.

Let $T$ denote the training set available for development in this evaluation and $H$ the examples reserved for evaluation. Within $T$, take a batch $B$ of training rows requiring features and define the data $A_B$ eligible to fit their upstream components. First assume a fixed state during evaluation and requests arriving individually.

1. **Isolate $H$ first.** Keep mappings, preprocessing, parameter selection and upstream models determined from the current data within $T$. Check the provenance and permitted use of any fixed external resources.
2. **Determine $A_B$.** Exclude $B$ and related records that the task prohibits sharing from $T$. Apply timing and label availability restrictions to the remainder. Different steps can admit different labeled and unlabeled examples.
3. **Generate features for $B$.** Select parameters, fit preprocessing, construct mappings and train upstream models using only $A_B$. Generate features for $B$ and align the outputs with the original requests.
4. **Prepare state for $H$ separately.** Refit on eligible training data or retain the permitted combination of fold models according to the design. Generate inputs for $H$ without its evaluation outcomes. Fit the downstream model on the training inputs from step 3.

Each part of a partition of $T$ is a fold. Rotating the folds through the role of $B$ and combining the results for downstream training is **cross-fitting**. The resulting features are **out-of-fold (OOF) values**.

If a column of out-of-fold scores is generated on the full table before separating $H$, the model scoring a training row may have seen labels from $H$. Evaluation labels can enter training through other rows even when a row's own label never influences its score. Reassess eligibility for reuse whenever the outer holdout changes.

**Set aside validation data before tuning even the downstream model alone.** Splitting an existing out-of-fold table can expose other training features to validation labels. Regenerate the required out-of-fold columns within the remaining training data and transform the validation set with state learned there. A separate $H$ untouched by fitting and selection remains available for final evaluation.

The same issue affects out-of-bag estimates in random forests. A tree can receive inputs derived from a row's label even if its bootstrap sample excluded that row. Smith et al. (2024) found that target encoding on all training data before sampling for individual trees can underestimate out-of-bag error and inflate feature importance. Evaluate the full procedure on data excluded from encoding.

### 3.2 Select holdout units according to the relationship between new and existing data

Match the evaluation holdout and each layer of training-row holdouts to the deployment population. Apply the relevant group and time restrictions to tuning, early stopping and calibration splits.

| New requests | Isolation for training features | Information that may remain |
|---|---|---|
| New records approximately exchangeable with training rows | Split by record only if the corresponding fit excludes copies and derived rows that share the held-out outcome. | Statistics from other eligible training records |
| Unseen entities, source items or groups | Keep all rows of an entity, item or designated group together. For multiple memberships, trace links that convey excluded outcomes. | External references and higher-level statistics available for new entities |
| Later requests for known entities | Generate features in chronological order, using confirmed historical outcomes available then. | Genuine history, excluding later reports and the current outcome |
| New groups first appearing in the future | Restrict both time and group membership. Reproduce first appearances in historical training. | Common statistics and fallback mappings available to new groups |
| A batch answered together before outcomes return | Use the same prior state throughout the batch. Keep pending results from influencing other requests. | Inputs available for the entire batch before prediction and permitted historical state |

Shared entities or neighborhoods can correlate records. Dependence alone cannot establish leakage. Match isolation to the intended generalization target. If deployment includes both familiar and new entities, construct and assess the two kinds of requests separately. Assess overall performance using the actual request mix (Roberts et al., 2017, Rabinowicz & Rosset, 2022).

Start by tracing **different records of the same outcome**. Details of one event, fragments of a source item, a test result shared across a batch and revisions of one outcome can all return held-out information to training. Removing only the current row number leaves these paths open. A common attribute alone need not require isolation of the entire class if it cannot convey an excluded outcome.

### 3.3 Apply timing restrictions to each fit and each batch of features

For every chronological batch, specify its fitting cutoff, when the state takes effect and when requests receive predictions. If serving holds state fixed, offline generation must also refrain from incorporating labels row by row. If historical statistics refresh independently of model parameters, reconstruct their separate update schedules.

**Check what overlaps between windows.** Several requests may use the same observed history. Exclude a training label if confirming it requires observations after the applicable holdout prediction or if it contains a target event reserved in this evaluation. Use actual outcome intervals, reporting delays and related facts. A fixed gap in row counts cannot account for irregular timing, unequal observation horizons and late labels.

Suppose requests arrive at the same time daily, the horizon is 30 days, results are ingested immediately at maturity and the cutoff includes that instant. For a full-horizon proportion fitted on day 40, the latest eligible request is day 10. With two additional days for ingestion, it is day 8. More recent records may still contribute other inputs when available.

For early requests without eligible history, initialize from earlier independent data or a fixed prior available then, or reserve an initial period for accumulating observations. If deployment includes this stage, retain its fallback cases in training and evaluation. A population mean estimated later cannot fill the earliest requests.

**Check precision by period for expanding training windows.** Short early histories can yield unstable encodings and upstream predictions and more frequent fallback. Compare eligible counts, fallback rates and subsequent errors by generation period. Consider supplying each estimate with the number of eligible records in its category or distinct entities available then after exclusions. With sufficient history, compare fixed rolling and expanding windows on the same future requests to see whether additional history offsets discrepancies between older data and current cases.

**Outer splits do not automatically govern internal splits.** Specify eligible training and holdout sets within encoders, calibrators and stacking models. Generate inputs externally by batch if a component cannot express the restrictions.

In ordinary partitioning, every row often serves as a holdout once. An expanding window can leave the initial accumulation period without any held-out predictions. Repeated splits can give a row several predictions. If a tool requires exactly one holdout per row, specify the eligible rows and how to handle uncovered ones. Combine predictions only if each respects the row's exclusions, their meanings agree and an equivalent combination is feasible for new requests (scikit-learn, *TargetEncoder*).

### 3.4 Specify which steps held out the row

If a row was excluded from parameter estimation but its label influenced algorithm selection, stopping iteration, smoothing or a score threshold, the score is held out only with respect to parameter estimation. For a fully out-of-sample score, restrict those choices to $A_B$ or determine them in advance on independent data.

**Keep the scoring fold out of early stopping.** Using $B$ as the early-stopping validation set (`eval_set`) in XGBoost, then predicting $B$ at the best iteration, lets its labels determine the iteration count (XGBoost, *Python API Reference*). Instead, reserve validation data within $A_B$ under the same group and time restrictions. Once the iteration count is chosen, the model can be refitted for that many iterations on all of $A_B$ before scoring $B$. Alternatively, fix the count in advance on independent data.

This issue is distinct from validity of the final evaluation. An untouched $H$ can still evaluate the procedure actually used. Downstream training rows may nevertheless have features that benefit from their participation in selection. The required depth of additional splitting depends on which steps use feedback and which outcomes each output must exclude.

## 4. Fit target encodings from eligible labels

### 4.1 Define what the category statistic estimates

Target encoding constructs inputs from the distribution of outcomes within a category. See [Chapter IV, §8.3](../transforms/sharing.md#83-choose-which-category-differences-a-target-statistic-should-preserve) for how the representation changes with support and which distinctions it can obscure. For a binary target, estimate the proportion with an event within a specified horizon. For a continuous target, consider the conditional mean. For multiple classes, report proportions in a fixed class order. Reconcile differences in observation horizons, exposure units or review mechanisms before using a common reference.

**Separate historical facts from fitted estimates.** A count of confirmed historical events depends on which records the request can access at its cutoff. An estimate of the next request's propensity from similar cases also depends on the fitting data, smoothing method and update frequency. A training-set estimate cannot substitute for a feature defined as a fact already observed at the time. Name the two separately and preserve their distinct populations if both enter the model.

For category $g$, let $n_g$ count records with eligible labels in the current fitting data and $S_g$ sum their outcomes. With reference mean $\mu$ and nonnegative shrinkage strength $m$, one estimator that shrinks toward the reference when $n_g+m>0$ is (Micci-Barreca, 2001, Prokhorenkova et al., 2018, §3.2, Eq. 4)

$$
\widehat\theta_g=\frac{S_g+m\mu}{n_g+m}.
$$

For $n_g>0$, the category mean receives weight $n_g/(n_g+m)$. With equal record weights, $m$ is the number of records whose combined weight equals that of the reference. When $n_g=m>0$, the two means contribute equally. Replication and strong correlation can make counts alone misleading measures of reliability.

For a weighted mean, replace $S_g$ by the weighted outcome sum and $n_g$ by the weight sum. For a rate per unit of exposure, use total events and total exposure and express the reference rate in the same units. In either case use the denominator's units for $m$.

**Subsampling negative cases changes both category means and shrinkage.** Suppose all positives are retained and each negative is retained randomly with a fixed probability $r$, where $0<r\leq 1$. The unadjusted positive fraction in the sample is usually inflated. For a fixed $m>0$, fewer records also increase the influence of the prior.

Under this row-level sampling rule, give retained positives weight 1 and retained negatives weight $1/r$. For sampling by query, use the query's inclusion probability for all its rows, including negatives within a retained positive query (McMahan et al., 2013, §4.6). Under the stated row-level rule, $S_g$ still counts positives within each category. The weight sum estimates the original $n_g$. Use these weights also for a population prior that gives each original record equal weight. Track actual sampled counts and distinct entities separately, since the weight sum cannot measure independent observations. Reconsider $m$ in light of precision after sampling. If weights are rescaled uniformly, scale $m$ by the same factor to preserve the shrinkage fraction. Treat a category left with no sampled records as having no eligible labels.

**Identify the reference population.** Weighting records equally and averaging category means equally can give substantially different references. The scikit-learn target encoder uses the overall training-sample mean. One implementation in the TabPrep benchmark averages the means of categories observed in the training fold with equal category weights (scikit-learn, *TargetEncoder*, Tschalzev et al., 2026, Appendix C.2.1). Choose according to the population of new requests and how well that reference represents rare or unseen categories.

**Choose shrinkage for the expected category mix.** Compare strengths within eligible training data under deployment group and time restrictions. Assess sparse and frequent categories separately, then weigh their expected frequencies and error costs. With a fixed prior, the encoding of an unseen category is identical for every $m>0$. Its value alone cannot distinguish these choices, although downstream predictions can change after refitting. A hierarchical model can also estimate shrinkage from within-group information and between-group differences.

Pargent et al. (2022) found that regularized target encoding performed well in their comparisons on high-cardinality tasks. If categories rarely recur or first occurrences can receive only a common prior, first compare higher-level attributes, historical volume or a design without this encoding.

### 4.2 Trace self-exclusion through the prior and denominator

For each batch of training rows, use the corresponding eligible data for $S_g$, $n_g$, the population prior, higher-level statistics, rare-category pooling and any shrinkage strength estimated from labels. Subtracting the current row from a category total after estimating other quantities on the full table generally leaves paths from its label.

Suppose the category statistic excludes row $i$, but the prior is the arithmetic mean of $N$ labels including its own. Here $n_g$ counts eligible records in its category after exclusion. Holding $m>0$, $n_g$ and all other labels fixed, the coefficient of $y_i$ in the encoding is still

$$
\frac{m}{N(n_g+m)}.
$$

The influence is greater for rare categories. For $n_g=0$ and $m>0$, the entire encoding is the prior. When both are zero, the formula is undefined. Specify a fallback subject to the same label restrictions. An eligible independent prior fixed in advance can be shared across folds unchanged.

For multiple classes, fix class identities and order from the task definition. With a common eligible denominator, a prior vector summing to one and a common shrinkage strength preserve a probability sum of one. Retain the output position for a class absent in a fold. Distinguish absence in the observed fold, inability to estimate a probability and an event impossible under the task definition. Independently fitted binary classifiers need not produce scores that form a probability distribution.

### 4.3 Choose how to encode training rows

| Method | Appropriate conditions | Limitation to address |
|---|---|---|
| Independent reference | A stable historical collection available in advance and independent of current training and evaluation outcomes | Its category coverage and definition of outcomes may differ from those of current requests. |
| Cross-fitting by fold | Records or entities can be partitioned under deployment conditions. | Each fit has fewer examples. A rare category can appear only in the held-out fold. A full mapping for new requests changes fallback frequency and shrinkage. |
| Chronological generation | Only previously confirmed outcomes already incorporated into updates can inform new requests. | Early requests lack history. Updates occur at intervals. Earlier records may still have pending outcomes. |
| Preceding examples in a permutation | The examples satisfy the required exchangeability assumptions and the learning procedure supports ordered statistics. | Early estimates vary widely. Random order cannot reproduce calendar time or automatically isolate other records for the same entity. |

Ordered target statistics use examples preceding the current row in a permutation. CatBoost integrates these statistics into training. Even when records are ordered by event time, time-constrained requests still require separate checks on label confirmation and when fitted state takes effect (Prokhorenkova et al., 2018).

**Leave-one-out encoding can create a relationship confined to the training table.** Suppose four rows share one category and have labels 1, 1, 0 and 0. Encode each row by the mean of the other three. Both positives receive $1/3$ and both negatives receive $2/3$. A threshold separates them perfectly. Every new request receives $1/2$. The category itself has no discriminatory power.

More generally, suppose the category contains $n>1$ rows of both classes before exclusion, with $S$ positives. For a fixed prior and finite, nonnegative shrinkage strength the leave-one-out value is $(S-y_i+m\mu)/(n-1+m)$. A positive row always receives a value $1/(n-1+m)$ below a negative row in the same category. Smoothing narrows the gap but preserves the order. The CatBoost paper uses this construction to illustrate a limitation of leave-one-out statistics. Similar negative dependence can affect evaluation and tuning on pooled leave-one-out predictions (Prokhorenkova et al., 2018, §3.2, Austin et al., 2025).

Ordinary folds can also convey fold composition through scores. With few categories, grouped samples or large shifts in base rates, compare feature distributions across folds and new requests. Pay particular attention to fallback values common to an entire fold. If discrimination mainly reflects differences between folds, revise the reference, isolation unit or encoding. Do not compensate by giving the model the fold identifier.

### 4.4 Define outputs under limited support

| Observed state | Possible output | Supporting information to retain |
|---|---|---|
| Known category with few eligible labels | Shrink toward a comparable parent or population estimate. Use the parent alone if necessary. | Counts of eligible labels or independent sources, or effective exposure, and the reference level used |
| Known category without eligible labels | Treat the eligible count as zero. Use a supported reference or leave the value missing. | Counts of occurrences and pending outcomes. Pending outcomes cannot count as negatives. |
| Category unseen at fitting | Prespecified parent, population prior or independent fallback model | Unseen status and reference version. The prior has predictive meaning only under comparability. |
| Category field missing or inapplicable | Estimate a missing group separately if recording is stable and data suffice. Disable the encoding when inapplicable. | Record missing, unseen and inapplicable states separately. |
| No eligible parent or population reference | Prespecified external baseline, a path without the feature or no value | Why no reference is available. Exclude evaluation labels and future population means. |

For a category with both mature and pending cases, retain counts of all occurrences, eligible labels and pending outcomes separately. For a full-horizon proportion, take the numerator and denominator from the same fully observed cohorts. Adding only early positives from immature cohorts distorts the proportion. Generate counts and fallback indicators supplied to the model under each row's eligibility rules. Do not backfill them from a final table.

If all training requests receive detailed category statistics while most new entities require fallback, regenerate training inputs under conditions representative of new entities. A fallback indicator that never varies in training cannot teach the model how to respond.

**Define release conditions before sharing estimates.** With one known contributor and one outcome, an exact smoothed mean can still reveal that outcome if the prior and shrinkage strength are known. Set minimum release counts according to independent contributors, label sensitivity and other information available to recipients. For smaller groups, aggregate to a higher level, restrict access or suppress the value. Check whether differences between adjacent versions or overlapping groups could disclose individual outcomes. A count threshold alone cannot guarantee confidentiality (UK Office for National Statistics, guidance on statistical tables).
