# Determine what can influence each transformation

Chapter IX · §§1–2 · [§§3–4](exclusions.md) · [§5](scores.md) · [§§6–7](state.md) · [Sources](state.md#references)

**When fitting a feature, first determine which data can influence it. Then determine which examples may use the fitted result.** A center and scale estimated from training data can usually transform those same rows. If a model learns from their labels and passes scores for those rows to a second model, the second model may exploit the first model's memory of the training outcomes. Neither procedure touches the external test set, yet the resulting training features can differ substantially in reliability.

A **prediction request** specifies the entity, prediction time and scope of the target. The **downstream model** receives features. An **upstream model** supplies predictions or representations to it. A **training row** is one training example for the downstream model.

**Fitted state** includes all statistics, mappings, column lists, projections, model parameters and reference collections learned from data that affect subsequent outputs. Even a simple lookup can return values derived from labels. An **out-of-sample feature** for a training row requires the process generating that value to hold out the row and any data the task requires isolating with it.

## Where to start

| Task | First decision | Sections |
|---|---|---|
| Reconstruct training data from historical records | What was known at the time, when labels were confirmed and which parameters were in effect | §§[1.1–1.3](#11-distinguish-four-times-for-each-input), [6.3](state.md#63-schedule-updates-by-the-effective-time-of-each-state) |
| Impute, scale, select columns or reduce dimensionality | Which step first depends on the sample and what the training rows may share | [§§2.1–2.3](#21-trace-every-data-dependent-operation-back-from-the-final-inputs) |
| Reuse a pretrained model or external statistics | Where sources overlap the target task and which choices depend on current task data | §§[2.4](#24-determine-whether-pretrained-components-and-external-data-can-be-reused), [3.4](exclusions.md#34-specify-which-steps-held-out-the-row) |
| Use an outcome rate for a category, entity or group | How to exclude the row and related outcomes, set priors, apply shrinkage and handle sparse support | §§[3.1–3.4](exclusions.md#31-separate-evaluation-holdouts-from-holdouts-for-generating-training-features), [4.1–4.4](exclusions.md#41-define-what-the-category-statistic-estimates) |
| Use scores, calibrated probabilities or outputs from successive models | Which rows to hold out, which outcomes can guide stopping and calibration, and whether scores from different folds can share a column | §§[3.1–3.4](exclusions.md#31-separate-evaluation-holdouts-from-holdouts-for-generating-training-features), [5.1–5.4](scores.md#51-reproduce-upstream-errors-that-new-requests-will-encounter) |
| Finalize training, deploy or update | Which state to keep, when to refit and whether the learned relationship still applies | §§[6.1–6.3](state.md#61-retain-training-features-separately-from-mappings-for-new-requests), [7.1–7.3](state.md#71-locate-changes-in-inputs-state-and-labels) |

## 1. Separate prediction-time information from fitting data

### 1.1 Distinguish four times for each input

A record can first describe an entity awaiting prediction, later acquire a label and eventually contribute to another fit. Keep both the time to which the record refers and the time the system could actually read it. Assess eligibility according to the record's role in the current step.

| Time | What it determines | Distinction to check |
|---|---|---|
| Input cutoff for the request | Which records, versions, historical outcomes and related information the request can use | A retrospectively revised record may carry an early effective date even though the revision was unavailable. |
| Label availability time | When the required evidence is complete, the label is confirmed and its intended use is permitted | Event occurrence, manual confirmation, system entry and permission to train can occur at different times. |
| Fitting cutoff | Which records and labels can influence a fit or update | The selected snapshot may omit data already available when the job starts. |
| Effective time of the fitted state | The first prediction eligible to use a mapping or model version | Approval, index construction and publication can delay use after fitting. |

Reconstruct inputs at each request's cutoff. Apply that boundary to joins, filtering, imputation and aggregation across tables. Selecting members from the latest records before removing future events can leave membership known only in retrospect (Kaufman et al., 2012, Robinson et al., 2024).

Selection of requests, presence of linked records and field missingness can themselves depend on later outcomes or interventions. Restore these conditions as of prediction. Holding out successive batches of training examples cannot remove leakage from a field created only after the outcome.

**The same outcome can supervise training while remaining unavailable as an input to that row.** Consider a request on day 3 whose outcome becomes confirmed and accessible on day 10. A fit with cutoff day 12 can use the outcome for supervision. Reconstruct the row's inputs from what was available on day 3. If a new mapping takes effect on day 14, replay of the values actually served on day 13 still needs the earlier version.

### 1.2 Distinguish training a new design from replaying past service

**Training for future requests.** Reconstruct the raw content available at prediction for each training row. Learn shared transformations from the eligible training data. A principal component projection fitted today for future deployment can transform historical records in that training set. The projection need not have existed when each record arose. Assess the design on subsequent requests excluded from fitting.

**Reproducing values actually served.** Recover the transformations, models, reference collections and any degraded or fallback paths in effect at the time. Later parameters can change values even with exactly the same input columns. Where retention is permitted, keep the values the model received. Store retrospective calculations and explanations of discrepancies separately (Zinkevich, *Rules of Machine Learning*).

**Simulating periodic updates.** Advance fitting cutoffs and effective times on the proposed schedule. At each update use only the data then eligible for fitting. Generate features for subsequent requests from the state in effect. Applying an end-of-period mapping to the entire history evaluates a different procedure and cannot establish the performance of periodic updates.

### 1.3 Assess whether labels represent the target outcome

**Check which outcomes can enter the fit.** Apply [Chapter II, §§6.2–6.4](../examples/labels.md#62-separate-the-input-cutoff-target-window-and-label-confirmation-time) to establish the target window, attribution and confirmation status for each output. At the fitting cutoff, early positives can be known while negatives still await complete follow-up. Treating pending cases as negative misses late positives. Restricting the fit to confirmed cases can overrepresent early positives (Chapelle, 2014).

For final proportions, use cohorts with comparable, complete observation and reporting ([Chapter VI, §6.4](../history/gaps.md#64-distinguish-occurrence-confirmation-and-the-population-underlying-historical-rates)). To use incomplete follow-up, retain observed duration and pending status. Choose an estimator that addresses the relevant censoring or reporting delay and state its assumptions. Shortening the horizon changes the label definition. Apply the change throughout training and evaluation.

**Identify who can acquire a label.** When a previous policy selects cases for review, immediate manual feedback and delayed batch results can describe different populations. Retain review eligibility, outcome source, confirmation time and policy version separately. Repartitioning cannot reveal outcomes for groups never observed. Without additional observations or a defensible correction, restrict conclusions to the observable population (Lakkaraju et al., 2017, Dal Pozzolo et al., 2018).

For revised labels, the revision history available at fitting determines which version the fit may use. A more accurate final label can support retrospective evaluation. Keep the original label when reproducing an earlier mapping as fitted.

## 2. Identify which steps require refitting

### 2.1 Trace every data-dependent operation back from the final inputs

Trace each group of model inputs to its source. If changing the sample could change a feature's definition, parameters or inclusion, identify the fitting or selection procedure responsible. Restrictions apply to parameter estimation data, outcomes used to compare designs and state already learned upstream.

| Operation | What can be shared | What to establish separately |
|---|---|---|
| Fixed unit conversion or prespecified threshold | Formula and constants determined in advance | Include threshold selection in fitting if it used current outcomes. |
| Median imputation, standardization, binning, vocabulary construction or pooling categories by frequency | A transformation fitted within the current training data can usually transform training and held-out rows alike. | Specify statistical units, weights, reference population and unseen-category handling. Justify any use of inputs outside training. |
| Feature selection, principal component analysis (PCA) and other projections | One downstream model usually shares a column list and coordinate system. | Identify the data determining the number of columns, dimension, regularization and projection itself. |
| Nearest neighbors, similarity, novelty or reconstruction error | An independent reference collection or fixed representation | Can training examples retrieve themselves or be memorized? Do new requests have the same opportunity? |
| Category target means, upstream predictions or calibrated scores | Feature meaning, output units and prespecified generation rules | Must generating a training row's value exclude that row and related outcomes from fitting? |
| Pretrained components, external mappings and retrieval collections | Independently obtained fixed state, subject to permitted use | Determine whether pretraining data, adaptation, index contents, prompt examples or version selection depend on the current data. |

Specify how often each record contributes to fitting. Averaging over transactions weights active entities differently from averaging entity summaries equally. Join expansion, resampling and repeated segments alter frequencies, quantiles and class proportions. If oversampling or subsampling negatives serves only model training, prefer fitting target encodings on eligible data before sampling. Reserve representative requests for probability calibration. If only sampled data are available, retain sampling units and inclusion probabilities. For whole batches sampled together, derive each record's weight from the batch inclusion design (McMahan et al., 2013, §4.6).

### 2.2 Restrict fitting even for transformations that use no labels

If new examples arrive individually at deployment, establish the training set first. Estimate imputation values, means, variances, quantiles, category frequencies and projections within it. Apply the fitted state to held-out inputs (scikit-learn, *Common Pitfalls and Recommended Practices*). Unsupervised fitting on the full table exposes the distribution of held-out inputs. Moscovich & Rosset (2022) show that the resulting evaluation bias can have either sign for procedures including variance filtering, pooling rare categories and scaling.

**Determine eligibility at every step.** Authorized unlabeled records can inform vocabulary frequencies or scales. That authorization does not qualify them for an outcome-rate denominator. Conversely, fitting an input distribution on labeled records alone may capture only the reviewed population.

**Self-exclusion can matter without labels.** A training row included in its own reference collection usually has nearest-neighbor distance zero. A new entity lacks that opportunity. Before searching, exclude the same record, copies of the same fact or entities requiring isolation under the task definition. For novelty measured by reconstruction error, assess whether in-sample errors represent those for new entities. Use an independent reference or generate features in held-out batches when necessary (scikit-learn, *Novelty and Outlier Detection*).

**Define batch rules if all unlabeled inputs genuinely arrive before prediction.** Within-batch ranks or statistics adapted to the batch may then be feasible. Specify how the batch forms and closes, whether it includes the current row and whether state persists across batches. Reproduce batch size and arrival order during evaluation. A request requiring an immediate answer cannot use later arrivals. Prior batches can influence subsequent choices and performance in test-time adaptation (Zhao et al., 2023).

### 2.3 Separate selection of a shared transformation from estimation of row outcomes

Using labels within the training set to select columns and then fitting the final model on those columns is usually appropriate for a shared transformation. The columns still contain each row's observations. If all labels determine column selection before the split, held-out labels have already influenced the inputs available to the model. Repeat feature selection within each applicable training set (Ambroise & McLachlan, 2002).

For supervised binning, supervised projections and learned representations, inspect **the actual output**. If fitted jointly within one model, refit the whole system in each training partition. A separate component that closely fits labels can pass that fit to a second learner through estimates on its training rows. Prefer out-of-sample scores, independent data or joint end-to-end fitting in that case. A vector can still convey label information.

In PCA, centering, directions and retained dimensionality can all depend on data. Selecting dimensionality by downstream performance also uses labels. Make this choice only on data authorized for selection. An independent final evaluation set can remain untouched while the rest supports selection. To evaluate the entire selection procedure by rotating holdouts, repeat selection in each training partition (Varma & Simon, 2006, Cawley & Talbot, 2010).

### 2.4 Determine whether pretrained components and external data can be reused

For future requests, fix a component available today and evaluate it on subsequent data. A claim about past predictive capability also requires evidence that the version and its underlying data were available then. Restricting the date in a prompt cannot establish that a model ignored facts learned later (Liu et al., 2026).

| Use | Data and choices to document or restrict |
|---|---|
| Fixed representation extraction | Weight and processor versions, release date, known training corpus and possible overlap with task and evaluation material |
| Comparing frozen versions | Examples and feedback used to select the model, layer, prompt, demonstrations or pooling. Frozen weights leave these choices dependent on task data. |
| Further learning on the task | Inputs and labels used for fine-tuning, continued pretraining, updates to normalization statistics, projections or calibration. Even unsupervised adaptation must respect actual availability. |
| External tables, example collections or indexes | Provenance, available version, attached outcomes and possible identity with the fact in the request. Apply the current cutoff and exclusions during retrieval. |

Distinguish exposure to similar material, identical inputs, paired inputs and answers, and other versions derived from the same original task. Duplicate retrieval catches some problems but can miss paraphrases and task-level overlap. Studies report both memorized content unused on a specific task and related task information missed by simple deduplication (Magar & Schwartz, 2022, Deng et al., 2024, Gorla & Puduppully, 2026).

Check the publisher's model documentation and provenance records first (Mitchell et al., 2019). State the limits of what can be verified. If training or adaptation demonstrably included evaluation answers, obtain unaffected requests for evaluation. To assess performance on unseen content, favor independently sourced examples acquired after the component was frozen, with historical copies excluded. If only existing data are available, restrict conclusions to the tested component and data. Leave the possibility of pretraining overlap explicit.
