# Choose a family or a different strategy

Chapter I · [§1](feasibility.md) · [§2–3](support.md) · **§4–5** · [§6–8](comparison.md)

Compare the errors each candidate can correct on the supplied features. Include a direct fit when proposing a correction. Check §4.5 if rare events drive the choice.

[4. Choose a family and a first implementation](#4-choose-a-family-and-a-first-implementation) · [5. Decide when to change the modeling strategy](#5-decide-when-to-change-the-modeling-strategy)

## 4. Choose a family and a first implementation

Use comparable project evidence first. Otherwise select a starting point from the structure and support identified in §§2–3. The sections below are independent entry points. Their order does not prescribe the order of trials.

### 4.1 Regularized linear and generalized linear models

**Favor a regularized linear predictor when the features already express the main distinctions or many sparse items each contribute a little evidence.** A coefficient shares information across all observations with the feature. If the effect changes frequently with other fields, a common coefficient can introduce systematic error.

| Condition | Starting point | Strong alternative |
|---|---|---|
| Continuous response, conditional mean required, correlated predictors share signal | [Ridge regression (`Ridge`)](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) with a solver compatible with the storage format | If errors show repeatable curvature, add basis functions or compare an additive model. |
| Sparse binary or multiclass data, probabilities required | [Regularized logistic regression (`LogisticRegression`)](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) with sparse inputs | For effects that vary with context, compare justified interactions or boosting. Verify final probabilities. |
| Sparse classification, only class decisions required | [Linear support vector classifier (`LinearSVC`)](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html) | Compare regularized logistic regression on the same features under the final decision rule. |
| Fixed feature map, known class set and batched input or label updates | Incremental [`SGDClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDClassifier.html) with explicit `log_loss` for logistic loss | Compare periodic batch fits at the same cutoff. Check order sensitivity, update deadlines and quality losses. |

Provide the full set of classes on the first call to `SGDClassifier.partial_fit`. Batch input reduces memory for training examples. Coefficients and required optimizer state still need to fit.

Choose response distribution, link and regularization separately. Logistic regression admits several penalties. Without a reason for many exact zeros, start with several $L_2$ strengths. Add $L_1$ or elastic net when sparsity or selection costs matter. Consider feature scale and penalty strength together. Different scales and loss normalizations can yield different shrinkage for the same nominal coefficient. See [Friedman, Hastie and Tibshirani (2010)](https://www.jstatsoft.org/article/view/v033i01) and [Chapter IV §§3.2–3.4](../linear/penalty.md#32-compare-implementations-on-a-common-loss-scale) for matching loss scales and choosing an initial penalty range.

Sparse training data can require dense parameters. For $s$ nonzero entries in a request, sparse dot products for $C$ scores take $O(Cs)$ work. Dense coefficients can still occupy $Cp$ values, with additional per-coordinate training state. See [Fan et al. (2008)](https://www.jmlr.org/papers/volume9/fan08a/fan08a.pdf) on large sparse classification and [McMahan et al. (2013, §3 and Table 1)](https://doi.org/10.1145/2487575.2488200) on nonzero coefficients and click prediction quality. Check optimizer and feature index storage before estimating total memory.

**Changing vocabularies and classes.** New terms change the input space. New target classes change the output space. For a fixed vocabulary, measure how many new terms are dropped and the errors on affected observations. If terms keep arriving and rebuilding is costly, use [`HashingVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.HashingVectorizer.html) for a fixed column count and update the linear predictor. Collisions prevent independent coefficient estimation. Under suitable randomization, [signed feature hashing](https://arxiv.org/abs/0902.2206) helps cancel inner product bias in expectation. Collisions persist in a particular mapping.

Start with the documented `n_features=2**20` if it fits the memory budget. Compare smaller and larger dimensions across successive periods. Check rare terms, requests rich in new terms, parameter memory and throughput. Save tokenization, dimension and sign conventions. A changed mapping invalidates reuse by column number. Prefer a traceable vocabulary if a term's influence must be explained or removed separately. Hashing cannot introduce new output classes.

**Missing values and outputs.** The ridge, logistic and linear support vector implementations above usually require prior handling of missing values. Include imputation statistics, indicators and update costs. For probabilities, compare the whole procedure for converting `LinearSVC` decision scores with regularized logistic regression. See §4.5 on calibration resources for rare events.

### 4.2 Gradient-boosted decision trees

**Consider gradient boosting early when heterogeneous fields have meaningful coordinate values and the main thresholds and conditional interactions remain implicit.** An ordinary additive tree model gives the raw score

$$
F_M(z)=F_0(z)+\sum_{t=1}^{M}\nu_t h_t(z).
$$

At each round, local loss information determines a correction $h_t$ of scale $\nu_t$. With independent split selection by node, a field can have different thresholds in different regions. [CatBoost symmetric trees](https://catboost.ai/docs/en/references/training-parameters/common) share a test at each level, yet different paths can still reach different leaf outputs. Inspect support for each leaf in both designs.

With a constant start and only one single-coordinate split per constant-leaf tree, the raw score remains additive in the supplied coordinates. Successive splits on multiple fields along one path allow within-tree interactions. A single split can already express interactions between raw fields if the representation includes crosses. See [Friedman (2001) on tree size and interaction order](https://doi.org/10.1214/aos/1013203451).

Four common implementations handle declared categorical fields directly. Compare what they estimate, how they route missing inputs and how the service preserves category identities.

| Starting point | When to prioritize it | First implementation checks |
|---|---|---|
| scikit-learn [`HistGradientBoostingClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) or [`HistGradientBoostingRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) | A histogram baseline in an existing scikit-learn project without added dependencies | Per categorical field, nonmissing training cardinality must fit `max_bins`, at most 255. Unseen values follow missing routing. Where no missing samples informed the split, missing inputs go to the larger child. |
| [CatBoost](https://catboost.ai/docs/en/features/categorical-features) | Repeated levels and plausible value from categorical combinations | Low-cardinality fields can use one-hot tests. Others can form statistics and restricted combinations. The [numeric missing policy](https://catboost.ai/docs/en/concepts/algorithm-missing-values-processing) does not apply to categories. Map missing categories to a reserved identifier. |
| [LightGBM](https://lightgbm.readthedocs.io/en/stable/Features.html) | Assess leaf-wise growth, histogram costs or grouped category splits | [Categorical splits](https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html) can search groups ordered by node statistics. Negative codes indicate missing values. Absent sparse entries default to zero. `zero_as_missing` treats implicit and explicit zeros as missing. |
| [XGBoost](https://xgboost.readthedocs.io/en/stable/parameter.html) | Existing training and serving support, with a need to compare one-hot and set splits | Declare types through a supported interface, such as a Python data frame with `enable_categorical=True` and `tree_method="hist"`. Check [recoding and serialization](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html). Tree boosters treat absent sparse entries as missing, usually differently from explicit zeros. |

**Category statistics.** If high-cardinality levels recur too rarely for stable individual effects, compare category splits with target statistics. [CatBoost ordered target statistics](https://proceedings.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf) use earlier matching records in a permutation, optionally with prior smoothing. This reduces direct use of a row's own label in its representation. Ordered statistics restrict the labels used in encoding. Ordered boosting estimates gradients using models fitted on preceding observations. A random permutation need not respect event time. Restrict label access inside each training window.

Raising CatBoost's [combination complexity limit](https://catboost.ai/docs/en/references/training-parameters/ctr) adds candidates, many with little support. Start with single-field statistics, then allow the required interaction order. Inspect rare levels, unseen combinations and entirely new levels separately. Shared splits in symmetric trees may reduce local overfitting but cannot supply history for an unseen level. See §6.2 for inference costs.

**Missingness.** Replay representative known and unknown levels, missing values, explicit zeros and absent sparse entries through training and serving. XGBoost tree boosters and scikit-learn histogram boosting can learn missing directions at splits. CatBoost's default numeric `Min` mode orders missing values before observed values. Change the representation first if an interface conflates distinct states. Native handling can remove pipeline steps without guaranteeing quality after collection changes.

Reuse a suitable existing implementation first. Compare libraries when category handling, split precision, memory or update time could affect the decision. Depth, leaf limits and minimum support differ in meaning. Equal values need not give equal complexity. For implementation-specific starting points in Chapter V, see [scikit-learn §5.1](../boosting/histogram.md#51-start-with-a-reproducible-fit), [XGBoost §6.1](../boosting/xgboost.md#61-identify-limits-on-growth-from-a-histogram-baseline), [LightGBM §7.1](../boosting/lightgbm.md#71-decide-which-leaves-warrant-further-splitting) or [CatBoost §8.1](../boosting/catboost.md#81-decide-how-much-category-processing-is-worthwhile).

**Replacing a linear model.** Look for persistent conditional errors on independent predictions. For curvature in one field, adding a basis is a strong alternative. For many conditional boundaries, compare a suitably regularized current model with boosting that permits interactions. To assess the contribution of interactions, also fit a main-effects-only boosted model, tuning rate, iteration count and stopping for each. A win for the more flexible procedure does not establish any specific interaction.

### 4.3 Random forests and extremely randomized trees

If local partitions help but a single tree selects unstable splits under resampling, compare averages of randomized trees. Boosting corrects current predictions in sequence. Random forests diversify trees by varying samples and candidate features. Extremely randomized trees (Extra Trees) also draw candidate thresholds randomly before selecting a split. Sampling can differ by implementation. See [Breiman (2001)](https://doi.org/10.1023/A:1010933404324), [Geurts et al. (2006)](https://doi.org/10.1007/s10994-006-6226-1) and the [scikit-learn implementation](https://scikit-learn.org/stable/modules/ensemble.html).

At a fixed input, suppose repeated draws of both training data and tree randomness give real-valued tree predictions with common variance $v$ and pairwise correlation $\rho_T$. For $B$ trees,

$$
\operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B}T_b\right)
=v\left(\rho_T+\frac{1-\rho_T}{B}\right).
$$

Only the term decreasing with $B$ shrinks as trees are added. On a fixed dataset, averaging independent tree randomizations stabilizes the result but leaves systematic errors due to that dataset. This variance calculation does not give the classification error rate.

- **Start with a random forest** if the data support several competing partitions, development predictions stabilize with more trees and the serving budget permits. Try `RandomForestClassifier` or `RandomForestRegressor`.
- **Compare Extra Trees early** if resampling shifts the best thresholds substantially and fine searches take much of the fitting time. Check narrow ranges and minority classes with `ExtraTreesClassifier` or `ExtraTreesRegressor`. Match sampling to isolate threshold randomization, as in [Chapter VI §1.2](../forests/fit.md#12-give-both-forests-comparable-starting-conditions) and [§2.4](../forests/fit.md#24-separate-algorithm-effects-from-configuration-effects).
- **Change direction** when additional trees stabilize results across seeds but a conditional error persists. Inspect leaf support and available fields, then compare boosting or a relevant feature transform. Once changes are negligible, more trees still add storage and traversal costs.

The [scikit-learn random forest classifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) can handle missing numeric values. Verify the version, criterion and input format before removing imputation. Check calibration of probabilities averaged from class frequencies in leaves, especially in regions with few events.

For conditional quantiles, compare [direct quantile fitting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) with [quantile regression forests](https://www.jmlr.org/papers/v7/meinshausen06a.html). The distribution of tree means in ordinary regression forests generally differs from the conditional response distribution.

### 4.4 Neighbor-based predictors

**Compare neighbors with a periodically refitted global model when similar cases have demonstrated predictive value and recent outcomes need to enter predictions quickly.**

For fixed representations, use exact retrieval with [`KNeighborsClassifier` or `KNeighborsRegressor`](https://scikit-learn.org/stable/modules/neighbors.html) as a reference for index optimization. For a meaningful similarity boundary, try a fixed radius and specify the action when no eligible reference qualifies. Use §3.2 to assess coverage and errors. For the initial neighborhood size, radius and fallback comparison, see [Chapter VII §1.1](../neighbors/reference.md#11-what-should-the-first-comparison-establish) and [§3](../neighbors/estimate.md#3-choose-a-neighborhood-using-local-error-and-independent-support).

Many distances require comparable coordinates. Shared imputed values can produce spurious similarity. Scaling missingness indicators can change neighbor order. Check quality by the number of jointly observed fields. For distances restricted to those fields, specify minimum overlap and a fallback for incomparable pairs.

For fixed embeddings, compare a linear classifier with cosine neighbors on normalized vectors. Fix the encoder version and evaluation cases to assess global separation versus local similarity. To assess a representation change, hold the predictor fixed across representations where possible. Comparing sparse features plus a linear model with embeddings plus neighbors can select a procedure but cannot isolate the encoder's contribution.

For unit-normalized query and reference vectors $u,v$, $\lVert u-v\rVert_2^2=2-2u^\top v$. For nonzero original vectors, Euclidean distance after unit normalization and cosine similarity thus give the same ordering. Distance weighting can still change predictions. Check the weight function and zero-distance rule.

[Caron et al. (2021, Table 2)](https://openaccess.thecvf.com/content/ICCV2021/papers/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.pdf) report ImageNet validation top-1 accuracy of 79.7% for linear evaluation and 78.3% for weighted neighbors with a small Vision Transformer (ViT-S/8) trained by self-distillation with no labels (DINO). Both freeze the encoder. However, the authors' [linear evaluation](https://github.com/facebookresearch/dino/blob/main/eval_linear.py) by default concatenates class tokens from the last four blocks, while [neighbor evaluation](https://github.com/facebookresearch/dino/blob/main/eval_knn.py) uses the [final class token](https://github.com/facebookresearch/dino/blob/main/vision_transformer.py). To isolate predictor effects, supply identical vectors to both procedures.

Let $A$ denote requests assigned to local prediction under a prespecified coverage rule. Route the rest to a fallback. For a loss defined per request, total risk is

$$
R=P(A)\,\mathbb E[\ell_{\mathrm{local}}\mid A]
  +P(A^c)\,\mathbb E[\ell_{\mathrm{fallback}}\mid A^c].
$$

Evaluating only successful retrievals omits the second term. Changing the coverage threshold changes both conditional populations. Recompute on the same full set of requests. For metrics such as area under the receiver operating characteristic curve, combine final predictions before applying the original scoring rule.

[Uber's report on Elasticsearch, Logstash and Kibana (ELK)](https://www.uber.com/us/en/blog/elk/) describes two update schedules. Completed trip results enter the retrieval index through messaging, while an offline service selects the neighbor count and weight parameters. If new labels must enter predictions quickly, measure the delay from label arrival to retrieval first. Then compare quality and cost with an incremental linear predictor or periodic refitting. The report does not rank all three under matched conditions.

### 4.5 Account for probability requirements with rare events

Establish prevalence, the costs of wrong decisions and required probability accuracy separately. Rarity alone does not justify equal total weight for both classes. To reduce missed events, first assess decision thresholds on available probabilities. To deliver population probabilities, account for how resampling and weighting change the target.

Let $p(x)$ be the event probability in the target population. Suppose random retention within classes has rates $s_1,s_0>0$ independent of $x$ given class. By Bayes' rule the event probability in the sample is

$$
q(x)=\frac{s_1p(x)}{s_1p(x)+s_0[1-p(x)]}.
$$

Keeping fewer negatives proportionally, $s_0<s_1$, gives $q(x)>p(x)$ for $0<p(x)<1$. The unrestricted population optimum of binary log loss with constant class weights has the same form with weights replacing retention rates. Finite-sample scores need not equal $q(x)$. Sampling by difficulty or synthesizing examples invalidates direct use of this correction without additional assumptions. See [Dal Pozzolo et al. (2015)](https://ieeexplore.ieee.org/document/7376606/).

| Design | Additional evidence | Selection consequence |
|---|---|---|
| Regularized logistic regression | Assess unweighted probabilities without resampling in the target population and critical range. | If accurate enough, retain a strong comparator without a separately fitted calibrator. |
| `LinearSVC` | The interface supplies decision scores without `predict_proba`. A probability mapping needs scores and labels. | Superior classification scores alone cannot justify probability delivery when independent events are too scarce to verify that mapping. |
| Random forests or boosting | Check systematic bias at low probabilities and high risks using observed frequencies, bin denominators and probability losses. | Compare raw and calibrated outputs. Include fit, storage, online prediction and revalidation costs after each retraining. |

**Allocate calibration observations before comparing models.** For a frozen predictor, use a separate sample for calibration. If a holdout leaves too few training events, generate out-of-fold predictions under the original grouping and time rules. Exclude each calibration label from fitting the predictor that produced its score. A single refit and an ensemble of fold models differ in operating cost. Verify transfer of the mapping to the version that will serve requests.

For a binary decision score with limited calibration data, consider Platt scaling before fitting a more flexible isotonic curve. Its logistic mapping has few parameters. Keep unadjusted probabilities as a comparator when the predictor already provides them. Evaluate feasible options on data independent of selection and calibration, with target prevalence or appropriate weights. Count independent events and nonevents at fitting, calibration and evaluation, particularly in the decision range. If evidence is insufficient, retain the simpler feasible procedure or report probability quality as unverified. See [Niculescu-Mizil and Caruana (2005)](https://doi.org/10.1145/1102351.1102430), the [calibration guide](https://scikit-learn.org/stable/modules/calibration.html) and [Chapter XI §§5–6](../predictions/calibration.md#5-decide-whether-to-calibrate-and-which-method-to-use) for score definitions, target smoothing and fitting.

## 5. Decide when to change the modeling strategy

### 5.1 Compare direct prediction with correction of a reference estimate

Given a reference estimate $b$ at prediction time, retain it, predict $Y$ directly or fit $Y-b$ and add back $b$. To isolate the correction strategy, give both learned alternatives the same eligible information $Z$, including $b$. Let $\mathcal H$ denote the candidate function class.

| Design | Prediction | Implication |
|---|---|---|
| Retain the reference | $b$ | Additional learning must justify its cost. |
| Predict directly | $f(Z)$, $f\in\mathcal H$ | Learn how to use the reference and other fields. |
| Fit an additive correction | $b+h(Z)$, $h\in\mathcal H$ | Learn deviations from the reference. |

Absolute error obeys $\lvert Y-(b+h)\rvert=\lvert(Y-b)-h\rvert$. If $Z$ determines $b$, the conditional median shifts accordingly. Performance differences often depend on the function class, regularization and data support.

If $b$ is already a column with a free, unpenalized coefficient, the two linear fits can simply reparameterize the same problem. A coefficient $\alpha$ in direct prediction corresponds to $\alpha-1$ in the correction. Applying the same quadratic penalty to these respective coefficients shrinks the final coefficient toward 0 and 1, respectively. A direct tree fit with constant leaves must approximate even a known continuous trend by steps. A correction tree only approximates the residual. Sample and extrapolation requirements can then differ.

**Choose the comparison.** Prioritize correction if the reference is stable, errors are simpler than the original response or extrapolation requires the existing trend. For nearly constant bias, start with an intercept-only correction. If the sign varies systematically by subgroup, verify the pattern across periods. For expensive or frequently revised references, also fit without $b$ to value removal of that dependency. Reconstruct historical errors using the estimates actually available then. Check whether an upstream learner used the predicted row's own label.

**Check availability.** Include fallback results for requests without $b$. If no request supplies it, exclude both correction and direct models using $b$ and redefine comparisons on remaining information. Report coverage and final errors separately for revised, late and missing references. See §7.5 for weekly updates and [Chapter II §8](../targets/correction.md#8-decide-whether-to-predict-directly-or-correct-a-reference-estimate) for the loss and weighting implications.

### 5.2 Decide whether a requirement justifies a specialized model

Use [Chapter VIII §1](../specialized/selection.md#1-when-to-change-the-model-structure) if straightforward changes to ordinary models still leave a clear requirement unmet. Identify a testable benefit for each additional structural assumption.

| Requirement | Simpler comparison | Further option and decision criterion |
|---|---|---|
| Allow nonlinearity but restrict interactions | Linear model with univariate bases or boosted stumps | [Generalized additive models with selected pairwise interactions](https://doi.org/10.1145/2487575.2487579), including the [Explainable Boosting Machine](https://interpret.ml/docs/ebm.html). Check whether univariate curves suffice and whether permitted interactions improve independent results. |
| Rare combinations of individually familiar categories | Main effects and selected explicit crosses | [Factorization machines](https://doi.org/10.1109/ICDM.2010.127) share interaction information through inner products of low-dimensional factors. Test unseen combinations and handle entirely new levels separately. |
| Unequal group sizes and a need for group effects | A shared model with and without regularized group indicators | [Mixed effects and partial pooling](https://mc-stan.org/learn-stan/case-studies/pool-binary-trials-rstanarm.html) shrink smaller groups toward the population. Evaluate known and new groups by available history. |
| A domain similarity and a need for a global fit across examples | Neighbor average using the same similarities | For a standard [kernel support vector machine](https://scikit-learn.org/stable/modules/svm.html), require symmetry and a positive semidefinite Gram matrix for every finite sample. Compare the gain, solver costs and number of records retained for prediction. |
| A finite set of executable rules | Determine permitted fields, branches and exceptions. | Verify coverage and quality of a [single constrained tree](https://scikit-learn.org/stable/modules/tree.html) at allowed depth and leaf count. A surrogate explanation cannot substitute for the actual rules. |

Some requirements change the task. If all that is known is that an event has yet to occur, establish the censoring mechanism and time quantity of interest. For a full predictive distribution, specify the properties that require verification. Identify the capability absent from the current model and investigate appropriate methods and evaluation criteria separately.
