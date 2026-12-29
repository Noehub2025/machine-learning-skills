# Preserve distinctions in the model input

Chapter III · [§1–3](availability.md) · **§4–6** · [§7–8](constraints.md) · [§9–10](boundaries.md)

For an unresolved observation state start at §4.1. If zero and absence already have distinct meanings, go to §4.2 and the row for the selected interface. Use §5 for categories and §6 for scaling.

[4. Decide when zeros, missing values and unavailable inputs may share an encoding](#4-decide-when-zeros-missing-values-and-unavailable-inputs-may-share-an-encoding) · [5. Preserve feature identity and compatibility across versions](#5-preserve-feature-identity-and-compatibility-across-versions) · [6. Anticipate how representation changes affect fitting and prediction](#6-anticipate-how-representation-changes-affect-fitting-and-prediction)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. The LightGBM and CatBoost notes use documentation.

## 4. Decide when zeros, missing values and unavailable inputs may share an encoding

### 4.1 Distinguish raw states before choosing fill values

Begin with distinguishable states. Let them share an encoding only when their meanings, the available information, permissible actions and error requirements support merging them. If the evidence supports only sharing a predictive effect, retain the original reasons in monitoring records.

| Raw state | Starting point | Verify before merging |
|---|---|---|
| Measured zero | Retain numeric zero. | Does zero retain its meaning after collection and unit conversion? |
| No events in a fully observed window | Use a zero count and preserve the window or exposure definition. | Were there opportunities to observe events? Was the window complete and the source uninterrupted? |
| Uncollected or still pending | Preserve observable missingness. Distinguish sources and data age as needed. | Could the request distinguish the reasons? Do other fields have different predictive effects when this one is missing? |
| Inapplicable | Record the applicability condition before deciding when to use the field. | Is there a meaningful numeric domain? Can this state share an encoding with an applicable but uncollected value? |
| Parsing failure, suspect unit or out-of-range value | Reject, isolate or fall back as the contract prescribes. Keep the reason. | Is there evidence to treat the value as a particular known state? |
| Entire input block unavailable | Record block availability and validate a path that does not depend on the block. | Does training cover this pattern of joint missingness? Will the alternative remain available in a system-wide failure? |

The request must be able to identify any distinction the model needs. If only a later investigation attributes a timeout to a device failure, the model knew only that the request timed out. Use the cause for diagnosis. Do not backfill it as an input known at prediction time.

### 4.2 Numerically identical sparse matrices can convey different information

Storage determines whether a position has an entry. The estimator determines how to interpret an absent entry. Two matrices equal in linear algebra can therefore present different observation states to the model. For an input-format decision, check the applicable row and trace the values through the actual adapter. Consult the fitting settings only if an unresolved option changes this interpretation.

For an existing fit, check whether the new storage reproduces its input columns, order, values and missing states. Preserve a required indicator or reconstruct the original interface. Dropping a fitted input requires refitting the affected predictor and checking its dependents, even when the new format preserves the same information.

| Interface or implementation | Relevant behavior | Engineering check |
|---|---|---|
| [SciPy 1.15.2 sparse arrays](https://docs.scipy.org/doc/scipy-1.15.2/tutorial/sparse.html) | Explicit zeros and absent entries both appear as zero after conversion to dense form. `eliminate_zeros()` removes explicit zeros. | Check stored positions, values and missingness masks together. |
| [XGBoost 3.2 sparse inputs](https://xgboost.readthedocs.io/en/release_3.2.0/faq.html) | The tree booster treats absent entries as missing. The linear booster treats them as zero. | Check the adapter and `missing` setting. Prevent accidental removal of explicit zeros or designation of zero as missing. |
| [LightGBM 4.6.0 missing values](https://lightgbm.readthedocs.io/en/v4.6.0/Advanced-Topics.html) | By default absent entries count as zero. With `zero_as_missing` enabled, both zeros and absent entries count as missing. | Trace zero, absence and the “not a number” marker (`NaN`) through the same input. |
| [CatBoost numerical missing values](https://catboost.ai/docs/en/concepts/algorithm-missing-values-processing) | The default `nan_mode` of `Min` orders missing values below all observations. `Max` places them above. Both consider a candidate split that isolates missing values. | The tree may choose a different split. `Forbidden` raises an error for missing numeric values in training. Check per-column overrides and test first-time missingness in production separately. |
| [scikit-learn 1.7 histogram gradient boosting, §1.11.1.1.2](https://scikit-learn.org/1.7/modules/ensemble.html#missing-values-support) | Training chooses the direction for missing values by gain. If a feature had no missing values in training, missing cases at prediction go to the child with more samples. | Examine first-time missingness separately to determine whether this default path is acceptable. |

Trees that route missing values at each node can compare the gains from sending missing entries left and right. See [Chen and Guestrin (2016, §3.4, Algorithm 3)](https://arxiv.org/abs/1603.02754). Once the interface converts two states to the same missing marker, the tree can choose a direction only for the merged state. If the task requires a distinction, supply a reliable observation indicator or use an input format that preserves the difference between numeric zero and missingness.

#### Check a suspected conversion loss on a fixed tree

> **Implementation check with one tree and three storage formats**
>
> The XGBoost 3.2.0 check fit a single squared-error regression tree to the dense column $(0,0,1,1,\mathrm{NaN},\mathrm{NaN})$ with responses $(0,0,1,1,1,1)$. It used single-precision input, `DMatrix`, `objective="reg:squarederror"`, `seed=0`, `tree_method="exact"`, `max_depth=1`, `base_score=0`, `eta=1`, `reg_lambda=0`, `min_child_weight=1` and one thread. The observed split was $x<0.5$. The left leaf returned 0 and the right leaf returned 1. Missing values went right.
>
> Construct a three-row, one-column compressed sparse row (CSR) matrix. Store 0 and 1 explicitly in the first and third rows. Leave the second row empty. Use `data=[0,1]`, `indices=[0,0]`, `indptr=[0,1,1,2]` and `shape=(3,1)` to avoid losing the explicit zero in an automatic conversion from dense form. With the same tree, the reported predictions were $(0,1,1)$ for the original matrix, $(0,0,1)$ after conversion to dense form and $(1,1,1)$ after removing explicit zeros from the original CSR matrix.
>
> Conversion to dense form filled the second row with zero. Removing the explicit zero caused the first row to count as missing too. This check establishes how a specific interface reads data for a fixed tree. If a tree happens to route zeros and missing values together, matching predictions do not establish equivalent storage semantics.

### 4.3 What a missingness indicator can capture

Impute a constant $c$ for missing $X_2$ to obtain $\widetilde X_2$ and set $M=1$ when $X_2$ is missing. The representation $(\widetilde X_2,M)$ distinguishes an observed $c$ from an imputed $c$. Whether the model can use the distinction depends on its functional form.

Let $X_1,X_2$ be jointly Gaussian with standard normal marginals and correlation $-1<\rho<1$. Let

$$
Y=\beta_1X_1+\beta_2X_2+\epsilon,\qquad
\mathbb E[\epsilon\mid X_1,X_2]=0.
$$

Assume the error has finite second moment, $X_1$ is always observed and $M$ is independent of the complete data with positive probability for each state. Under squared loss, the optimal predictions with and without $X_2$ are

$$
\begin{aligned}
\mathbb E[Y\mid X_1,X_2,M=0]&=\beta_1X_1+\beta_2X_2,\\
\mathbb E[Y\mid X_1,M=1]&=(\beta_1+\rho\beta_2)X_1.
\end{aligned}
$$

The second identity uses $\mathbb E[X_2\mid X_1]=\rho X_1$. Even with data missing completely at random, adding $M$ to a linear predictor with constant imputation, shared slopes and no interactions can change only the intercept. The slope for $X_1$ cannot vary with missingness. If $\rho\beta_2\ne0$, try adding $M X_1$. Compare with a justified conditional imputation, a tree that allows interactions with missingness or separate models for each pattern. This derivation is a two-dimensional special case of [Le Morvan et al. (2020, Proposition 2.1)](https://arxiv.org/abs/2007.01627).

**The predictive value of an indicator cannot identify the missingness mechanism.** Missingness may be nonrandom when its probability still depends on unobserved values conditional on observed information. Different mechanisms can fit the observed data equally well yet imply different conclusions about unobserved values. See [Molenberghs et al. (2008)](https://doi.org/10.1111/j.1467-9868.2007.00640.x). Specify whether the task concerns outcomes under current observation conditions or after a change in data collection. The latter requires evidence about the new process.

### 4.4 When to continue predicting under a new missingness pattern

Suppose the complete-data distribution remains unchanged. In both environments, the probability of each missingness pattern depends only on the covariates visible under that pattern, with no additional dependence on the outcome. Then the optimal conditional means for each pattern can remain unchanged on common support. [Rockenschaub et al. (2024 preprint, Definition 2 and Theorem 1)](https://arxiv.org/abs/2406.16484) analyze these conditions. Even then, changing pattern frequencies can change overall risk. For per-request loss $L$, let $m$ index the full missingness pattern. Then

$$
\mathbb E[L]=\sum_m P(M=m)\,\mathbb E[L\mid M=m].
$$

Check each pattern's frequency, input distribution and error. If errors within patterns are roughly stable but overall performance declines, first estimate the contribution of the changing mix. If performance also declines within a pattern, investigate collection rules, support and conditional relationships. A previously unseen pattern has no historical error estimate to substitute directly.

With `add_indicator=True`, [SimpleImputer in scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.impute.SimpleImputer.html) adds indicators only for fields with missing values during fitting. To reserve a fixed indicator for every field, explicitly set `features="all"` in [MissingIndicator](https://scikit-learn.org/1.7/modules/generated/sklearn.impute.MissingIndicator.html). This secures the positions. An indicator always zero during training supplies no variation for estimating the effect of new missingness.

For critical fields, check familiar missingness, first-time missingness in one field and loss of a whole block separately. Artificial masking tests routing and sensitivity. If real failures concentrate in particular requests, random masking cannot directly estimate error during an outage. Where support is inadequate and mistakes are too costly, use a verified alternative or abstain under a rule approved in advance.

## 5. Preserve feature identity and compatibility across versions

### 5.1 Trace each field to its final coordinates

The same position can denote different categories, terms or units across versions. Even with identical matrix shapes, ranges and column means, old coefficients, split points and neighborhoods may lose their meaning. Trace at least the source fields, mapping rules, parameter versions and column order. Hash buckets and embeddings are usually irreversible. For audits by key, retain permitted source information separately.

| Change | First response to try | Recheck |
|---|---|---|
| Column order changes with one-to-one correspondence | Restore the old order using stable field and coordinate identifiers. | Coefficients, tree split indices, monotonic constraint vectors and interaction groups |
| Units or centers change with a known conversion | Restore old units exactly at input or verify an equivalent parameter conversion. | Intercepts, thresholds, clipping points, distances and precision |
| Vocabulary, category set or rare-category grouping changes | Use the old map for recognizable items and handle new ones separately. | Splits or mergers of categories and whether the old parameters retain their meaning |
| Sparse and dense blocks are recombined | Fix the output representation and verify the meaning of zero. | Data types, absent positions, memory and estimator input handling |
| Embeddings or their preprocessing change | Test the old, mixed and fully updated combinations separately. | Stored vectors, indexes, classifiers, thresholds and fallback |
| Target classes change | Determine whether the output space was reordered or expanded. | Label mappings, score columns, training support, calibration and decision rules |

If $z'=Pz$ for a known permutation matrix $P$, use $\beta'=P\beta$ to reproduce the old linear score $\beta^\top z$ in the new coordinates. Tree split and constraint indices also need remapping. Restoring the old input order usually makes a saved model easier to verify. If two old categories with different effects have merged, reordering columns alone cannot recover the old model.

Storage format is part of the interface when combining column transformations. With sparse blocks present, [ColumnTransformer in scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.compose.ColumnTransformer.html) returns sparse output only when the estimated density at fit time falls below `sparse_threshold` (default 0.3). The [1.7.1 implementation](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/compose/_column_transformer.py) counts every dense entry and each stored sparse entry, including explicit zeros. If memory permits and absence has the same meaning as zero, `sparse_threshold=0` fixes the output as dense. Category count and density can change on refit, switching the output format even when settings stay fixed. Repeat the interface check in §4.2 if downstream components distinguish absent entries from zeros.

### 5.2 Decide how to predict for new values before choosing a category encoding

For an integer-coded nominal field, check whether the estimator interprets the integers as category identities or magnitudes. Numeric treatment imposes a common slope in a linear model, limits a single axis-aligned tree split to separating two contiguous ranges of codes and turns code differences into distances for neighbors. If the codes have no inherent order, renumbering changes these restrictions.

| Relationship to preserve | Suitable starting point | Boundary cases to resolve |
|---|---|---|
| Separate effects for observed levels | One-hot encoding with appropriate regularization | Reference level, unknown levels, pooling rare levels and absence of the entire block |
| Ordered levels without equal spacing | Ordered threshold indicators or a representation that supports ordered splits | Does the task require order, monotone effects or equal increments? |
| Splitting by subsets of categories | Native categorical inputs supported by the implementation | Category dictionary, valid codes, cardinality limits and the relationship between unknown and missing values |
| Sharing information across many rare levels | Smoothed statistics subject to eligibility rules or partial pooling | Historical support, label availability and predictions for new groups. Follow §3.2 for supervised statistics. |
| Growing vocabulary with fixed dimensionality | Feature hashing with field identity in the key | Collisions, signs, compatibility with the old model and separate protection for important terms |

For an input level $x\in\{1,\ldots,K\}$, a linear term $\beta x$ assumes a change of $\beta$ for every one-level increase. With

$$
f(x)=\alpha+\sum_{k=1}^{K-1}\delta_k\,\mathbf 1\{x>k\},
$$

the increment is $f(k+1)-f(k)=\delta_k$. Requiring every $\delta_k\ge0$ ensures a nondecreasing effect while allowing unequal increments. With interactions, also check the total increment at different values of the other variables. Here the input is ordered. For an ordinal output, separately specify the target in terms of class probabilities or cumulative probabilities.

**Where does an unknown value go?** With `handle_unknown="ignore"`, [OneHotEncoder in scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.OneHotEncoder.html) maps an unknown category to all zeros within the field's block. With `drop="first"`, the omitted reference level also maps to all zeros. The `infrequent_if_exist` setting maps new values to an infrequent group only if fitting created one. Dropping that group after pooling removes its separate column. Inspect `infrequent_categories_`, `drop_idx_` and actual transformed values. If the task distinguishes unknown and reference levels, retain a separate coordinate, other reliable distinguishing information or a separate path. An unknown-level column that is zero throughout training can flag identity but provides no evidence for estimating its own effect.

**Minimal check.** Fit `OneHotEncoder` on a single column with values A and B, using `drop="first"`, `handle_unknown="ignore"` and `sparse_output=False`. Transform A, B and C in order. The reported outputs were 0, 1 and 0. If the rules require different treatment for A and the unknown C, the encoding alone supplies a counterexample. No predictor fit is needed.

**Verify category identity separately for native interfaces.** Hold the model and other fields fixed. Test reordered codes, a valid new value and a missing field separately. Different interfaces may interpret the same integer differently.

| Implementation | How categorical values enter | Checks for missing and unknown values |
|---|---|---|
| [scikit-learn 1.7 histogram gradient boosting](https://scikit-learn.org/1.7/modules/ensemble.html#categorical-features-support) | Specify categorical columns explicitly or identify them by categorical data type. | Unseen categories count as missing. Preserve any required distinction before the input reaches the model. |
| [LightGBM 4.6.0](https://lightgbm.readthedocs.io/en/v4.6.0/Advanced-Topics.html#categorical-feature-support) | Codes convert to signed 32-bit integers. Negative values count as missing. | An upstream code of $-1$ for a new level merges it with missingness. Check the shared training and serving dictionary and reserved codes. |
| [XGBoost 3.2 Python interface](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/categorical.html) | For supported data frames, use categorical types and `enable_categorical=True`. The interface can recode values by identities saved during training. | Keep category label types consistent. Recoding aligns known codes but cannot decide where a genuinely new level belongs. Set a mapping, fallback or retraining rule in advance. |
| [CatBoost categorical inputs](https://catboost.ai/docs/en/concepts/faq) | Specify columns with `cat_features` and supply integers or strings. Convert floating-point values and `NaN` according to the contract first. | Strings `"1"` and `"1.0"` are distinct keys. Reserve a missing code that cannot collide with valid categories. Numeric `nan_mode` does not define categorical missingness. |

CatBoost uses [one-hot encoding](https://catboost.ai/docs/en/features/categorical-features) for some low-cardinality fields. An unseen value fails equality tests against known values. With [target-based category statistics](https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic), a key with zero historical count [falls back to the prior term](https://github.com/catboost/catboost/issues/18). The frequency-based `Counter` uses a different counting formula. Even when a statistic returns the prior, other fields and subsequent tree splits still affect the prediction. The prior is not the final predicted probability.

Distinguish three kinds of novelty. In a new combination of two known categories, the individual main effects may still have support. A new input category lacks its own historical effect but can use other fields, shared parameters or fallback. A new target class requires an output space that can express the new outcome. Review fitting and probability columns. An “other” category on the input side cannot solve this problem.

### 5.3 When to use feature hashing for a growing vocabulary

A stable vocabulary suits tasks that need explanations or constraints by term, or audits of rare terms with costly errors. Consider feature hashing when new terms arrive continuously, rebuilding the vocabulary frequently is impractical and some parameter sharing is acceptable. Keep field names, tokenization, character normalization, composite key format, hash function, dimension and sign rule consistent.

Let $h_{\mathrm{hash}}(j)$ map original key $j$ to one of $m$ buckets, with sign $\sigma(j)\in\{-1,1\}$. The compressed representation and linear score are

$$
z_k=\sum_{j:\,h_{\mathrm{hash}}(j)=k}\sigma(j)x_j,\qquad
\theta^\top z=\sum_j \sigma(j)\theta_{h_{\mathrm{hash}}(j)}x_j.
$$

Keys in the same bucket must share a coefficient magnitude. Even when they never occur in the same request, updating one affects the other. For two fields whose effects require independent constraints, reserve separate coordinates or disjoint bucket ranges. Field prefixes distinguish keys of the same name but still permit collisions.

Suppose distinct keys map independently and uniformly to buckets. Among $q$ distinct keys, each pair collides with probability $1/m$. The expected number of colliding pairs is

$$
\mathbb E[C]=\frac{q(q-1)}{2m}.
$$

Here $q$ can count the active keys in one request or all distinct keys in a time window. The two counts measure different risks. With independent symmetric random signs, the compressed inner product for fixed inputs has expectation equal to the original inner product over random mappings. See [Weinberger et al. (2009, revised version, §3, Lemma 2)](https://arxiv.org/abs/0902.2206v5). This expectation does not guarantee accuracy for one fixed production map. Unbiased inner products alone cannot establish fitting error.

Keep a traceable sample of representative raw keys. Count actual collisions involving frequent keys, important keys and keys from different fields. For a first estimate, if the design can tolerate at most $C_*>0$ colliding pairs **in expectation** for the chosen $q$, start with $m\ge q(q-1)/(2C_*)$ under the uniform model. Compare several affordable bucket counts with the training window and model settings fixed. Check the final metric, memory and update time. When destructive collisions affect only a few important keys, first reserve dedicated positions for them. Increasing $m$ can change existing assignments. Padding the old coefficient vector with zeros generally fails to preserve the model.

[FeatureHasher in scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.feature_extraction.FeatureHasher.html) uses signed 32-bit MurmurHash3 with `alternate_sign` enabled by default. It encodes Unicode strings as UTF-8 without normalizing them. Across languages, compare bucket indices, signs and final sums for at least empty strings, changes of case, combining characters, field boundaries and repeated keys with weights. Check compatibility with signed values if the estimator requires nonnegative inputs.

### 5.4 Check embeddings of equal dimension for each downstream use

Compatibility of fixed embeddings depends on whether the downstream component uses coordinates, directions, distances or relative order. Let the old vector be $z$ and the new one $Qz$, with $Q^\top Q=I$. Transforming both sides preserves Euclidean distances and inner products. But the inner product of a new query with an old indexed vector becomes $z_q^\top Q^\top z_i$, generally different from $z_q^\top z_i$. To preserve an old linear classifier's scores, transform its coefficients to $Q\beta$ as well. For an axis-aligned tree, reordering columns alone generally cannot restore the original splits after rotation.

A real encoder update need not be orthogonal. Use `ml-prepare-data` for a reusable embedding operation and `ml-build-deep-learning` if the encoder itself needs adaptation. For a change in the supplied vectors, check the version, tokenization, truncation, pooling, normalization and vector precision first. Then compare these combinations.

| Combination | Hold fixed | Determine |
|---|---|---|
| Old encoder and old downstream components | Same raw requests, old index or old model | Can the system reproduce established predictions and evaluation results? |
| New queries and old index | Stored vectors, retrieval rules and downstream prediction procedure | How does mixing versions affect candidate coverage, neighbor order and final error? |
| New encoder and frozen predictor | Old coefficients, splits, thresholds and calibration | Can the existing predictor use the new coordinates directly? |
| New encoder and rebuilt downstream components | Same task, sample and budget | Do gains from a full update justify recomputation, refitting and switching costs? |

[Shen et al. (2020, §3, Tables 1a–1b)](https://openaccess.thecvf.com/content_CVPR_2020/papers/Shen_Towards_Backward-Compatible_Representation_Learning_CVPR_2020_paper.pdf) directly compared these conditions in one-to-one verification on the IARPA Janus Benchmark C (IJB-C). With default 128-dimensional embeddings at a false accept rate of $10^{-4}$, the true accept rate was 77.86% for two old embeddings and 86.96% for two embeddings from the conventionally trained new model. Pairing that new model with the old one yielded 0.0%. Pairing the new model trained by the paper's basic backward-compatible method with the old one yielded 80.25%. These results concern specific models, training data and a verification protocol. Performance of the new version alone cannot establish mixed-version performance. The size of the decline does not transfer directly to other systems.

If rollout also permits old queries against a new index or simultaneous use of several versions, include those combinations. If only embeddings remain and the original inputs cannot be recomputed, establish before upgrading whether historical vectors can be converted, served separately or retired under the applicable rules. Block any combination whose compatibility cannot be verified.

## 6. Anticipate how representation changes affect fitting and prediction

Before changing inputs, ask three questions. Can the new representation still express the old function? If so, does the estimator assign it the same cost? For an existing model kept without refitting, which parameters and intermediate states must change together? The answers can differ.

### 6.1 Standardization changes the penalty in original units

For continuous variables let $z_j=(x_j-c_j)/s_j$ with $s_j>0$. Consider a linear predictor with a free intercept. If

$$
\eta=\alpha+\sum_j\theta_j z_j=\beta_0+\sum_j\beta_jx_j,
$$

then $\theta_j=s_j\beta_j$ and $\alpha=\beta_0+\sum_j c_j\beta_j$. Use these identities to translate a fixed model between coordinate systems. With an absent or constrained intercept or additional parameter bounds, check that the converted parameters remain feasible.

Applying uniform penalties to standardized coefficients gives the following penalties in the original units.

$$
\lambda_1\sum_j\lvert\theta_j\rvert+
\frac{\lambda_2}{2}\sum_j\theta_j^2
=
\lambda_1\sum_j s_j\lvert\beta_j\rvert+
\frac{\lambda_2}{2}\sum_j s_j^2\beta_j^2 .
$$

Standardization thus penalizes the effects of equal standardized increments by the same rule. To retain equal penalties on coefficients in the original units, use factors proportional to $1/s_j$ and $1/s_j^2$ for the absolute and squared terms, respectively, in $z$ coordinates. One global strength generally cannot restore both across columns with different $s_j$. For mixed penalties, check whether the implementation accepts separate factors for the two terms. See [Friedman, Hastie and Tibshirani (2010, §2)](https://doi.org/10.18637/jss.v033.i01) for the objective and coordinate updates.

**Continuous and binary columns can warrant different rules.** For an indicator with training proportion $0<p<1$ of ones, the empirical standard deviation using the population variance convention is $\sqrt{p(1-p)}$. After scaling to unit variance, the explicit squared penalty on an original zero-to-one effect of a given size is smaller for a rare category. That category also has support from fewer records. If $p=0$ or $p=1$ within a training fold, the column has zero variance. That fold can neither support scaling to unit variance nor estimate the difference between levels. The penalty factor alone cannot establish estimate stability. Check coefficients, prediction variability and fallback for new categories by frequency. See [Larsson and Wallin (2025)](https://arxiv.org/abs/2501.03821) on binary features, normalization and shrinkage.

To compare effects for equal physical increments, align units and specify meaningful increments. For arbitrary units where typical variation matters, start with scales estimated from training data. If extremes dominate the standard deviation, compare a robust scale and reassess regularization. Centering sparse matrices can turn many zeros into nonzero entries. For sparse inputs, [StandardScaler](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.StandardScaler.html) provides `with_mean=False` to preserve sparsity. Check the intercept and the scale seen by the optimizer as well.

### 6.2 Why dropping the reference level changes regularization

Suppose a nominal field has $K$ observed levels. With all other inputs fixed, let $a_1,\ldots,a_K$ be the desired linear predictor values. Ignore interactions and assume an unpenalized intercept. With full one-hot encoding, write $a_k=\alpha+\gamma_k$, absorbing fixed contributions into $\alpha$. Among parameterizations that express the same $a_k$, the minimum squared penalty is

$$
\min_\alpha\sum_{k=1}^K(a_k-\alpha)^2
=\sum_{k=1}^K(a_k-\bar a)^2,\qquad
\bar a=K^{-1}\sum_{k=1}^K a_k .
$$

Equal penalty factors produce the unweighted average $\bar a$ of level effects. Dropping reference level $r$ forces the intercept to equal $a_r$. The squared penalty on the remaining coefficients becomes $\sum_{k\ne r}(a_k-a_r)^2$. Full encoding favors shrinkage toward a common center. Reference coding favors shrinkage toward the specified category.

For three target scores $(0,1,2)$, the minimum squared penalty is 2 under full encoding, 5 after dropping the first level and 2 after dropping the second. The encodings can express the same scores at different costs. If changing the reference substantially changes the results, check the penalty, column scaling and handling of unknown levels before interpreting category effects. [Detmer and Slawski (2020)](https://doi.org/10.1016/j.jspi.2019.08.003) discuss the relationship between encoding and group penalties.

For an unpenalized model that needs uniquely interpretable coefficients, choose an explicit reference or a sum-to-zero constraint. If symmetry across categories matters in a penalized model, verify that the actual penalty is symmetric. If the task specifically calls for deviations from a stable reference, parameterize the model around that reference.

### 6.3 Prediction boundaries can move even when training partitions stay fixed

For a tree with univariate thresholds, suppose candidate splits cover every gap between consecutive distinct values. A strictly increasing transformation preserves order and ties. If split quality depends only on which training records fall on each side, the candidate partitions stay unchanged. Reproducing the same tree also requires consistent tie handling, constraints, sampling and numerical treatment.

For adjacent training values $a<b$, a threshold at the arithmetic midpoint gives the original boundary $(a+b)/2$. Apply a continuous, strictly increasing transformation $g$ on $[a,b]$, take the midpoint and convert back. The boundary becomes

$$
g^{-1}\!\left(\frac{g(a)+g(b)}{2}\right).
$$

A positive affine transformation preserves the midpoint. A nonlinear transformation generally changes it. Taking logarithms of positive numbers places the new boundary at their geometric mean. New values between two distinct boundaries may enter different branches. Even with unchanged training membership in each leaf, predictions change when the resulting leaves have different values. See [Galili and Meilijson (2016, §2)](https://arxiv.org/abs/1611.04561).

**Inspect the values the estimator actually receives.** [DecisionTreeRegressor in scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.tree.DecisionTreeRegressor.html) converts inputs internally to `float32`. At this precision, $100000000$ and $100000001$ become identical. To retain unit differences, subtract a known origin in high precision before converting. Centering after conversion cannot separate values already merged.

Binning, rounding, truncation and finite precision can all change available splits. For histogram methods, check how the implementation generates bin boundaries, samples observations and distributes values within each bin. If distinctions near a raw threshold are essential, send values on both sides, values exactly at the boundary and missing entries through the real model interface. Inspect their paths.

### 6.4 Choosing scales for neighbors defines the distance

After column scaling, squared Euclidean distance becomes

$$
d_s^2(x,x')=\sum_j\frac{(x_j-x'_j)^2}{s_j^2}.
$$

Common centers cancel in the difference. Different $s_j$ change relative weights by direction and can change both neighbor order and radius coverage. Multiplying all scales by a positive constant $c$ divides every distance by $c$. This preserves ordering for fixed $k$. Divide a fixed radius by $c$ too to preserve the neighborhood. Convert any bandwidth, smoothing constant or cutoff in the weighting rule to the corresponding scale.

> **Comparison using the same values in three models**
>
> Let the reference points be $A=(1,0)$ and $B=(9,3)$ and the query $Q=(4,3)$. Divide only the first column by 4.
>
> - To preserve a linear score, multiply the first coefficient by 4. At the same penalty strength, its squared penalty increases by a factor of 16.
> - For a tree already splitting the first column at the midpoint, the boundary moves from 5 to 1.25. The query value moves from 4 to 1 and stays on the same side as $A$. Taking logarithms of the first column instead places the midpoint at 3 in original units and sends the query to the same side as $B$.
> - The original squared distances are $d^2(Q,A)=18$ and $d^2(Q,B)=25$. After scaling they are $9+9/16$ and $25/16$, respectively. The nearest point changes from $A$ to $B$.
>
> The reported [DecisionTreeRegressor](https://scikit-learn.org/1.7/modules/generated/sklearn.tree.DecisionTreeRegressor.html) check fit only the first column with responses $(0,1)$, `max_depth=1` and `random_state=0`. Separate fits on the original and log scales, each with the corresponding query transformation, predicted 0 and 1, respectively. This check isolates threshold placement.

Simple imputation can make records with the same missing fields appear too close. When computing distance only over jointly observed coordinates $J$, one option multiplies squared distance by $p/\lvert J\rvert$ for $p$ total dimensions and nonempty $J$. See [nan_euclidean_distances in scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.pairwise.nan_euclidean_distances.html). The factor magnifies observed differences. It cannot restore a critical dimension never compared. Two points that agree on their sole shared, minor field can still have zero distance. Specify mandatory shared fields, minimum overlap and what to do with no joint observations. Validate neighborhoods under actual missingness patterns.

### 6.5 Which distinctions do clipping and row normalization erase?

| Transformation | What survives | Merged states and response |
|---|---|---|
| Clipping at fixed bounds | Order and values within the interval | All values beyond a given bound merge at that bound. Retain the excess or use a separate tail model if tail effects matter. |
| Binning | Interval membership and, if required, interval order | Within-bin differences disappear. Check boundaries, empty bins and later out-of-range values. |
| Normalizing each row to unit norm | Direction of a nonzero vector | Vectors on the same positive ray merge. Retain the norm or original size if total magnitude matters. |
| Retaining only a ratio | Relative magnitude | Equal ratios can have different denominators and precision. If opportunity count affects reliability, keep the eligible count and check smoothing as in §3.2. |

For example, normalizing a nonzero vector to $x/\lVert x\rVert_2$ gives identical representations for $x$ and $10x$. For term counts, this can remove document length effects or discard information needed to distinguish short from long texts. Hold other conditions fixed and compare direction alone with direction plus length or norm. Specify a path for empty text or an all-zero vector. Neither has a direction that can be interpreted as an ordinary unit vector. See the per-sample definition in [Normalizer](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.Normalizer.html).

When the training range reflects historical sampling alone, clipping to training extrema makes all larger values appear identical. Record the direction and extent of excursions before clipping. Even if the model cannot use the excess, it may be available for monitoring or authorized path selection. The `clip` option in [MinMaxScaler](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.MinMaxScaler.html) likewise cannot recover the original values after clipping.

### 6.6 Preserve adjacency across the endpoints of a cycle

Integer hour codes put 23:00 and 00:00 an absolute distance of 23 apart, while most adjacent hours differ by 1. A linear term applies its slope over this difference. Euclidean distance uses the same gap. An axis-aligned threshold uses order, but one split cannot group both sides of midnight while excluding noon. Decide whether the task needs phase within a cycle, elapsed time or both. For phase defined by local clock time, specify the time zone and daylight saving rules.

For period $P>0$ and origin $t_0$, set $\theta(t)=2\pi(t-t_0)/P$. Represent phase by a coordinate pair.

$$
v(t)=(\cos\theta(t),\sin\theta(t)),\qquad
\lVert v(t)-v(t')\rVert_2
=2\left\lvert\sin\frac{\pi(t-t')}{P}\right\rvert .
$$

Equal phase differences give equal distances, including the hour across midnight. Scale both columns by the same factor to preserve this property. With $P=24,\ t_0=0$, dividing only the cosine column by 2 changes the distances from 00:00 to 01:00 and from 06:00 to 07:00 from a common 0.261 to 0.259 and 0.134, respectively, rounded to three decimals. Keep a date or trend term if the same hour on different dates must remain distinguishable. In a linear predictor, one pair of coordinates expresses only a sinusoid at the fundamental frequency. To capture multiple local peaks and troughs, compare higher harmonics or periodic splines on independent time periods. See [scikit-learn 1.7's comparison of cyclical features](https://scikit-learn.org/1.7/auto_examples/applications/plot_cyclical_feature_engineering.html).

**Minimal check.** With `extrapolation="periodic"`, [SplineTransformer](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.SplineTransformer.html) sets the period to the difference between the first and last knots. The reported check fit a cubic spline to hours $(0,1,6,12,18,23)$ using `n_knots=5` and equally spaced knots across the sample range. Hours 0 and 23 received identical basis vectors. With explicit knots $(0,6,12,18,24)$, hours 0 and 24 coincided while 0 and 23 remained distinct. The sample maximum need not be the period endpoint. For acceptance, vary the raw time and recompute the entire coordinate group as in §7.2.
