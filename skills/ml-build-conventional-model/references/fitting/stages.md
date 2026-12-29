# Fit components on upstream predictions

Chapter X · [§1–2](selection.md) · **§3** · [§4](penalties.md) · [§5–6](stopping.md) · [§7](refit.md) · [§8–9](update.md) · [§10–12](release.md)

Use §3.1 for eligible scores and §3.3 for refitted models. If a predictor itself trains on earlier predictions, or you must check cached results, weight forwarding or recursive cost, use [nested fits (§§3.2 and 3.4)](nested.md).

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. The LightGBM and CatBoost comparisons use source or documentation.

## 3. How to isolate upstream information in multistage models

### 3.1 Identify the outcomes to exclude

When a training feature comes from another model, ask what information the upstream model will use to produce that value at delivery. **Out-of-fold predictions** come from fitting on data outside a held-out fold and predicting for that fold. Excluding a fold from the last fitting call alone leaves open whether an upstream step used that fold’s labels.

Let $F$ denote the held-out fold, $D$ all data at this level, and $\mathcal A$ the complete upstream prediction procedure. To exclude the entire fold, first form $D_{-F}$ using the time, entity, and label availability rules. Then compute

$$
z_i=\mathcal A(D_{-F})(x_i),\qquad i\in F .
$$

Apply the same exclusions to tuning, early stopping, class weighting, target encoding, and training predictions from earlier models within $\mathcal A$. External state fixed in advance from eligible sources may remain. For a deterministic procedure with fixed indices, inputs, randomness, and configuration, replacing only the excluded labels should leave $z_i$ unchanged. A change indicates an unexplained information path. An unchanged result could reflect a flat parameter region, unchanged tree branches, or rounding, so inspect fitting records as well. If stratification used labels, check permission for that use separately and fix the generated indices during perturbation tests.

| Downstream use | What the upstream prediction should simulate | Key check |
|---|---|---|
| Stacking combiner | Base predictions on new requests outside the base fit | Align identities, scales, and cutoffs across columns for each request. Measure gains on data held out from the entire procedure. |
| Local or global residual correction | Errors the baseline will still make at delivery | Compute residuals from eligible scores and retain the baseline version. For iterative negative-gradient updates within one joint optimization, use the training residuals specified by that objective. |
| Classifier chain | Earlier probabilities, actions, or conditioning variables available to later steps | Distinguish conditional models trained on true preceding labels from models trained on predicted columns. With true labels defining conditionals, perform the prescribed joint inference at delivery or verify the approximation used. |
| Probability calibration or a learned reference value | Raw scores or reference quantities for the specified version and population | Trace records used in upstream tuning. If a row determined the upstream stopping step, check whether this violates the agreed exclusions. |

### 3.3 Which predictions can a reloaded stacking model recover?

For stacking, the combiner uses base model predictions as inputs. This section determines which predictions may enter each fit and which can be reproduced after a refit. [Wolpert (1992)](https://doi.org/10.1016/S0893-6080(05)80023-1) discusses held-out predictions as second-level inputs and [Breiman (1996)](https://doi.org/10.1007/BF00117832) estimates combination coefficients from cross-validation data. Distinguish three matrices in practice.

1. **Combiner training inputs** contain eligible upstream predictions for each training record. The held-out fold and base model version may differ by row.
2. **In-sample predictions from refitted base models** come from the base models retained for delivery. They can verify reproduction of the current transformation.
3. **Inputs at delivery on independent requests** test whether the combiner still works after refitting. Inspect each column’s scale, bias, and concentrations of classification errors. Compare the full procedure directly with an eligible single-model alternative.

Before release, reload the full procedure and compare the event, column order, transformations and final predictions on matched requests. For missing, late or invalid scores, specify and test an eligible fallback or reject the request under the agreed policy. A missing probability cannot silently become zero.

If saved scores lack the required exclusions, regenerate them from eligible fits or use independent data. A final model's in-sample predictions do not identify its earlier out-of-fold scores.

#### Check reconstruction from a refitted model

**Measured check. The sign of a combination coefficient.** Let $x_i=i$, $i=0,\ldots,5$, with responses $(-1,1,-1,1,-1,1)$. Use one nearest neighbor as the base model and one-input least squares without an intercept as the combiner. Under leave-one-out prediction, either equidistant neighbor gives $-y_i$, yielding coefficient $-1$. After a full fit, each training row is its own neighbor at distance zero, yielding $y_i$. Reconstructing the training matrix from these in-sample predictions and fitting the combiner gives $+1$.

In ordinary cross-validation, `StackingRegressor` [fits separate full-data base models](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_stacking.py#L201-L217) while the combiner [receives cross-validated predictions](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_stacking.py#L236-L277). Compare `cv=LeaveOneOut()` with `cv="prefit"` using the neighbor predictor already fitted on these same six rows. After fitting the stack, `transform(X)` returns $y$ in both cases. These values cannot identify the inputs used to estimate the two different coefficients. With `cv="prefit"`, establish that base models were fitted on independent eligible records or justify the use of in-sample features and evaluate that training procedure independently.

#### Recompute residual targets after a baseline change

Record the origins of upstream predictions for additive residual correction too. Let $b$ denote the baseline and $r_i=y_i-b_i$ the eligible residual. Using in-sample values for $b_i$ in the one-neighbor example gives zero residuals throughout, while leave-one-out residuals equal $2y_i$. Updating $b$ to $b'$ under unchanged eligibility, scale, and labels gives $r_i'=r_i-(b_i'-b_i)$. The identity holds even for new in-sample scores obtained after observing the row’s outcome. It cannot establish that the new residuals retain their intended out-of-sample meaning.
