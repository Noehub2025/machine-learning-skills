# Isolate earlier predictions in nested fits

Chapter X · [Upstream scores (§§3.1 and 3.3)](stages.md) · **§§3.2 and 3.4**

Check whether each upstream training table respects the outer exclusions. Use §3.2 for construction, weights and cache reuse. Use §3.4 for fit counts or limited support. The classifier chain check used scikit-learn 1.7.1.

### 3.2 Preserve both label isolation and weights in out-of-fold features

Use the construction below when a training input itself depends on an earlier fitted prediction. For independent parallel predictors, apply [§3.1](stages.md#31-identify-the-outcomes-to-exclude) to each producer. The worked check concerns dependence between stages and weights passed through them.

For a three-column classifier chain $A,B,C$, use the dependency described in [Chapter IX §9.3](../outputs/dependence.md#93-why-out-of-fold-predictions-at-each-step-can-still-use-held-out-information) to design two checks. Perturbing labels excluded from a fit should leave the third step’s inputs unchanged. Changing weights on retained rows should produce inputs matching an independent weighted calculation.

**Construction for strict isolation.** For each held-out fold $F$, remove it and all records ineligible by time or entity before refitting the entire required prefix on remaining data. If prefix models themselves train on predicted features, generate those features within the remaining data. Then predict all earlier columns for $F$ sequentially in actual serving order. Reuse a fitted prefix only if the ordered rows, eligibility cutoff, input and label versions, effective weights, internal splits, preprocessing, settings and random state match. For cached predictions, also match the scoring rows and their input versions. Avoid reusing learned preprocessing, selection results, or augmented columns across fold boundaries. For strict temporal order, reserve an initial history for fitting, predict subsequent periods in sequence, and record available rows at each step. If no eligible prefix predictions exist for the initial segment, exclude it from the affected downstream training sets or use a validated cold-start path.

#### Check a weighted classifier chain

**Measured check. Perturb the first fold’s labels and reconstruct weighted inputs.** Each fold contains four rows with raw inputs all zero. Values of $A$ are $(a,a,a,a)$, $(0,0,0,1)$, and $(0,1,1,1)$ in successive folds, with $a=0$ and $a=1$ in separate runs. All $B$ labels are 1 in fold two and 0 in fold three. Use classification trees of maximum depth 1 throughout and pass positive-class probabilities. Start with equal weights. With constant raw inputs, the first prediction is the positive fraction in the fitting sample.

| Method for generating preceding features for fold one | First-step probabilities on folds two and three used to train $B$ | Split in $B$ | $(\widehat p_A,\widehat p_B)$ passed to step three for fold one |
|---|---|---:|---|
| Fill by column across the full table, $a=0$ | $3/8,\ 1/8$ | $1/4$ | $(1/2,1)$ |
| Fill by column across the full table, $a=1$ | $7/8,\ 5/8$ | $3/4$ | $(1/2,0)$ |
| Remove fold one first, then cross-fit training features within the other two folds, same for both runs | $3/4,\ 1/4$ | $1/2$ | $(1/2,0)$ |

With strict isolation, the preceding probability $1/2$ for a fold-one request equals the threshold exactly. A less-than-or-equal comparison sends it left. Verify the threshold, the branch taken at equality, and the actual inputs received at step three. Predicting again for training rows using the full fitted chain yields different values.

**Weights change the expected result.** Assign weight $i+1$ to zero-based row $i$. Folds two and three have total weights 26 and 42 and positive weights 8 and 33. After excluding fold one, the preceding probabilities used to train $B$ should be $33/42,8/26$. Their exact midpoint is $199/364\approx0.54670$. The tree takes the midpoint after converting both inputs to single precision. For fold one, the first model fitted on both remaining folds should give $41/68\approx0.60294$, so step two outputs 1. Both label perturbations should still give identical results. Checking isolation alone could lead to accepting the unweighted $(1/2,0)$ as correct for the weighted procedure.

The reported check traced internal scikit-learn 1.7.1 calls and independently reconstructed all preceding calculations for fold one from weighted proportions and a decision stump. Use `ClassifierChain` with `cv=KFold(3)` and `chain_method="predict_proba"`. Enable metadata routing and set the depth-one tree to request `sample_weight` explicitly. The comparison checked only the third step’s training inputs. The twelve rows supply no estimate of predictive performance.

This release [writes predictions back by column into one augmented matrix](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/multioutput.py#L827-L856). With metadata routing enabled here, the three full fits received weights and the six internal fits did not. Unequal weights therefore left the internal out-of-fold columns at the values in the first two rows of the table. For weighted preceding training features, pass weights explicitly by index. **Feedback into internal features and the validity of independent outer evaluation are separate questions.** If all these operations occur within the outer training set, the outer evaluation can still measure the consequences of the procedure.

### 3.4 Control the cost of isolation

Apply the exclusions in §3.2 at each level. Provide a fallback when classes, history or earlier outputs are unavailable. Equal fold sizes do not establish that cached inputs can be reused.

With $d$ outputs and $K$ folds at each level, direct column-wise filling takes $d+K(d-1)$ base estimator fits. Strict recursion counts $d$ fits at the current level and computes the entire preceding chain of length $d-1$ jointly for each held-out fold. The count satisfies

$$
N(1)=1,\qquad N(d)=d+K N(d-1).
$$

Three outputs and three folds require 9 and 18 fits, respectively. The second count assumes three folds at every level. The independent reconstruction in §3.2 covers only fold one with two inner folds. If each level retains about $(K-1)/K$ of the rows, the deepest training set has roughly $n[(K-1)/K]^{d-1}$ rows. Positive cases, independent groups, and jointly observed labels may run out sooner. Account for internal searches and preprocessing too. Fit counts alone do not measure elapsed time.

| Constraint | First simplification to try | Remaining check |
|---|---|---|
| Only outer evaluation of the full solution must be independent | Train the specified algorithm within each outer training set and replay the entire procedure on its holdout. | Assess separately whether internal features qualify for another use requiring strict isolation. |
| The chain is too long or deep levels lose classes | Limit dependency depth, keep only useful preceding columns, or freeze upstream models on earlier independent data. | Freezing reduces available data. Retest downstream outputs if upstream models are refitted before release. |
| Early time periods lack eligible predictions | Reserve initial history and generate later predictions sequentially by period. Apply a justified cold-start rule or exclude the initial period from downstream fitting. | `cross_val_predict` [requires exactly one validation appearance per row](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/model_selection/_validation.py#L1207-L1212) and cannot directly handle an uncovered initial period. Never use future records to fill the matrix. |
| Internal scores keep improving as layers are added | Reserve an independent development subset. Compare a single layer with the full stack and count fits per update and delivery costs. | If this comparison determines whether to stack, the subset has influenced selection. Independent final evaluation remains necessary. |

[AutoGluon 1.4 dynamic stacking](https://auto.gluon.ai/1.4/api/autogluon.tabular.TabularPredictor.fit.html) uses extra fits on development subsets and their held-out predictions to detect stacking overfit and decide whether to enable stacking. This addresses the value of extra layers. A dependency audit for a particular fold remains separate. [Netflix’s engineering retrospective on rating prediction](https://netflixtechblog.com/netflix-recommendations-beyond-the-5-stars-part-1-55838468f429) explains why some offline improvements at the time failed to justify production changes. Compare gains under common conditions with extra training time, update windows, memory for coexisting models, and request latency. If essential upstream state cannot update in time, compare a shorter chain first.
