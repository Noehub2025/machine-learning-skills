# Use classifier chains or shared neighbors

Chapter IX · [§1–2](../ranking/objective.md) · [§3](../ranking/observation.md) · [§4–5](../ranking/fit.md) · [§6–7](supervision.md) · [§8](sharing.md) · **§9–10** · [§11–12](constraints.md)

For a chain, identify which columns are known and which must be predicted. For local fits, verify support for each output separately.

[9. How classifier chains propagate prediction errors](#9-how-classifier-chains-propagate-prediction-errors) · [10. Which outputs can share a neighbor list?](#10-which-outputs-can-share-a-neighbor-list)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. LightGBM 4.6.0, CatBoost 1.2.8 and XGBoost 3.4.0 comparisons concern particular source operations.

## 9. How classifier chains propagate prediction errors

For multiple binary labels on one request, distinguish two situations. If an earlier true state is known when deciding on a later action, use it as an input and define another prediction path for missing states. When all labels must be predicted together, downstream models can receive earlier **predictions** or **hypothetical states** enumerated to compute the joint distribution. The two inputs carry different meanings and require different training procedures.

### 9.1 Decide whether the chain passes events, actions, or predicted features

Write the labels in the chosen order as $Y_1,\ldots,Y_d$. The probability chain rule gives

$$
P(Y=y\mid x)=\prod_{j=1}^d P(Y_j=y_j\mid x,Y_{<j}=y_{<j}).
$$

For supported prefixes, this identity permits conditional dependence among labels. A probabilistic classifier chain trains conditional distribution $j$ with a suitable probability loss using true $y_{<j}$ as features, then assigns probabilities to possible prefixes at inference. Both the prefix and current label require eligible observations. If training uses only rows complete at those positions, check whether the resulting conditional distribution represents the target population. Filling a missing true prefix label with a predicted class and treating it as fully observed changes the target conditional probability.

[Read et al. (2011)](https://doi.org/10.1007/s10994-011-5256-5) introduce classifier chains that add previous label features sequentially. [Dembczyński et al. (2010, §§3–4)](https://icml.cc/Conferences/2010/papers/589.pdf) derive decision rules for different losses from joint probabilities. In practice, distinguish these approaches by the decoding procedure.

| Required output | Use of conditional models | Minimal check |
|---|---|---|
| Positive probability per column | Sum over prefixes weighted by their probabilities to obtain marginals | Each marginal must equal the sum of complete path probabilities through its positive branch |
| Fewest equal-cost label errors | If every combination is allowed, choose each marginal mode | Compare Hamming loss, the fraction of labels predicted incorrectly |
| Highest probability of exact match | Find the allowed vector with maximum joint probability | Compare subset zero-one loss, equal to 1 if any label is wrong |
| One vector within a latency limit | Greedily choose the best label at each step or retain several prefixes for further search | Measure approximate decoding loss and computation on tractable exhaustive subproblems. Check hard constraints separately |

For two columns $A,B$, let $p=P(A=1\mid x)$ and $q_a=P(B=1\mid x,A=a)$. The second marginal probability is

$$
p_B=(1-p)q_0+pq_1.
$$

Following a single path with $\widehat a\in\{0,1\}$ returns $q_{\widehat a}$. Its difference from the model marginal is exactly $(\widehat a-p)(q_1-q_0)$. Greater uncertainty in the first label and stronger dependence of the second on the first can increase the discrepancy. Moving the first action threshold away from 0.5 changes branches only for requests whose scores cross the changing boundary, yet each switch can produce a probability jump of $|q_1-q_0|$. If only action costs change and events, inputs, and the fitted distribution stay fixed, keep the original reported $p_B$.

Another approach uses the continuous probability $p$ directly as an earlier feature for the second classifier. If training saw only 0 and 1, the model's shape determines its behavior on $(0,1)$. Linear interpolation on the probability scale is required to recover the mixture above. Training on eligible out-of-fold probabilities instead augments inputs with predicted features. Given the fitted upstream model, such a feature is a function of $x$. It may help a restricted downstream model fit, yet supplies no new observed label for this request. Its output at a probability input cannot simply be multiplied into the chain as a probability conditional on a true earlier label.

### 9.2 Two labels distinguish three actions

**Reported check.** With constant input, label vectors $(0,0),(0,1),(1,0),(1,1)$ occur 30, 25, 3, and 42 times respectively. Arrange them in that order and repeat the entire block once to obtain 200 rows. Here empirical frequencies serve as a given distribution for an interface check. The results do not estimate generalization.

$$
P(A=1)=0.45,\quad P(B=1)=0.67,\quad
P(B=1\mid A=0)=\frac5{11},\quad
P(B=1\mid A=1)=\frac{14}{15}.
$$

Deciding $A$ first gives greedy choice 0 and then $5/11<1/2$, yielding $(0,0)$. Reversing the order gives greedy $B=1$ and then $P(A=1\mid B=1)=42/67>1/2$, yielding $(1,1)$. This happens to be the joint mode. The marginal modes are $(0,1)$. The three choices produced the following results.

| `ClassifierChain` training settings | `predict_proba` in original column order | `predict` | Hamming loss | Subset zero-one loss |
|---|---|---|---:|---:|
| `order=[0,1], cv=None` | $(0.45,0.454545)$ | $(0,0)$ | 0.56 | 0.70 |
| `order=[1,0], cv=None` | $(0.626866,0.67)$ | $(1,1)$ | 0.44 | 0.58 |
| Either order above, `cv=KFold(2)` | $(0.45,0.67)$ | $(0,1)$ | 0.39 | 0.75 |

The scikit-learn 1.7.1 check used `DecisionTreeClassifier(max_depth=1, random_state=0)`, `X=np.zeros((200,1))`, and class codes 0 and 1. Both `chain_method="predict"` and `chain_method="predict_proba"` gave the table's results. The unshuffled folds had identical counts, so out-of-fold prefix features were constant during training and the second tree could only estimate its column's overall proportion. With `cv=None`, probabilities and hard labels happened to fall on the same side of the stump in this example. Recheck with different split points, more prefix values, or continuous response functions.

To deliver $P(B=1)$ for the first model, evaluate the second tree at $A=0,1$ and compute $0.55\times5/11+0.45\times14/15=0.67$. If the first step errs or imputes 0 after a missing result while $A=1$, the change in second-step input produces a probability difference of $14/15-5/11=79/165$ and changes the second action at threshold 0.5. Measure this separately from errors the second classifier makes even with the correct prefix.

**Interface order.** In 1.7.1, [`fit`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/multioutput.py#L765-L857) adds true earlier labels when `cv=None` and generates sequential out-of-fold features when cross-validation (`cv`) is supplied. The [prediction loop](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/multioutput.py#L703-L741) separately selects the method passed forward and the method returned to the caller. Even when calling `predict_proba`, earlier outputs follow `chain_method`, default `"predict"`. The prediction matrix returns to original column order. [`classes_`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/multioutput.py#L1087-L1107) and `estimators_` remain in chain order. Map chain model $k$ to output `order_[k]`. Looking only at the prediction matrix in the example can lead to reading both entries as marginals.

**Reported check of a downstream decision changed by encoding alone.** Keep `order=[1,0], cv=None, chain_method="predict_proba"`. Recode negative and positive $B$ from $(0,1)$ to $(1,2)$ without changing their meaning. The first positive probability remains 0.67. The second tree trains on true codes, moving its split from 0.5 to 1.5. At prediction time, it still receives 0.67, now taking the left branch instead of the right. The observed positive probability for $A$ changed from $42/67$ to $3/33$ and the action from 1 to 0. Record label encoding and the variable passed along the chain separately. Coding all labels as 0 and 1 avoids this particular mismatch while leaving the problem of feeding continuous probabilities to a discrete conditional model.

### 9.3 Why out-of-fold predictions at each step can still use held-out information

To produce earlier features entirely isolated from a fold's labels, inspect **every upstream fit** involved. Let $F$ be the held-out fold. Even if the second model trains only outside $F$, the first model's out-of-fold predictions for those training rows may come from fits including $F$. True first labels in $F$ can therefore change second-step predictions for $F$ through training features outside $F$. The third step cannot then use these as prefix features isolated from $F$ throughout the chain.

**Reported check changing only first-column labels in a held-out fold.** Use 12 rows with identical, all-zero inputs and binary response columns $A,B,C$. Set `order=None`, `cv=KFold(3)`, and `chain_method="predict_proba"` with the stump in §9.2. Each fold contains four consecutive rows in original order. Only $a$ changes between runs, from 0 to 1.

| Fold | $A$ | $B$ | $C$ | First out-of-fold probability, $a=0$ | First out-of-fold probability, $a=1$ |
|---|---|---|---|---:|---:|
| $F_1$ | $(a,a,a,a)$ | $(1,0,1,0)$ | $(0,1,0,1)$ | $1/2$ | $1/2$ |
| $F_2$ | $(0,0,0,1)$ | $(1,1,1,1)$ | $(0,1,0,1)$ | $3/8$ | $7/8$ |
| $F_3$ | $(0,1,1,1)$ | $(0,0,0,0)$ | $(0,1,0,1)$ | $1/8$ | $5/8$ |

For out-of-fold predictions of $B$ on $F_1$, the second tree trains on $F_2,F_3$. With $a=0$, their prefix features are $3/8,1/8$, and the split is $1/4$, with $B=1$ above it. With $a=1$, the split moves to $3/4$. The prefix feature for $F_1$ stays $1/2$, yet the second out-of-fold probability changes from 1 to 0. To reproduce the check, inspect the first four rows of the last fit's input matrix in a single process. Its two additional columns must be $(1/2,1-a)$ on each row. Predictions from the chain fitted on all rows cannot substitute for these inputs. The original check omitted sample weights. [Chapter X §3.2](../fitting/nested.md#32-preserve-both-label-isolation-and-weights-in-out-of-fold-features) records the same assertion with explicit unit weights, then varies the weights and rebuilds the isolated prefix.

This occurs because the implementation [fills one augmented matrix column by column](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/multioutput.py#L827-L856). Generating out-of-fold columns this way does not exclude the held-out fold's labels from all upstream calculations. With a genuinely isolated outer evaluation set and all feature construction restricted to outer training data, this observation alone does not imply contamination of the outer score. The two-column example in §9.2 has only one out-of-fold transfer.

Before choosing a chain, check whether the prefix fits can exclude the required labels while retaining enough observations at each step.

Isolation has an explicit computation cost. Suppose there is one estimator per column for $d$ columns, the same internal $K$-fold scheme, and successful fitting throughout. The 1.7.1 implementation fits $d$ full models plus $K(d-1)$ internal models. Strict recursive feature generation can fit the entire required prefix once per held-out fold and reuse all its outputs. For one direct implementation, the total number of fits $N(d)$ satisfies $N(1)=1$ and $N(d)=d+K N(d-1)$. Three columns and three folds require 9 and 18 fits respectively. Recursion also needs adequate support at the innermost level. If too expensive, shorten the chain, retain only supported dependencies, or fit and freeze upstream models on independent data before training successors on the rest. The last option reduces training support and requires reassessment before substituting an upstream full-data refit at release.

**Three further interface checks matter.**

- **Split coverage.** Combined test indices in `cross_val_predict` must [cover every row exactly once](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/model_selection/_validation.py#L1207-L1212). Passing `TimeSeriesSplit(3)` directly to the §9.2 chain raised an error because no test fold included the initial training rows. Keep future data out of training despite this error. For grouped data, construct eligible splits covering each row once and still check the cross-step dependence above.
- **Training weights.** In the 12-row example, enable `config_context(enable_metadata_routing=True)`, call `set_fit_request(sample_weight=True)` on the base tree, and pass `sample_weight=np.arange(1,13)` to the chain's `fit`. The `Trace` check in Chapter X §3.2 found weights in all three full fits and none of the six internal eight-row fits. [This version's internal call](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/multioutput.py#L833-L849) omitted these fit arguments to `cross_val_predict`. When weights determine the target population, subset them by row in every prefix fit and check the weighted event rate for column one.
- **Class support.** Retain 12 constant inputs with two columns. Set the first to all 0 or all 1 and alternate 1 and 0 in the second. With the same stump, `cv=None`, and `chain_method="predict_proba"`, fitting succeeded but `predict_proba([[0]])` raised `ValueError` because the earlier probability matrix had only one column. Check class counts and order per output in every fold. If a state is known to be impossible, supply deterministic probabilities under a fixed class table. For classes absent only due to small samples, specify smoothing, a fallback, or withheld delivery separately.

### 9.4 Verify error propagation in delivery order

[Senge, del Coz, and Hüllermeier (2014)](https://doi.org/10.1007/978-3-319-01595-8_18) discuss the mismatch between true training labels and estimated labels at prediction time. [Spyromitros-Xioufis et al. (2016)](https://doi.org/10.1007/s10994-016-5546-z) study augmenting inputs with out-of-sample estimates for continuous responses. Choose true or predicted prefixes according to whether the goal is conditional probability estimation or better downstream prediction given predicted features. Replacing true labels with out-of-fold estimates usually changes model meaning. Removing an apparent input mismatch alone cannot establish superiority.

**Separate probability estimation error from path selection error.** In the notation for two columns, hats denote fitted probabilities. Correctly summing over the two branches gives marginal error

$$
\widehat p_B-p_B=
(1-\widehat p)(\widehat q_0-q_0)
+\widehat p(\widehat q_1-q_1)
+(\widehat p-p)(q_1-q_0).
$$

Delivering one path's conditional probability adds $(\widehat a-\widehat p)(\widehat q_1-\widehat q_0)$ relative to $\widehat p_B$. With reliable support for both branches, this last term can be calculated per request without waiting for current labels. The first three terms require eligible validation observations. Preserve uncertainty on unsupported branches. If the first probability is $p$ and only $q_0$ is known, the second marginal lies in $[(1-p)q_0,(1-p)q_0+p]$. If this crosses the action threshold, improving the known branch further may leave the action unresolved.

**Comparisons and failure replay**

1. Keep a separate-column baseline, the proposed chain, and feasible reverse or alternative orders under the same training and evaluation rules. Respect any required operational sequence. Process fully isolated requests step by step. Align by label identity and compare column losses, joint actions, and serving cost. Keep the worst individual change visible so averaging does not hide losses late in the chain.
2. On identical validation rows with known earlier labels, freeze models and supply true and served prefixes separately. Record downstream scores, actions, and paired loss differences. True prefixes are diagnostic only. When downstream models trained on predicted features, true labels may lie outside their training input range. Prefer perturbations within valid prediction ranges in that case. Force an error, timeout, or missing value at one step in separate trials, then recompute all later steps by the original rules. Reusing cached downstream results would understate propagation.
3. If earlier predictions fail, use a separately trained column model or integrate over missing prefixes in a supported probabilistic chain. If missingness of a true state itself conveys information, condition on that missingness. Record predictions from the chain, fallbacks, and abstentions separately, then combine results over the original request population. Imputing 0 selects one branch and requires evidence for that choice.
4. For simultaneous delivery of $d$ labels, a single path has $d$ sequentially dependent stages. Complete binary enumeration has up to $2^d-1$ nonterminal prefixes. A beam search of width $b$ expands at most $b$ prefixes per level. Check whether discarded paths contain the optimum. For marginal probabilities, let $m$ be total discarded branch mass and $r$ the unnormalized probability sum of retained leaves for an event. Within the model, $r\le P(\text{event}\mid x)\le r+m$. Use the interval to determine whether a threshold action is settled early. It does not cover errors in model probabilities themselves.

After changing an earlier estimator, calibrator, class table, or threshold, check whether the value passed to the next stage changes. If the chain passes hard labels, a threshold change may require rebuilding downstream training features. When it passes scores, changing only the final action threshold can leave downstream fitting unaffected. For fitting and updates in [Chapter X §3.2](../fitting/nested.md#32-preserve-both-label-isolation-and-weights-in-out-of-fold-features), supply order, training indices by step, time cutoffs, weights, and prefix model versions. For decisions on multiple labels in [Chapter XI §4.3](../predictions/structure.md#43-select-multiple-labels-under-the-actual-loss), supply output mapping, conditional or marginal meaning, decoding, and missing-value fallbacks. Check the effect of a changed upstream score on calibration in [Chapter XI §10.3](../predictions/replay.md#103-change-the-model-with-calibration-fixed-then-the-calibrator-with-the-model-fixed). If an added link helps only with true prefixes in diagnostics and yields no acceptable improvement on actual requests, retain separate fits.

## 10. Which outputs can share a neighbor list?

### 10.1 Define the required neighbors for each column

Columns with the same inputs and distance can share retrieval work. Distinguish averaging observed responses among the nearest $k$ records from averaging the nearest $k$ records **with that response**. The first fixes the ranks defining the geometric neighborhood. The second fixes the response count. Annotation density therefore changes support in the first case and coverage radius in the second.

Let $E$ be the eligible reference set for one query. Additional conditions for column $j$ include applicability, version, and cutoff, jointly encoded as $M_{ij}=1$. Under common distance and tie rules, define

$$
E_j=\{i\in E:M_{ij}=1\},\quad
N_j^*=\operatorname{Top}_k(E_j),\quad
N_j(L)=\operatorname{Top}_k(\operatorname{Top}_L(E)\cap E_j),
$$

Here $\operatorname{Top}$ takes records at the smallest distances and returns all available if fewer exist. The exact reference for eligible retrieval is $N_j^*$. With nonnegative record weights $v_{ij}$, compute on the selected $N_j$

$$
S_j=\sum_{i\in N_j}v_{ij},\qquad
\widehat m_j=\frac{\sum_{i\in N_j}v_{ij}Y_{ij}}{S_j},\qquad
n_{\mathrm{eff},j}=\frac{S_j^2}{\sum_{i\in N_j}v_{ij}^2}.
$$

Require $S_j>0$. The final quantity measures weight concentration alone. Check repeated sources, dependence within batches, and temporal drift separately. For class probabilities, normalize across positive and negative judgments in the same column. For quantiles, construct the empirical distribution using that column's weights. Classifiers based on neighboring label counts also depend on how many labels were observed. Classical [multilabel $k$-nearest neighbors (ML-kNN), Zhang and Zhou (2007)](https://doi.org/10.1016/j.patcog.2006.12.019), uses positive counts among neighbors for Bayesian classification. Applying a count model for one positive out of ten judgments to one positive among just two judgments changes the evidence.

**Record-level check.** Four historical records at distances $1,2,3,4$ have responses $(0,1),(1,\text{unknown}),(\text{unknown},0),(1,1)$. Use inverse-distance weights and $k=2$.

| Selection | First column | Second column |
|---|---|---|
| Share first two, then filter by column | Contributors 1 and 2, $S_1=3/2$, prediction $1/3$ | Only record 1, $S_2=1$, prediction 1 |
| Retrieve two eligible records for each column | As above | Contributors 1 and 3, $S_2=4/3$, prediction $3/4$ |
| Continue to shared rank 3 only for the short column | Keep contributors and normalization unchanged | Same as exact columnwise search |
| Obtain a negative judgment for record 2, column two, then retrieve two again | As above | Contributors 1 and 2, prediction $2/3$ |

The first row is correct for visible results among two fixed neighbors. It falls short when each column needs two observations. The last row requires an actual additional judgment. In scikit-learn 1.7.1, [`KNeighborsRegressor.predict`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_regression.py#L224-L264) shares neighbors and denominators across response columns, appropriate for jointly visible outcomes. The interface check in §7.4 also shows that passing a response matrix with NaN directly cannot implement the first row.

### 10.2 Set a search budget when support is scarce

If the shared order is exact and matches each column's order before filtering, stop for column $j$ at its $k$th eligible record. Let $R_j$ be the corresponding shared rank. A single ordered stream for all columns need only reach $\max_j R_j$. If fewer than $k$ exist, establish this by exhausting the history or verifying a count. Returning $k$ eligible records from approximate search alone cannot establish that they are the nearest $k$. Different output distances or orders based on recency weights also require separate exact references.

Suppose each item in shared order independently qualifies for column $j$ with constant probability $p_j$. For an infinite sequence approximation, $\mathbb E R_j=k/p_j$. At finite length $L$, shortage probability is

$$
P(|N_j(L)|<k)=\sum_{b=0}^{k-1}{L\choose b}p_j^b(1-p_j)^{L-b},\qquad L\ge k.
$$

Use this calculation for an initial budget only if availability remains approximately stable conditional on rank and local features. For equal-probability sampling without replacement from a fixed finite pool, use the hypergeometric distribution. If high-value regions receive more annotations, measure quantiles of $R_j$ by local density. To bound the probability that any column fails, assign column limits summing to no more than the tolerated failure probability. Replay by request to measure actual joint failure rates.

| Diagnostic evidence | First change | Check to preserve |
|---|---|---|
| Enough nearby records in eligible history, shortage after truncation | Expand the pool, continue only for short columns, or build a separate index for sparse columns | Match $N_j^*$ under identical eligibility, distance, cutoff, and tie keys |
| All $k$ available but farthest distance excessive | Limit radius, shrink estimates by distance, or fall back | Compare primary and fallback losses on switched requests |
| Repeated entity or only one source determining the tail | Cap source weights, expand independent sources, or use a population-informed estimate | Check independent sources and prediction change after removing the largest |
| No eligible response even in the full history | Mark unavailable, obtain history, or use another validated design | Retain the column's request denominator and fallback reasons |

Even with independent local responses, $k=5$ cannot support arbitrary quantile precision. With upper-tail mass 0.05, five independent, identically distributed draws miss the tail with probability $0.95^5\approx0.774$. Check whether the model returns a value and whether the tail evidence is sufficient separately.

### 10.3 Hold distances fixed and vary visibility by column

**Reported check.** Use the handwritten digit data in §8.4, retaining the same order of 1,347 training and 450 test rows. Remove the four central pixels from the inputs and compute squared Euclidean distance on the remaining 60 raw grayscale values. Break ties stably by position in the training array. The reported check retained training responses independently with probabilities 1, 0.5, 0.2 and 0.05 in column order. Test responses stayed complete. For each query, compare the first five observed responses per column within a shared list with the first five in the entire eligible reference set.

The output count is unchanged. Observed counts are 1,347, 699, 268, and 55 respectively. Columns three and four are jointly observed 13 times. Only 11 rows contain all four. Deleting rows with any missing value to reuse an interface requiring complete responses would discard 1,336 training observations even for column one. Use equal-weight means, normalizing by actual count with one to four neighbors and falling back to the observed training mean of that column with zero neighbors. Each column's mean squared error includes all 450 requests.

| Shared list limit | Fallback counts by column | Upper left | Upper right | Lower left | Lower right | Column mean |
|---|---|---:|---:|---:|---:|---:|
| 5 | 0, 14, 141, 348 | 9.56711 | 11.07513 | 23.55689 | 33.09062 | 19.32244 |
| 20 | 0, 0, 5, 190 | 9.56711 | 10.53639 | 17.35314 | 28.22644 | 16.42077 |
| 80 | 0, 0, 0, 8 | 9.56711 | 10.55707 | 17.40658 | 21.94645 | 14.86930 |
| Exact five per column | 0, 0, 0, 0 | 9.56711 | 10.55707 | 17.40658 | 20.49849 | 14.50731 |
| First five without masking | 0, 0, 0, 0 | 9.56711 | 8.17156 | 9.79644 | 9.68942 | 9.30613 |

**Choose the next intervention.** Column four's loss fell from 33.09062 to 20.49849, showing that changing retrieval alone helped with existing labels. Restoring all labels yielded 9.68942. The remaining gap reflects changed observation information under this mask. Attributing all of it to retrieval error would overstate the opportunity. Columns two and three did slightly better at limit 20 than with five exact neighbors. Exact retrieval per column reproduces the specified rule. Prediction quality still depends on $k$ and the fallback.

Zero-neighbor counts alone miss shortages. At limit 80, column four still had fewer than five contributors on 337 requests, with 312 predictions differing from the exact results. Falling back whenever fewer than five were found would require fallback on all requests for columns three and four at limit 5. Mean loss across columns increased to 31.12794 under this change in fallback alone.

**Account for extra work.** In the complete shared order, mean ranks of the fifth observed neighbor by column were 5, 9.63, 25.81, and 110.60. Continuing only for short columns would require reading 110.65 items on average from the shared stream. The 95th percentile, using order statistic $\lceil0.95\times450\rceil$, was 183 and the maximum was 232. The comparison sorts all distances first. These positions identify where retrieval could stop. The check did not measure distance computations saved. At deployment, check whether the index supports continued iteration, whether a second request repeats prefix work, and how much latency waiting only for the sparse column adds to the entire response.
