# Estimate rare interactions with shared factors

Chapter VIII · [§1](selection.md) · [§2](additive.md) · **§3** · [§4](groups.md) · [§5](kernels.md) · [§6](rules.md) · [§7](review.md)

Check support for unseen combinations in §3.2. For the initial rank and penalties use "Start with the main effects" in §3.3. Consider field-specific factors in §3.4 only when the interaction partner matters.

Reported checks used a two-field factorization machine. A separate check used sparse embeddings in PyTorch 2.7.0.dev20250125. LIBFFM checks covered prediction only.

Factorization machine (FM). Root mean squared error (RMSE). Mean squared error (MSE).

## 3. Can rare combinations borrow information from others?

### 3.1 From explicit crosses to low-rank interactions

Consider two single-valued categorical fields with values $i,j$ and baseline score $\mu+a_i+b_j$. Check whether a given value shows stable residual differences across combinations. For bias in a few known combinations, add penalized indicators for those combinations. A shared structure merits testing when many combinations lack the observations needed to estimate separate coefficients but each value has a history with other partners.

For fields with $m,n$ values, collect all permitted crosses in the coefficient matrix $\Theta$. Map each value to an $r$-dimensional vector $u_i$ or $v_j$ and write

$$
\eta_{ij}=\mu+a_i+b_j+u_i^\top v_j,\qquad
\Theta=UV^\top,\quad \operatorname{rank}(\Theta)\le r .
$$

Interaction storage changes from $mn$ numbers for a full table to $(m+n)r$. Actual storage can increase if the original model kept only a few frequent crosses. Holding other parameters fixed, changing $u_i$ affects every combination using that vector. This coupling supplies predictions for unseen combinations and can harm common ones. Squared loss can estimate the mean directly. Under binary log loss, $\eta$ usually represents log odds. The low-rank assumption applies to interactions on that score scale.

The second-order FM of [Rendle (2010)](https://doi.org/10.1109/ICDM.2010.127) extends this construction to general sparse inputs. For $p$ coordinates, give coordinate $h$ vector $z_h$ and define

$$
\eta(x)=\mu+\sum_h w_hx_h+
\sum_{h<l}x_hx_l\,z_h^\top z_l.
$$

One-hot encoding both single-valued fields with all levels retained leaves exactly two nonzero coordinates per row and recovers the earlier model. With more fields, a standard FM shares each coordinate's vector across all partner fields. Each cross-field interaction block has bounded rank and shares parameters. This gives no rank-$r$ bound on the full coefficient matrix after zeroing its diagonal. Continuous features scale interactions by $x_hx_l$. Recheck penalties and update sizes when scales change.

The choice here concerns the pairs of fields that can interact and the factors they share. An implementation can use automatic differentiation to fit the same model. Consult `ml-build-deep-learning` when a neural encoder learns jointly with these factors and its architecture or updates affect the comparison.

### 3.2 Why familiar values may still leave unseen combinations unidentified

Place the two fields' values on opposite sides of a graph. Connect combinations observed during training and retain eligible counts and weights on each edge. Count distinct partners at both ends of each target pair, check whether the endpoints share a connected component, and determine whether the connections depend on a few individuals or brief periods. Never automatically fill unobserved combinations with zero responses. See [Király, Theran, and Tomioka (2015)](https://www.jmlr.org/papers/v16/kiraly15a.html) on how observation locations affect identifiability in matrix completion.

**Minimal counterexample.** Fix main effects, assume rank one, and observe $\Theta_{11}=\Theta_{22}=1$. Both $u=v=(1,1)^\top$ and $u=v=(1,-1)^\top$ fit both observations exactly with equal squared factor penalties. Yet they predict 1 and $-1$ for $\Theta_{12}$. Duplicating each observed edge 10,000 times rules out neither solution. An additional exact observation $\Theta_{12}=1$ forces $\Theta_{21}=\Theta_{11}\Theta_{22}/\Theta_{12}=1$ under rank one, but still leaves the factor for a third, entirely new value unknown. With noise, direct substitution becomes extremely unstable near a zero denominator.

Connectivity provides only an initial screen. Fix the right-hand factors and all main effects. Let $J_i$ contain observed partners of left-hand value $i$, with edge weights $c_{ij}>0$. Under squared loss the information about $u_i$ depends on

$$
G_i=\sum_{j\in J_i}c_{ij}v_jv_j^\top .
$$

If some $d\ne0$ satisfies $G_id=0$, then $u_i$ and $u_i+d$ fit observed combinations identically. For these observations to determine the interaction with a new partner $j_*$, $v_{j_*}$ must lie in the span of the observed vectors. Inspect the spread of nonzero eigenvalues and the target vector's distance to that span. A penalty can make the equations solvable, but estimates in unobserved directions depend on that penalty. The conditional argument cannot establish identifiability for a joint fit of both sets of factors. Across initializations, compare predictions and losses for the same pairs. A common orthogonal rotation of the latent vectors leaves inner products unchanged.

### 3.3 Sparse computation, interaction restrictions, and fit checks

Let $s$ count distinct nonzero input coordinates and let $t=\sum_h x_hz_h$. Expanding the square and canceling diagonal terms gives interaction $I$ and its derivatives as

$$
I=\frac12\left(\|t\|_2^2-\sum_hx_h^2\|z_h\|_2^2\right),\qquad
\frac{\partial I}{\partial z_h}=x_h(t-x_hz_h).
$$

Accumulation over nonzero coordinates takes $O(sr)$ operations for evaluation and active factor gradients. Aggregate repeated entries at the same coordinate first. Treating two unit entries at one coordinate as distinct partners introduces a spurious $\|z_h\|^2$. Compute all per-example derivatives from the same pre-update state. Applying fixed decay only to active coordinates makes the number of penalties frequency-dependent. For global decay at every step, record the last update of each coordinate and apply any intervening decay before reuse.

**Reported check.** For $x=(2,1,-1)$ and factor rows $(1,0),(1,1),(0,2)$, double-precision NumPy calculations gave pair contributions $2,0,-2$. The fast expression with $t=(3,-1)$ also gave $I=0$. Derivative rows were $(2,-2),(2,-2),(-3,-1)$. Elementwise central differences with step $10^{-5}$ differed by less than $2\times10^{-10}$ in maximum absolute value. Forbidding interaction between the second and third coordinates changes the correct result to 2. Checking the unrestricted sum alone would miss this requirement.

For multivalued fields, decide whether values within one field may interact. Define $t_f=\sum_{h\in f}x_hz_h$. If only unordered field pairs in $\mathcal A$ are allowed, list each once and compute $\sum_{(f,g)\in\mathcal A}t_f^\top t_g$. For all pairs of distinct fields, use $(\|t\|^2-\sum_f\|t_f\|^2)/2$. Trace crosses, historical statistics, and hash buckets back to their sources when restrictions refer to raw fields. A bucket combining permitted and prohibited sources prevents enforcement by bucket index alone.

For example, with total weight $W=\sum_i c_i>0$, consider the objective

$$
\frac{1}{W}\sum_i c_i\ell(y_i,\eta_i)
+\frac{\lambda_w}{2}\|w\|_2^2
+\frac{\lambda_z}{2}\sum_h\|z_h\|_2^2 .
$$

**Start with the main effects.** At $r=0$, select $\lambda_w$ for the mean loss above using [Chapter IV §3.4](../linear/penalty.md#34-set-the-initial-search-range-from-the-problem-scale). Keep that value for the first rank-one fit to see what the factors add. All-zero factors also have zero interaction gradients. Start with small independent random values and record the initial distribution of interaction scores. For distinct coordinates with independent, identically distributed entries of mean zero and standard deviation $\sigma$, the inner product has variance $r\sigma^4$. To keep initial variance for a single pair fixed, scale $\sigma$ as $r^{-1/4}$. Check initial scores for entire rows separately when active pair counts vary.

**Set the factor penalty separately.** For an initial range, use the factor matrix $Z$ at a nonzero initialization and the gradient $G$ of the mean data loss with respect to $Z$ over the fitting rows. For $G\ne0$, the trial value $\lambda_z=\lVert G\rVert_F/\lVert Z\rVert_F$ makes the penalty gradient and data gradient equal in norm at that point. Compare this scale with one tenth of it on the same development folds, then adjust the range from the observed losses. Equal norms give a scale for the search. They do not imply that the gradients cancel or that this penalty will perform best. If the data gradient vanishes, first verify active pairs, initialization and the update. Check that the implementation uses the same loss denominator and decay rule.

**Choose between a change in rank and a change in shrinkage.** Compare prediction losses without the penalty term. Use the same development requests, separate the strata in §3.5 and check measured fitting and prediction costs. Select stopping and factor shrinkage for each rank. Revisit $\lambda_w$ near its initial value if the fitted main effects change substantially.

| Evidence | First change | When to stop or change direction |
|---|---|---|
| Both losses stall, or fits from different initializations reach substantially different training objectives at the same rank. | Check active pairs, progress of the optimizer and the stopping rule across seeds. If factors collapse, compare a weaker $\lambda_z$ from the same nonzero initialization. | Resolve unstable optimization before attributing errors to rank. Retain main effects alone if interactions give no useful gain. |
| Converged fits miss repeatable differences among well-supported combinations. | Count distinct partners and independent sources first. For two fields, repeated copies of an edge add no directions. Where broader coverage makes added directions plausible, try rank four after rank one, then eight if errors persist. | For each trial with two fields, inspect the spectrum of $G_i$ and the target direction at the candidate rank (§3.2). Compare predictions across seeds. Stop increasing rank when held-out gains cease or extra computation exceeds the budget. |
| Higher rank improves training loss alone. | Retain the lower rank as the reference. If the higher rank improves held-out predictions for supported pairs but loses that gain on unstable rare pairs, first increase $\lambda_z$ at the higher rank. | Keep the higher rank only if the gain survives retuning and required groups meet their limits. If no such gain appears across suitable penalties and stopping points, return to the lower rank. |
| Errors concentrate on pairs with unconstrained directions or entirely new values. | Check connectivity and available history in §§3.2 and 3.5. Compare main effects, eligible side information or a fallback for those requests. | More factors cannot identify directions absent from the available observations. If the remedy needs a new source of information, compare the complete alternatives with `ml-design-approach`. |

In the two-field check, $r$ distinct partners are necessary to span $r$ directions but do not guarantee that span. Prediction for one partner can require fewer directions. A rank-one fit can reveal at most one direction. Assess any additional directions in the higher-rank trial.

Regularization also determines which directions merit factors. For two fields with fixed main effects, let $R$ be the complete response matrix after subtracting those effects. Write the objective as $\|R-UV^\top\|_F^2+\lambda(\|U\|_F^2+\|V\|_F^2)$. Take unit singular vectors $a,b$ such that $a^\top Rb=\sigma_1$, the largest singular value. Adding a rank-one term from zero along $u=\sqrt t\,a,v=\sqrt t\,b$, $t\ge0$, changes the objective by $t^2+2(\lambda-\sigma_1)t$. If $\sigma_1>\lambda$, moving along this direction improves on zero factors despite their zero gradient. If $\sigma_1\le\lambda$, summing $u^\top Rv\le \sigma_1(\|u\|^2+\|v\|^2)/2$ over columns proves global optimality at zero. This separates stalled initialization from a zero solution due to strong regularization. For missing cells or unequal weights, redo the calculation with the observed loss. Leave blank cells unobserved.

See [Rendle (2012)](https://doi.org/10.1145/2168752.2168771) for implementations and learning methods. The [libFM 1.30 manual, §3.3](https://www.libfm.org/libfm-1.30.manual.pdf#page=6) distinguishes stochastic gradient descent (SGD), alternating least squares, and Markov chain Monte Carlo. For the first two, the three `-regular` values apply to the intercept, linear terms, and quadratic terms, respectively. Specify `-method` and `-init_stdev` explicitly for reproduction and check the loss denominator. See [Hastie et al. (2015)](https://www.jmlr.org/papers/v16/hastie15a.html) for alternating penalized least squares with one side fixed. Exact conditional updates ensure a nonincreasing objective without guaranteeing a global optimum.

### 3.4 Are the extra field-aware parameters worthwhile?

The field-aware factorization machine (FFM) of [Juan et al. (2016)](https://doi.org/10.1145/2959100.2959134) lets coordinate $h$ select a vector according to partner field $f(l)$. The interaction becomes $z_{h,f(l)}^\top z_{l,f(h)}$. With only two single-valued fields each value has one partner field. Given identical permitted interactions, factor dimension, and other terms, this extension adds no cross-field expressive capacity. With several partner fields, first check whether standard FM residuals vary systematically by partner field and count effective observations of each value with each partner field.

For $F$ fields, allocating every cross-field vector and no within-field vectors increases the factor count from $pr$ to $p(F-1)r$ scalars. With one million coordinates, 20 fields, and eight-dimensional single-precision factors, parameter storage alone grows from about 30.52 MiB to 579.83 MiB. Recalculate from the actual layout if it allocates same-field slots or per-parameter squared-gradient accumulators. Pairwise prediction costs $O(s^2r)$. With one active value per field, there are $F(F-1)/2$ cross-field pairs. Adding one active field introduces $F$ new pairs. Check that training and prediction enforce the same permitted pairs.

**Implement the same objective with sparse embeddings.** In PyTorch, map a coordinate index to an FM factor row or a coordinate and partner field index to an FFM row. Multiply each retrieved vector by its input value, take inner products only for approved pairs, then add the intercept and main effects. When loading a test matrix with [`Embedding.from_pretrained`](https://github.com/pytorch/pytorch/blob/66d78ef560476b6edf8113b006fa0442dd8c9920/torch/nn/modules/sparse.py#L215-L265), set `freeze=False` explicitly. The option `sparse=True` concerns [weight gradient storage](https://github.com/pytorch/pytorch/blob/66d78ef560476b6edf8113b006fa0442dd8c9920/torch/nn/modules/sparse.py#L33-L51). The full parameter table still requires allocation. Check optimizer support for sparse gradients and how gradients for repeated indices combine.

**Reported check.** Reuse $x=(2,1,-1)$ and the three factor rows in §3.3. Append an unused row $(2,2)$ and recompute the full FM interaction with a double-precision embedding table. After `backward()` on the interaction score, `weight.grad.coalesce()` contained only the three accessed rows. Their gradients matched the analytical values element by element. Separately, reset to the initial table, set $\lambda_z=0.2$, use plain gradient descent with step 0.1, and omit data loss. A full update multiplies every row by $1-0.1\times0.2=0.98$, changing row four to $(1.96,1.96)$. Backpropagating 0.1 times the sum of squares of just the three retrieved rows and updating with `SGD(lr=0.1, weight_decay=0)` left row four at $(2,2)$. Checking only accessed rows would miss the objective change.

**Reported check of how an unknown coordinate changes an existing pair's weight.** This test used LIBFFM commit `af3ae37`, [`ffm_predict`](https://github.com/ycjuan/libffm/blob/af3ae37c09e31b95ebbc944d21494029122e58e5/ffm.cpp#L685-L696) and the [scalar pairing path](https://github.com/ycjuan/libffm/blob/af3ae37c09e31b95ebbc944d21494029122e58e5/ffm.cpp#L191-L235). The original source was compiled with Apple Clang 17.0.0 and `-std=c++14 -O2`, without Streaming SIMD Extensions or Open Multi-Processing (OpenMP). Here SIMD means single instruction, multiple data. A single-precision model with two fields, two coordinates, and factor dimension one was constructed directly with all factors set to 1. Only prediction ran. Each input triple gives field index, coordinate index, and value.

| Input | Pair score with row normalization | Returned probability | Probability without normalization |
|---|---:|---:|---:|
| $(0,0,1),(1,1,1)$ | $1/2$ | 0.622459 | 0.731059 |
| Append $(1,2,1)$ | $1/3$ | 0.582570 | 0.731059 |

This version [normalizes by row by default](https://github.com/ycjuan/libffm/blob/af3ae37c09e31b95ebbc944d21494029122e58e5/ffm.h#L30-L36). Coordinate 2 fell outside the model and was skipped during pairing, yet it had already contributed to the row's squared norm. Changing the second field index in the first row to 0 also gave 0.622459. Two active coordinates from the same field can pair. If serving must ignore unknowns, handle them before normalization and replay unknown values in isolation, multiple values from one field, and repeated coordinates. This interface applies a logistic transformation directly to the pair score. Do not assume it adds the earlier baseline's main effects.

**Production evidence.** In Criteo's advertising system, [Juan, Lefortier, and Chapelle (2017, sections 2.1–2.3 and Table 3)](https://doi.org/10.1145/3041021.3054185) compared against logistic regression with crosses. They replaced both the click-through and post-click conversion models and refreshed both alternatives synchronously. In an online test of about five billion impressions, advertiser value divided by cost rose by 0.97% overall and 2.61% among small advertisers averaging fewer than 30 sales a day. With two latent factors, prediction took about twice as long as the baseline. Feature processing accounted for substantial additional work per request. These results support comparing end-to-end benefits at equal refresh rates. The small-advertiser stratum used sales volume rather than pair frequency, and the experiment did not isolate FFM's gain over a standard FM.

**Which pairs can a hash collision affect?** Suppose an FFM indexes parameters by bucket and partner field. Two values of the same source field sharing a bucket also share $F-1$ sets of vectors when allowed to interact with all other fields. A pair's data gradient directly updates only the participating vectors. If source field is a separate key dimension, equal buckets from different sources need not share parameters. Conversely, including the source field in the hash input cannot guarantee different buckets. Use separate tables or disjoint index ranges for strict isolation.

Replay frequent and rare keys with vectors initially fixed. Update only the parameters for one value and a designated partner field. Check whether the other value's score with that field also changes. Then vary the bucket count or hash seed and compare stratum errors and memory. Signed hashing can change a contribution's direction but cannot recover parameters already merged. The linear inner-product properties of feature hashing in [Weinberger et al. (2009)](https://doi.org/10.1145/1553374.1553516) do not establish unbiasedness of individual fitted interactions.

### 3.5 Evaluate new combinations and cold starts separately

Count occurrences of individual raw field values and pairs in eligible training records. Identify new values first, then stratify remaining requests by pair count. Set and freeze the low-frequency boundary before comparison according to the evidence needed for the target and the project's coverage requirements. With multiple field pairs, designate the pair to check or specify how to assign a whole row to exactly one stratum so overall loss counts it once.

| Request stratum | Most useful comparison | Evidence for changing the method |
| --- | --- | --- |
| Frequent observed pairs | Penalized explicit crosses | If low rank consistently suppresses important differences, inspect the rank limit or retain extra offsets only for supported combinations |
| Rare observed pairs | Main effects, smoothed history, and shared factors | Recompute by time and independent source to see whether a few repeated records explain the gain |
| Familiar values in unseen pairs | Main effects, FM, and a feasible categorical tree | Separate pairs across components, weakly connected pairs, and well-supported pairs. Check stability across fits |
| At least one entirely new value | Available side information, a trained unknown category, or a predetermined fallback | Never use randomly initialized factors directly for unsupported values. Check when to switch after history first becomes available |

**Reported check of prediction rules for unseen pairs and new values.** Treat image index and pixel position in [`load_digits`](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_digits.html) as two single-valued fields and predict grayscale intensity. Only the indices are available. The model receives no digit labels, adjacency, or other inputs. This tests matrix completion and cannot be compared with digit classification scores. Set `rng=np.random.default_rng(42)` and select the original images at `rng.permutation(1797)[:240]`. Relabel them 0 through 239 in order. For the first 192 images, use the same generator in sequence and call `rng.choice(64,48,replace=False)` once per image to select training positions. Keep zero intensities. The 9,216 observations cover each position in 131 to 157 training images. Hold out the remaining positions of the first 192 images and all positions of the last 48 images, giving 3,072 cells in each set. The first lacks combinations and the second lacks entire image identities.

Fix $\mu$ at the training cell mean of 4.94281684. On observed cells $\Omega$, the custom two-field FM minimizes

$$
\sum_{(i,j)\in\Omega}(y_{ij}-\mu-a_i-b_j-u_i^\top v_j)^2+
10\left(\|a\|^2+\|b\|^2+\|U\|_F^2+\|V\|_F^2\right).
$$

Initialize $b=0$ and $V$ with `np.random.default_rng(seed).normal(0,.1,(64,r))`. Holding position parameters fixed, form $B_i$ with rows $(1,v_j^\top)$ and $d_i$ with corresponding entries $y_{ij}-\mu-b_j$, including only observed cells. Solve

$$
(B_i^\top B_i+10I)
\begin{pmatrix}a_i\\ u_i\end{pmatrix}
=B_i^\top d_i .
$$

Update all images, exchange roles, and update all positions to complete one round. Run 100 rounds, checking that no round increases the objective by more than $10^{-5}$. For each rank use seeds 0, 1, and 2. Calculate RMSE for each run before averaging the three results. Set $a_i=0,u_i=0$ for entirely new images. Leave all predictions unclipped.

The comparator used scikit-learn 1.7.1's `Ridge(alpha=10, fit_intercept=False, solver="lsqr", tol=1e-12)` on responses after subtracting $\mu$, setting unknown indicators to zero. The explicit-cross comparator allocated a column to each training cell. All unseen crosses therefore contributed zero. The categorical tree comparator fitted raw intensities with `HistGradientBoostingRegressor(categorical_features=[True,True], early_stopping=False, random_state=0)` and other settings at their defaults. All methods used the same observed cells and two holdouts. Replacing new image indices with missing values (“not a number,” NaN) while retaining positions left every categorical tree prediction unchanged on those 3,072 cells. At each position the predictions for all 48 new indices were identical.

| Method | Training cell RMSE | Unseen pair RMSE for familiar images | New image RMSE |
| --- | ---: | ---: | ---: |
| Main effects only | 4.32842 | 4.22845 | 4.32497 |
| Main effects and all observed crosses | 3.93662 | 4.22914 | 4.32661 |
| Categorical histogram gradient boosting | 2.08993 | 3.47939 | 4.51086 |
| FM, $r=1$ | 3.96089 | 4.02454 | 4.31841 |
| FM, $r=4$ | 2.96094 | 3.48896 | 4.32004 |
| FM, $r=8$ | 2.27531 | 3.23010 | 4.85773 |
| FM, $r=16$ | 1.44116 | 3.06913 | 4.92707 |

Why did explicit crosses reduce training error with almost no gain in completion? Given main effects, let $e$ be a cell's residual and $c$ its dedicated coefficient. Minimizing $(e-c)^2+10c^2$ gives $c=e/11$ and a minimized contribution of $10e^2/11$. With one training observation per cell, eliminating all crosses amounts to changing the main-effect penalty from 10 to 11. Refitting main effects with that value yielded a maximum absolute prediction difference below $2\times10^{-11}$ from the explicit-cross model over all held-out cells.

Why does error for new images change with rank even without $u_i$? Joint fitting changes $b_j$, and the training images' average factor $\bar u$ need not be zero. Keep each fit fixed and instead use the average prediction at position $j$ over all 192 training images, $\mu+\bar a+b_j+\bar u^\top v_j$. This quantity can be precomputed at release. At rank 8, new image RMSE fell from 4.85773 to 4.31632 with every familiar image result unchanged. Verify whether equally weighted training images represent target new images before selecting this fallback. Weighting by request volume requires reestimation.

The original zero-parameter fallback also permits a calculation of when to switch. Let $\pi$ denote the share of target pixel requests for new images. Vary only the two shares and retain the observed conditional errors. Averaging rank-8 MSE across the three seeds first gives an MSE change relative to main effects of approximately $-7.44623(1-\pi)+4.89216\pi$. The preference reverses above roughly 60.35% new images. This boundary applies only to this fallback and these conditional errors. With the average prediction above, new image MSE changed from 18.70534 for main effects to 18.63060, a difference of about $-0.07474$. These point estimates show no reversal for any $\pi\in[0,1]$. They cannot establish population superiority.

All FM ranks used 100 rounds and the same penalty coefficient, with per-round computation varying by rank. Neither elapsed time nor penalties were matched across the categorical tree and ridge comparisons. Round-by-round checks establish neither convergence nor global optimality. No independent comparison confirmed a best configuration. Each pair of indices occurred only once, so this example tests only the last two holdout conditions in the stratum table. For deployment, keep all fallback requests and **pool squared errors by target stratum share before taking the square root**. If only a few known combinations benefit or new values lack reliable predictions, prefer explicit crosses or a shared main-effect model.
