# Account for exposure and missing judgments

Chapter IX · [§1–2](objective.md) · **§3** · [§4–5](fit.md) · [§6–7](../outputs/supervision.md) · [§8](../outputs/sharing.md) · [§9–10](../outputs/dependence.md) · [§11–12](../outputs/constraints.md)

Trace display, examination, response and sampling separately. Check joint availability before weighting pairs.

Normalized discounted cumulative gain (NDCG). Discounted cumulative gain (DCG). Click-through rate (CTR). Support vector machine (SVM).

## 3. How display, annotation, and negative sampling change the ranking objective

**Decide what to recover first.** Predicting click probability at a position on the current page, estimating the probability that an examined result is useful, and comparing the total gain of two new lists require different observations. Even with the same click table, correction denominators may differ. Establish a comparison with independently judged candidates first. If only behavior logs are available, determine which judgments the logs can recover before selecting an objective from §2.

### 3.1 Trace each selection within a query

Fix the identities eligible when the request occurred. The following derivations concern one query and omit $q$. An identity can have multiple impressions. Retain each instance, its order, and its parent query. For each row below, recover the conditions or probabilities for advancing to the next step.

| Records | Facts to reconstruct | Consequence of missing records |
|---|---|---|
| Eligible universe $U_q$ and ranker inputs $C_q$ | Filtering rules, cutoffs, upstream version, inclusion probabilities, and reasons for exclusion | Within-set observations cannot recover relevance for permanently excluded items |
| Actual displays | Logging policy, available and actual positions, unit and probability of random assignment, page layout | No way to distinguish lack of display, display without a click, and lost logs |
| Behavior and judgments | Evidence of examination, clicks, annotation assignments and completion, label maturity time | Users may never have seen unclicked items. Unjudged items may never have entered the annotation pool |
| Rows and pairs used for training | Retention rules, sampling distribution, replacement, multiplicity, model version used to select hard examples | No way to reconstruct each comparison's contribution to the original objective |

If the event is a click within a specified window and impression logs, tracking, and the window are complete, a displayed item without a click has outcome zero. For latent relevance, the meaning of zero depends on examination. Human judgments also face selection. A pool formed by combining the top results from several old systems may miss relevant items only a new system retrieves. When expanding the pool, prioritize positions where old and new rankings differ substantially and retain a random sample with known probabilities elsewhere in the target range. If only disagreements receive judgments, state which comparisons they settle and which population quantities remain unidentified.

Let $J_i$ indicate a reliable judgment on candidate $i$, and let $z_i$ be an additive contribution such as true gain times a fixed rank discount. Let $X$ include candidate, request, and other information available before sampling. If $J_i$ and $z_i$ are conditionally independent given $X$ and $\rho_i=P(J_i=1\mid X)>0$, then $J_i z_i/\rho_i$ has conditional expectation $\mathbb E[z_i\mid X]$. With a specified random design, one can also fix all $z_i$ and take expectations over design inclusion probabilities. When annotators tend to skip difficult cases, assignment probabilities alone miss selection at completion. Audit incomplete assignments, estimate the completion mechanism, or obtain an independent sample subject to mandatory review.

**Can an existing fit reduce variance?** Estimate $m_i=m(X)$ and $\widehat\rho_i>0$ on data separate from these evaluation records. Holding both estimates fixed under the preceding assumptions, derive the conditional bias of the augmented inverse probability estimator. With $\mu_i=\mathbb E[z_i\mid X]$,

$$
\widehat z_i=m_i+\frac{J_i}{\widehat\rho_i}(z_i-m_i),\qquad
\mathbb E[\widehat z_i\mid X]-\mu_i
=\left(1-\frac{\rho_i}{\widehat\rho_i}\right)(m_i-\mu_i).
$$

When judgment completion is observable, sum predictions for all target items and add weighted residuals for judged items. Correct specification of either model makes this bias zero. Compare error and variability for direct prediction, inverse probability weighting, and the augmented estimator on the same independent judgments. Click logs alone rarely identify examination for $J_i$. Substituting the click itself removes residuals for examined but unclicked items. Compare [Dudík et al. (2011)](https://icml.cc/2011/papers/554_icmlpaper.pdf) on policy evaluation with [Oosterhuis (2023)](https://doi.org/10.1145/3569453) on unobserved examination.

### 3.2 Account separately for position bias and candidate selection

Begin with a simple binary click model under query context $X$. Let $Y_i\in\{0,1\}$ be the response candidate $i$ would elicit on full examination and $E_i$ indicate actual examination, set to zero without display. Then $c_i=E_iY_i$ is the click. Interpreting $Y_i$ as relevance requires evidence that the response matches the intended judgment. If a title induces misleading clicks or the page already displays the answer, obtain separate satisfaction or relevance judgments.

Suppose the old policy places item $i$ at position $r$ with probability $b_{ir}$. Undisplayed items occupy no position. Assume assignment is independent of potential response given the context, examination probability $e_r$ depends only on context and position, and examination leaves the potential response unchanged. Then

$$
h_i=P(E_i=1\mid X)=\sum_{r\ge1} b_{ir} e_r,\qquad
\mathbb E[c_i\mid X,Y_i]=h_iY_i.
$$

For independently determined new ranks $r_i^*$ with $h_i>0$ for all new top-$K$ items, one estimator of binary relevance DCG is

$$
\widehat{\mathrm{DCG}}@K
=\sum_{i:r_i^*\le K}D(r_i^*)\frac{c_i}{h_i}.
$$

An undisplayed item contributes zero clicks on this occasion, yet its new rank must remain recoverable. Use the **new rank** for $D$ and the **old policy** for $h_i$. Conditioning the latter on inclusion in $C_q$ limits the result to candidates under that condition. To cover $U_q$, include upstream selection in $b_{ir}$. If both candidate generation and reranking change, check joint support across stages. [Gupta et al. (2025)](https://doi.org/10.1145/3731120.3744583) analyze two-stage policies using empirical evidence from semisynthetic benchmarks.

To see what position correction misses, let $R_i$ be the observed position. With positive examination probabilities at every possible display position,

$$
\mathbb E\!\left[\frac{\mathbf 1\{i\text{ displayed}\}c_i}{e_{R_i}}\,\middle|\,X,Y_i\right]
=Y_i\sum_r b_{ir}.
$$

Take the entire ratio as zero without display. If every item appears, the right side equals $Y_i$. With partial display it still includes the item's display probability. Divide again by the known display probability, or use $h_i$ averaged over the old policy as above. The two estimators can differ on individual observations and in variance. See [Oosterhuis and de Rijke (2020, Eq. 13)](https://doi.org/10.1145/3397271.3401102).

**Pointwise training with correction.** At a fixed score $s_i$, write a binary loss as $\ell(0,s_i)+Y_i[\ell(1,s_i)-\ell(0,s_i)]$. Replacing $Y_i$ with $c_i/h_i$ in the second term alone gives an unbiased loss estimate. For logistic loss the estimator and first derivative are

$$
\widehat\ell_i=\log(1+\exp s_i)-\frac{c_i}{h_i}s_i,\qquad
\frac{\partial\widehat\ell_i}{\partial s_i}
=\frac{1}{1+\exp(-s_i)}-\frac{c_i}{h_i}.
$$

The first term needs all target candidates or a separate probability sample representing them. Weighting the whole row loss by $1/h_i$ would amplify the first term too and change the gradient. Even upweighting only clicked rows introduces bias. With $Y_i=1,h_i=1/2,s_i=0$, the true gradient is $-1/2$. Doubling the weight of clicked rows and leaving unclicked rows unchanged gives expected gradient $(-1+1/2)/2=-1/4$. Moreover, one click can give $c_i/h_i>1$, so its unconstrained empirical loss can approach negative infinity as $s_i\to+\infty$. Check target ranges, the optimization interface, and regularization first. Choose constraint strength against independent judgments. Unbiased loss estimates at fixed scores do not guarantee an unbiased fitted model.

**Which metrics remain unavailable?** Binary click rates alone generally cannot recover $\mathbb E[2^{y_i}-1\mid X]$ for graded relevance. For NDCG, divide the estimated DCG by each query's ideal gain if known and positive. Estimating the ideal order from the same sparse clicks and dividing two random quantities generally introduces bias. With diversity, substitution, or earlier results affecting later examination, first check whether item contributions transfer across lists. For gain defined only on a full list, one option weights its observed gain by the ratio of the target policy probability to the logging policy probability of that list. This requires positive logging probability for every target list, list assignment independent of potential gains given request information, and observed feedback equal to the potential gain of the assigned list. Each item may have appeared individually without a single joint display matching the new policy. Obtain interventions on lists, justify additional structural assumptions independently, or narrow the comparison.

### 3.3 Estimate examination probabilities from randomized swaps and test the assumptions

Within strata of requests with the same examination mechanism, randomize positions and compare click-through rates (CTR) for **candidates of the same origin**. If the original first item randomly stays first or moves to $r$, the model gives $\mathrm{CTR}_{1\to r}/\mathrm{CTR}_{1\to1}=e_r/e_1$, assuming a positive denominator, unchanged appeal, and no other layout change. Comparing positions $r$ and 1 directly in ordinary logs confounds position with quality differences from the original ranking. If only relative rates are identifiable, a common scale often cancels for within-group ordering. Anchor each scale to recover absolute probabilities or to combine query contributions across devices with different scale factors. Check how rescaling the training loss affects regularization strength.

Historical random assignment can also help. Identify cases where two rankers would put the same result in different positions for the same request. Reconstruct comparable samples using assignment probabilities and each position's opportunity to receive the result. In a graph with positions as vertices and informative swaps as edges, check whether each target position connects to the reference and whether a few queries alone support the connection. If the two versions ran during separate periods, address changes in the user and request mix. A version change alone does not establish random assignment.

In the Google Drive search study by [Agarwal et al. (2019, §5.2, Fig. 2 and Table 2)](https://doi.org/10.1145/3289600.3291017), the search overlay displayed at most five items. The researchers collected 877,689 queries over two weeks, with users randomly assigned to two rankers. Identical first five results on 75.26% of queries provided no swap information. The AllPairs relative examination curve estimated across position pairs more closely matched adjacent-swap experiments than raw click rates or the paper's regression expectation-maximization estimates. The swap comparison used another period and ranker, so interpretation assumes stable examination behavior. This study compared examination estimates. Ranking gains for a new model require separate evidence.

[Joachims, Swaminathan, and Schnabel (2017, §7.6, Table 1)](https://doi.org/10.1145/3018661.3018699) estimated relative examination from randomized swaps in arXiv full-text search and trained linear rankers on 21 days of clicks. In an online interleaving against uncorrected support vector machine ranking (SVM-Rank), the propensity-weighted model won 95 queries, lost 60, and tied 102. These counts measure relative preference under that particular interleaving rule. They cannot be converted to percentage growth in CTR or NDCG.

**Check the click model when systematic bias persists after swaps.** If trust in high positions induces clicks even on irrelevant results, consider a position-specific affine relationship.

$$
P(c_i=1\mid X,R_i=r)=\alpha_r\,P(Y_i=1\mid X)+\beta_r.
$$

If potential relevance is independent of position assignment conditional on $X$, the coefficients are identified, and $\alpha_r>0$, then $(c_i-\beta_r)/\alpha_r$ recovers mean relevance for displayed items. Handle undisplayed items separately. Dividing by the position coefficient alone leaves intercept bias. The correction can be negative or exceed 1. Clipping to the probability interval changes its expectation. [Vardasbi et al. (2020)](https://doi.org/10.1145/3340531.3412031) and [Oosterhuis (2022)](https://doi.org/10.1145/3539813.3545137) discuss which behaviors allow correction. Without independent judgments or other identifying conditions, one CTR equation at one position cannot identify relevance, slope, and intercept jointly.

Separate branches for position and content still require evidence that the effects can be separated. [Hager, Zoeter, and de Rijke (2025, Theorem 4.1)](https://arxiv.org/abs/2506.20501v1) analyze feature overlap across positions in additive two-tower models. With fixed logs, check whether similar content appeared at several positions and inspect errors on held-out swaps. If old model scores on the content side almost determine position, removing the position branch at prediction may retain the old ranking's influence.

### 3.4 Calculate decision bias and variance before clipping weights

With known $h_i$ and binary $c_i$, the conditional variance of $c_i/h_i$ at $Y_i=1$ is $1/h_i-1$. Capping weights at $w_i=\min(1/h_i,w_{\max})$ changes expected contribution to $Y_i\min(1,h_iw_{\max})$. Inspect which candidates lose influence by target rank. If they are primarily the results the new ranker should recover, clipping may change the optimal order.

**Arithmetic check.** Two candidates for one request type have independent potential responses with probabilities $0.4,0.8$. The old policy always displays A and users always examine it. B appears with probability $1/2$ and receives examination with probability $1/5$ on display. The random variables governing display of B and subsequent examination are independent of one another and both responses. Compare expected binary gain with B first versus A first. The target difference is $0.8-0.4=0.4$. On the same requests, estimate it by averaging $w c_B-c_A$, always dividing by all requests. Enumerating the 16 combinations of four binary variables gives the following results.

| Treatment of B | $w$ | Expected difference | Variance per request |
|---|---:|---:|---:|
| Raw clicks | 1 | −0.32 | 0.3136 |
| Correct examination conditional on display only | 5 | 0 | 2.0800 |
| Cap full weight at 4 | 4 | −0.08 | 1.4176 |
| Cap full weight at 6 | 6 | 0.08 | 2.8896 |
| Correct display and examination | 10 | 0.40 | 7.6000 |

Here $P(c_B=1)=0.08$, so the variance is $0.24+0.08\times0.92w^2$. Over $n$ independent repetitions, weights 4 and 10 give mean squared errors of $0.2304+1.4176/n$ and $7.6/n$ for the estimated mean. For $n\le26$, weight 4 gives lower mean squared error yet the expected difference still has the wrong sign. For ranking, compare decision losses directly and report sensitivity to the clipping threshold.

For a practical check, fix the evaluation queries, denominator, available judgments, and candidates. Train with no correction, full correction, and several clipping levels. Evaluate all variants on the same independent judgments or with the same valid counterfactual estimator. Each model's training weights should not define its own success criterion. By position and query type, report minimum propensity, contribution share from the largest weights, fraction clipped, and independent query count. Estimate variation by random assignment unit or blocks of dependent requests. Include propensity estimation uncertainty when estimated from data. If a few queries determine the conclusion, prioritize more random observations at those positions. Relaxing the cap alone creates no new information.

### 3.5 Which pairwise losses require joint observation?

Decompose the pairwise objective first. A term expressible as $Y_i$ times a known function of candidate scores requires observation correction only for $i$. Requiring a positive $i$ and a negative $j$ gives a true coefficient $Y_i(1-Y_j)$. Let $h_{ij}$ be the probability of examining both on the same request. Conditional on the full potential responses and inputs, assume individual and joint probabilities are known and positive. With $c_i=E_iY_i$,

$$
\mathbb E\!\left[\frac{c_i}{h_i}-\frac{c_ic_j}{h_{ij}}
\,\middle|\,X,Y\right]=Y_i(1-Y_j).
$$

This is one direction of the binary pairwise decomposition in [Kurennoy et al. (2022, §3)](https://doi.org/10.1145/3539813.3545119). It corrects the coefficient of a fixed comparison function. Dividing by positive-negative pair counts derived from clicks or rebuilding ideal gain from clicks requires a separate assessment of random-denominator bias.

**Two easily missed conditions.** Suppose both items are relevant, each is examined with probability $1/2$, and they are always examined together or neither is examined. Then $h_{ij}=1/2$ and the expression is zero every time. Substituting $h_i h_j=1/4$ gives $2-4=-2$ on joint examination and expectation $-1$. Conversely, with independent examination, $h_{ij}=1/4$ and the $-2$ on joint examination is correct because $+2$ when only $i$ is examined offsets it. Discarding all pairs with two clicks or truncating negative coefficients to zero can change the objective. Standard rankers accepting nonnegative query weights generally cannot express this pairwise correction directly. Check gradients, curvature, and regularization before implementation. A term with a negative coefficient can lose convexity.

On a page that can display only one item, $h_{ij}=0$ for every distinct pair. Individual clicks cannot identify joint responses on the same request without additional assumptions. For additive expected gain, the item estimator in §3.2 remains an option. To distinguish positive-negative combinations on a single request, obtain joint judgments or introduce separately testable dependence assumptions. Pairing clicks from different users or times changes the question.

### 3.6 Does negative sampling save computation or change training priorities?

Define the negative pool first. Sampling judged irrelevant items by score differs from treating unjudged items as negatives. The latter risks labeling relevant discoveries by a new model as hard negatives. Check relevance rates separately among high-scoring unjudged items and a random sample of unjudged items. Then choose whether to add judgments, retain unknown status, or change supervision. Sampling weights recover contributions within a specified pool. They cannot repair incorrect labels.

Fix one positive and its $N$ judged negatives. Let $g_j$ be the gradient from pairing the positive with negative $j$. The target is $N^{-1}\sum_jg_j$. Draw $m$ independent samples $J_1,\ldots,J_m$ with replacement from probabilities $p_j>0$. The estimator

$$
\widehat g=\frac1m\sum_{t=1}^{m}\frac{g_{J_t}}{Np_{J_t}}
$$

is unbiased for fixed parameters and sampling distribution at this step. Preserve repeated draws. When current scores define the sampling distribution, treat the sampling weights as constants during differentiation to avoid introducing their parameter derivatives into the original objective. If keeping only unique draws, correct each retained item by its probability of appearing at least once, $1-(1-p_j)^m$, then divide the estimated total by $N$. Without replacement, use the inclusion probabilities for that design. Also restore upstream contributions when sampling positives or queries. In particular, set the target query weights $a_q$ before constructing pairs. Dropping queries with no clicks and averaging the rest equally favors contexts with greater opportunities for clicks in the denominator. Use this aggregation only for a prespecified evaluation on those contexts or when omitted terms introduce only a constant factor already accounted for.

**Check the sampler with gradients.** For unit-slope logistic pair loss $\log(1+e^{-d})$, take positive-negative gaps $d$ of $\log3,-\log3$. Negative gradients on the positive score are $1/4,3/4$, with target mean $1/2$. Sampling one negative with probabilities $1/4,3/4$ gives uncorrected expectation $5/8$. Multiplying by $1/(2p_j)$ gives $1/2$ for either draw. Only the gradient component checked here has zero variance. For deduplication after two independent draws, verify inclusion probabilities $7/16,15/16$.

To **deliberately emphasize high-scoring negatives**, retain the reweighting and state the new objective. [Shi et al. (2023, §3)](https://doi.org/10.1145/3543507.3583223) analyze how hard negative selection under Bayesian personalized ranking loss relates to partial area under the receiver operating characteristic curve over a restricted false positive rate range. This does not establish optimization of NDCG at a specified cutoff for arbitrary hard sampling. To recover the full-pool average gradient, mix hard sampling with a fraction $\delta>0$ of uniform draws. Then $p_j\ge\delta/N$ and the correction per draw is at most $1/\delta$. Selecting only the hardest current items makes all other inclusion probabilities zero. For listwise loss, also check whether truncation changes ranks, discounts, or normalization denominators. Taking the reciprocal or logarithm of an unbiased estimate of a denominator sum generally introduces bias.

**Restore the original candidate count for acceptance.** With one positive, $N$ negatives, and no ties, let the full-list positive rank be $r$. Keep the positive and sample $m$ negatives uniformly without replacement. The probability of a first-place hit is

$$
\frac{\binom{N-r+1}{m}}{\binom Nm},
$$

The numerator is zero when fewer than $m$ eligible negatives remain below the positive. Two equally weighted queries have three negatives each. Positive ranks are $(1,4)$ for A and $(2,2)$ for B. Full-list Hit@1 values are $1/2,0$. Sampling just one negative changes expected values to $1/2,2/3$ and reverses the comparison. Repeating that sampling design estimates the changed metric more precisely. See [Krichene and Rendle (2020)](https://doi.org/10.1145/3394486.3403226). If exhaustive evaluation is too expensive, prefer sampling queries with known probabilities, keeping all candidates and original judgment rules for sampled queries, and aggregating according to the query sampling design. State what remains estimable if judgments are still missing.
