# Define competition and choose a ranking loss

Chapter IX · **§1–2** · [§3](observation.md) · [§4–5](fit.md) · [§6–7](../outputs/supervision.md) · [§8](../outputs/sharing.md) · [§9–10](../outputs/dependence.md) · [§11–12](../outputs/constraints.md)

Check which candidates compete. Use §1.3 to bound what reordering can recover before considering changes to retrieval. With a fixed pool choose the training signal in §2. A missing positive affects evaluation even if the query supplies no training pair.

[1. How much can a query's score improve?](#1-how-much-can-a-querys-score-improve) · [2. Choose a pointwise, pairwise, or listwise objective](#2-choose-a-pointwise-pairwise-or-listwise-objective)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. LightGBM 4.6.0, CatBoost 1.2.8 and XGBoost 3.4.0 comparisons concern particular source operations.

Normalized discounted cumulative gain (NDCG).

**Identify the items involved in a single decision, then determine which comparisons each observation supports.** Consider a sparse table with one row per request and one column per item. To select three items from a row, you need to know which items competed. To estimate event probabilities by column, you need to know which blanks represent confirmed negatives. Filling blanks with zeros can change candidate order, the weight each request receives in training, and the meaning of the probability for each column.

Additional information can help in either setting. A higher aggregate score can also conceal worse decisions for a subset of cases.

## 1. How much can a query's score improve?

### 1.1 Establish which items compete

A query $q$ is one decision that requires an ordered result. It may represent a search, a comparison of possible identities for an object, or all eligible applications in one resource allocation decision. The query identifier determines which candidates compete. The entity identifier governs whether history can be reused and whether validation must separate entities. Two searches by the same user generally represent two queries. Several measurements of one object may all contribute to a single identification query.

Keep the following information for each query. Index $i$ denotes a candidate with a stable identity. When that identity recurs, apply the task's rules for combining records or retaining separate opportunities.

| Quantity | Definition and timing | Use |
|---|---|---|
| $U_q$ | All candidates eligible at decision time, sometimes only partly observable | Define the scope of the ideal result and identify what remains unknown |
| $C_q\subseteq U_q$ | Candidates the ranker actually receives, with the generator version, reasons for filtering, and initial order | Distinguish absence from a low rank after inclusion |
| $s_{qi}$, $\pi_q$ | Scores available at delivery and the final order, with $\pi_q(r)$ the identity at rank $r$ | Check ties, deduplication, quotas, and final changes in order |
| $y_{qi}$ | Nonnegative relevance grade under the specified window, criteria, and evidence | Use for supervision only when judged. Record whether and when a judgment was possible |
| $K$, $a_q$ | Evaluation cutoff and nonnegative query weight, with $\sum_q a_q>0$ | Define each decision's contribution. Equal weight per request usually differs from equal weight per user |

Start with three integrity checks. Trace additions and removals by candidate identity across each join, filter, and reranking step. Anchor evaluation to the request table so requests with no candidates remain visible. Split validation data by whole queries, then enforce entity, time, and label maturity requirements. Even if the model trains row by row, predicting the remaining rows from a known part of the same query cannot establish performance on new queries.

> **Review example. Several spectra for one molecule**
>
> The [Critical Assessment of Small Molecule Identification (CASMI) 2016 category 2 and 3 challenges](https://www.casmi-contest.org/2016/challenges-cat2%2B3.shtml) provide 208 peak lists from 188 substances, with candidates for each challenge. The two counts differ. Establish the scoring unit before adopting an evaluation rule. If acceptance depends on a list of candidate structures for each molecule, several spectra for one molecule supply evidence for a single decision. Define when structures count as the same identity. Combine evidence across spectra under a declared rule to obtain one score per structure. For each molecule, check whether the correct identity entered the candidate set and reached the top $K$. Scoring spectra separately gives more weight to molecules with more measurements. If the task guarantees inclusion of the correct identity, examine order and ties separately. When moving to open candidate generation, include molecules missed by retrieval again.

### 1.2 Use the evaluation function to identify consequential swaps

With one correct identity and a decision that depends only on reaching the top $K$, consider hit rate. If utility depends on the position of the first relevant item, use its reciprocal rank and assign zero to a miss. With multiple grades of relevance and greater value at earlier positions, consider discounted cumulative gain (DCG) and its normalized form, NDCG. [Järvelin and Kekäläinen (2002)](https://doi.org/10.1145/582415.582418) discuss graded gain and position discounts. Specify the actual functions separately. This chapter uses

$$
G(y)=2^y-1,\qquad D(r)=\frac{1}{\log_2(1+r)},\qquad
D_K(r)=D(r)\mathbf 1\{1\le r\le K\}.
$$

Ranks start at 1. Write $V_q(\pi)=\sum_{r=1}^{\min(K,|\pi|)}D(r)G(y_{q,\pi(r)})$. Let $I_q(S)$ be the largest $V_q$ attainable by selecting and ordering candidates from $S$ alone. Without further constraints, sorting by decreasing gain achieves it. To see why, swap an inverted pair. If $r<t$ and the later item has greater gain by $\Delta G$, swapping adds $(D_K(r)-D_K(t))\Delta G$. Two items beyond the cutoff have no direct effect on this score when exchanged.

Choose $G$ according to the meaning of the grades. Mapping 0, 1, 2, 3 to 0, 1, 3, 7 values the increment from 2 to 3 at four times the increment from 0 to 1. If judgments establish only an order, check sensitivity to plausible gain mappings. When net benefits add and responses by position are available, it is often clearer to compare expected utility directly. Dividing by each query's ideal gain changes the aim from maximizing total gain to measuring relative attainment per query.

**Specify separate rules for ties and queries with no positives.** Break ties by stable identity, prior order, or randomization. Under uniform random tie breaking, a block spanning ranks $l,\ldots,h$ has expected contribution equal to its mean gain times $\sum_{r=l}^hD_K(r)$. Even when the cutoff crosses a block, compute the mean over the whole block. See [McSherry and Najork (2008)](https://www.microsoft.com/en-us/research/publication/computing-information-retrieval-performance-measures-efficiently-in-the-presence-of-tied-scores/). If the service uses a fixed identity order, reproduce it for acceptance and report the random-tie expectation separately to assess sensitivity.

When $I_q(U_q)=0$, normalization gives $0/0$. Evaluate ordering on queries with relevant items and report their share separately, or include queries without relevant items under a declared scoring convention. If an empty list is allowed, assess correct abstentions on queries with no relevant items and missed answers on queries with relevant items separately. **Positive items in the universe but zero gain throughout the supplied set** indicate missing candidates. Keep these queries in the evaluation. Missing judgments alone do not establish zero gain.

**Reported check of metrics with the same name.** The [DCG computation](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/metrics/_ranking.py#L1535-L1549) in scikit-learn 1.7.1 uses the supplied true values directly as gains and averages ties by default. Its [normalization](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/metrics/_ranking.py#L1777-L1784) assigns zero to rows with zero ideal gain. The call `ndcg_score([gain], [score], k=1)` gave the following results.

| Supplied gains | Scores | Observed value | Explanation |
|---|---|---:|---|
| $(2,1)$ | $(1,1)$ | 0.750000 | Mean gain at rank one is $1.5$, with ideal gain 2 |
| $(3,1)$ | $(1,1)$ | 0.666667 | The same grades first underwent the exponential gain transform |
| $(3,1)$ | $(0,1)$ | 0.333333 | The second item ranks first outright |
| $(0,0)$ | $(1,0)$ | 0 | The ideal gain is zero, so the library convention applies |

Use `ignore_ties=True` to skip tie handling when scores are known to be distinct. It does not implement a project-specific identity rule. Another common error is padding variable-length queries with zeros. A padding score of 0 can outrank a real candidate with a negative score. Remove padding per query or use an evaluator that masks it completely. Check the first $K$ identities in every group.

### 1.3 Separate missing candidates from recoverable ranking loss

Match the candidate set to the score. For the ranker alone, use the list it received and score its output before any fallback. For the delivered result, include eligible additions from backups and replacements under the actual routing rules. Check that the delivered list was feasible for that set. Report the original coverage separately. A fallback hit on an item absent at the ranking stage can otherwise make the estimated ordering loss negative.

Suppose grades are known and candidate utility stays fixed as the set changes. Let $Z_q=I_q(U_q)>0$. Define

$$
A_q=\frac{I_q(C_q)}{Z_q},\qquad
R_q=\frac{V_q(\pi_q)}{Z_q},\qquad
1-R_q=\underbrace{1-A_q}_{\text{missing candidates}}+
       \underbrace{A_q-R_q}_{\text{recoverable ranking loss}}.
$$

If regulations, inventory, quotas, or deduplication restrict choices, optimize within both sets under **the same feasibility rules**. Both terms are nonnegative if every feasible decision on the supplied set remains feasible on the full set and the observed order is feasible. Check this nesting when adding candidates changes group quotas or the definition of utility. When only an upper bound is available, report the gap between it and a feasible solution and retain the uncertainty.

Use the same weights $a_q$ for all averages. If the gap to the target exceeds $\overline A-\overline R$, no reranking of the fixed candidates can meet the requirement. Use `ml-design-approach` to reconsider candidate generation or eligible information within the mandatory rules.

When the ceiling permits the target, compare the two sources of loss before assigning effort. If the available features distinguish misordered items and correcting their order could meet the target, test the ranker on fixed lists first. When valuable items are often absent, measure the additional gain from broader retrieval on the same requests, including scoring time and displacement of existing items (§5). Use `ml-design-approach` to compare the complete procedures if the source of candidates or the division of work changes. The two gaps bound opportunities under the stated assumptions. Neither predicts the gain from an actual change.

Within-set NDCG is $B_q=V_q(\pi_q)/I_q(C_q)$. Where its denominator is positive, $R_q=A_qB_q$. A perfect within-set score can coexist with poor recall. Multiply within each query before aggregating because $\overline{AB}$ generally differs from $\overline A\,\overline B$. For a supplied set with zero ideal gain, use the original denominator directly to obtain $R_q=0$. With one correct identity and $K\ge1$, a simpler check applies.

$$
P(\text{top-}K\text{ hit})=P(\text{inclusion})\,
P(\text{top-}K\text{ hit}\mid\text{inclusion}).
$$

With zero inclusion probability, the conditional probability is undefined and the end-to-end hit rate is still zero. Count empty queries, queries with only incorrect candidates, and training queries without usable supervision separately. If only displayed items received judgments, the best observed result on those items cannot stand in for $Z_q$. Bound the answer over permissible grades for unjudged items or obtain additional judgments under a known sampling design.

**Retrieval order can limit the final decision.** In [Chapter VII §4.1](../neighbors/estimate.md#41-specify-where-each-weight-enters), the third record by distance has the highest weight after accounting for age. If it is the only relevant item, the best attainable first-place hit changes from 0 to 1 when retrieval expands from two records to three. Reordering the original two cannot recover the missing item.

### 1.4 When to decide on the entire list

Try sorting by fixed scores when an item's incremental gain is independent of earlier selections and all positions prefer the same ordering. For a fixed request, suppose expected gain at position $r$ is $D(r)v_i$, where $v_i$ is independent of which other items are chosen. The swap argument applies to expectations directly, even with dependent item outcomes. If two items satisfy the same need, the second may add little. Give the decision rule the items already chosen, the remaining slots, and the constraints. Evaluate the final list.

[Covington et al. (2016) on YouTube recommendations](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/) describe separate stages for candidate generation and ranking, each with its own inputs and computing budget. [Airbnb's work on search diversity](https://airbnb.tech/ai-ml/learning-to-rank-diversely/) considers similarity to listings already ranked when evaluating later listings. The first design illustrates why to keep candidates from each stage. The second shows how the prefix changes candidate value. Both lessons apply to conventional models. If historical logs contain item clicks alone, without lists, positions, or substitution information, independent item scores cannot establish the net benefit of changing an entire page.

## 2. Choose a pointwise, pairwise, or listwise objective

### 2.1 Work back from the decision to the training signal

| Supervision and required output | Objective to try first | When to reconsider |
|---|---|---|
| Eligible absolute gains or event labels per item, with comparisons across requests | Regress conditional expected gain pointwise or estimate event probabilities with a proper loss | If absolute estimates are adequate but key positions are misordered, inspect position costs, features, and within-group comparisons |
| Reliable preferences within a query | Pairwise logistic loss with comparison weights fixed per group | If easy comparisons consume much of the budget, try sampling, position weights, or a truncated objective |
| One observed choice from a set or complete graded judgments | Fit the choice distribution on a declared set or construct a listwise loss from target gains | If outside choices, no choice, or missing candidates occur frequently, represent those states or revise supervision |
| Different costs for different errors near the top | Compare a simple baseline with updates weighted by the change in the ranking metric on the same queries | If an offline gain depends on ties, the convention for no positives, or a candidate change, check evaluation and candidate supply first |

Hold $U_q,C_q,K$, query weights, judgment sources, and final list rules fixed for comparison. Training can use more candidates than the live system if you specify which competitors enter the loss. A model trained on pairs can score items individually. A listwise objective does not necessarily allow feature interactions between candidates. **How the loss connects candidates and which inputs scoring requires are separate choices.**

**Reference sets for within-group features.** The difference from the lowest current price, the standardized initial score within a group, and the within-group percentile rank all depend on other candidates. [Microsoft LETOR 4.0, QueryLevelNorm](https://www.microsoft.com/en-us/research/project/letor-learning-rank-information-retrieval/letor-4-0/) explicitly defines a query-normalized representation. Record the statistic, the candidate identities used, when filtering and truncation occur, and the rules for ties, missing values, and singletons. Computing statistics on $U_q$ in training and on $C_q$ after truncation or removal of invalid items at serving changes the inputs even with the same model file. Also check whether negative sampling precedes or follows computation of these statistics.

If $s_i=\beta(x_i-\bar x_C)+g_i$ and $g_i$ is independent of the set, changing the group mean shifts all existing candidates equally. Their order stays fixed, but decisions at an absolute threshold may change. Dividing by the group standard deviation as well changes the relative influence of $x_i$ and $g_i$. In a tree, even a common shift can move only some candidates across a split. Cache static fields and components that genuinely separate. To reuse final scores, establish independence from the set or include the relevant statistics and versions in the cache key. If only the relative order of existing items matters, a separate proof of order invariance may suffice. Section 5.4 gives a direct comparison.

### 2.2 Which pointwise estimate gives the desired order?

Let $X_q$ denote all information about the group available at prediction time. With fixed candidates and position discounts, sorting by decreasing $\mathbb E[G(Y_{qi})\mid X_q]$ maximizes expected DCG. Pointwise squared loss can estimate this quantity directly. If a scorer sees only features local to one candidate, its representation may not recover this conditional expectation.

For NDCG, ideal gain $Z_q$ also depends on relevance grades that are still unknown. For the derivation, set both the score and the ratio below to zero for queries with $Z_q=0$. If the score instead takes a common constant on such queries, add that constant times their conditional probability to the right side. For any given order,

$$
\mathbb E[R_q(\pi)\mid X_q]
=\sum_{r\le K}D(r)
\mathbb E\!\left[\left.\frac{G(Y_{q,\pi(r)})}{Z_q}\right| X_q\right]
$$

Sum only to the actual end of the list. The swap argument again shows that **expected normalized gain** determines the optimal order. See [Ravikumar, Tewari, and Yang (2011, Lemma 4)](https://proceedings.mlr.press/v15/ravikumar11a.html). With complete group judgments, fit $G/Z_q$ pointwise. The judgments supply the denominator during training. Exclude it from prediction inputs. With partial click observations alone, the maximum observed click gain cannot establish the true ideal value.

**Minimal counterexample.** For the same visible features, two candidates have gains $(7,0)$ with probability 0.4 and $(0,1)$ with probability 0.6. Select one item. Pointwise expected gains $(2.8,0.6)$ favor the first. Expected normalized gains $(0.4,0.6)$ favor the second. Both fits can meet their respective population objectives exactly. If the task requires monetary estimates and relative ranks, verify each output separately.

### 2.3 How much weight does a candidate receive under pairwise loss?

Within one query, define $\mathcal P_q=\{(i,j):y_{qi}>y_{qj}\}$ over pairs with judgments for both items. Let $d_{ij}=s_{qi}-s_{qj}$ and $\sigma(z)=(1+e^{-z})^{-1}$. With strict preferences and unit slope, the [RankNet loss (Burges et al., 2005)](https://doi.org/10.1145/1102351.1102363) gives

$$
\ell_{ij}=\log(1+e^{-d_{ij}}),\quad
\partial_{s_i}\ell_{ij}=-\sigma(-d_{ij}),\quad
\partial_{s_j}\ell_{ij}=+\sigma(-d_{ij}).
$$

Use the numerically stable `logaddexp(0,-d)` during training. Order alone suffices when preference strength is unknown. If a tie means genuine indifference, a win probability target of $1/2$ gives derivative $\sigma(d_{ij})-1/2$ with respect to $s_i$, encouraging smaller gaps. If grades merely group items into broad bins, dropping equal-grade pairs leaves their scores free to differ. Breaking label ties by row number introduces extra supervision.

Take effective pair weights $b_{qij}\ge0$ and $B_q^{\rm pair}=\sum_{\mathcal P_q}b_{qij}$. To give each informative query weight $a_q$, average its pair losses with weights, then average over queries using the sum of eligible query weights as denominator. For any candidate $i$, the within-group average has derivative

$$
g_{qi}=\frac{
 \sum_{j:(j,i)\in\mathcal P_q}b_{qji}\sigma(-d_{ji})
-\sum_{j:(i,j)\in\mathcal P_q}b_{qij}\sigma(-d_{ij})
}{B_q^{\rm pair}} .
$$

Each pair contributes equal and opposite terms, so $\sum_i g_{qi}=0$. This is a necessary check for grouping and omitted comparisons, though incorrect groups can pass it. Applying asymmetric row weights separately to the endpoints afterward can break the zero sum. Check each pair before assuming equivalence to weighting the entire pair.

**Arithmetic check with two unequal query sizes.** Labels are $(1,0)$ and $(1,0,0,0)$. Initial raw scores are all 0 and binary probabilities are $1/2$. Skip equal grades. Count each unordered pair of different grades once, oriented toward the preferred item. With $n_c$ items of grade $c$, the count is $(n^2-\sum_c n_c^2)/2$.

| Normalization | Shares of the two queries | Initial derivatives for their positive items |
|---|---|---|
| Binary log loss, equal weights for six rows | $1/3,\ 2/3$ | $-1/12,\ -1/12$, with separate derivatives for the negatives |
| Pairwise logistic loss, equal weights for four pairs | $1/4,\ 3/4$ | $-1/8,\ -3/8$ |
| Average pairs within query, then weight queries equally | $1/2,\ 1/2$ | $-1/4,\ -1/4$ |
| Average pairs within query, then apply query weights $(1,3)$ | $1/4,\ 3/4$ | $-1/8,\ -3/8$ |

The second and fourth rows agree here for different reasons. Add two negatives to the second query. Equal weighting over all pairs now gives shares $1/6,5/6$, while the specified query weights retain $1/4,3/4$. Sampling one pair per query gives counts $(1,1)$. Uniform sampling within groups makes each sample mean an estimate of the group mean. To recover a global average over pairs, combine those means using the original eligible pair counts. Section 3 covers nonuniform sampling.

Avoid dividing by zero for queries with equal grades, a single candidate, or no eligible pairs after filtering. Excluding these queries and renormalizing can change the relative strength of regularization compared with keeping them in the denominator at constant zero loss. Apply the agreed evaluation rule even to queries that supply no gradient for score differences.

### 2.4 What does list normalization preserve or discard?

Let $S_q$ be the competitors for this loss. For a nonnegative target vector $t$, set $T=\sum_{i\in S_q}t_i$ and define

$$
p_i=\frac{e^{s_i}}{\sum_{j\in S_q}e^{s_j}},\qquad
L_q=-\sum_i t_i\log p_i,\qquad
\nabla_s L_q=T p-t .
$$

Use a stable `logsumexp` implementation. The gradient for candidate $i$ depends on the group denominator. Removing just one negative can change every other gradient. In distributed training, splitting a group between workers, computing separate softmax values, and averaging gradients rarely reproduces the update for the entire query. Keep groups intact or correctly aggregate group maxima, exponential sums, and target totals.

| Target construction | What it learns | No positives or identical grades |
|---|---|---|
| One-hot vector for a single mutually exclusive choice | Distribution conditional on the choice set and on a choice of this kind occurring | If no choice is an outcome, include an outside option or model whether a choice occurs separately |
| [ListNet (Cao et al., 2007)](https://doi.org/10.1145/1273496.1273513) top-one distribution $t_i\propto\exp(y_i)$, summing to 1 | Approximation to the grade-induced distribution of the first position | Equal grades give a uniform target. Unequal predicted probabilities still produce a gradient |
| $t_i=G(y_i)/\sum_j G(y_j)$ | Unit target mass per query with positive gain | Define a separate rule for zero total gain |
| $t_i=G(y_i)/Z_q$ | Item targets with ideal discounted gain as the common denominator | Set the entire loss to zero when $Z_q=0$ if appropriate. Generally $T\ne1$ |

The last row has a useful justification. For the same visible information and a fixed set, an unrestricted probability vector minimizes conditional expected cross-entropy at $p_i^*=\mathbb E[t_i\mid X_q]/\mathbb E[T\mid X_q]$ when the denominator is positive. If an item's expected target is zero, finite softmax scores can only approach that boundary. This construction preserves the order required in §2.2. For $T>0$, dividing again by $T$ within each query gives the preceding row instead. The argument assumes unrestricted functions, complete targets, and a given set. A restricted linear representation, regularization strength, or training on truncated subsets can affect the result.

For a reliable complete permutation $\pi$, [ListMLE (Xia et al., 2008)](https://icml.cc/Conferences/2008/papers/167.pdf) models the probability of choosing the next item from those remaining at each step. For length $m$, the negative log likelihood is

$$
\sum_{r=1}^{m-1}\left[\log\sum_{t=r}^m\exp(s_{\pi(t)})-s_{\pi(r)}\right].
$$

If only a prefix is observed but all options are known, retain the observed steps and the actual remaining set at each step. For tied groups, sum probabilities over compatible permutations or use an objective that leaves within-group order unspecified. Randomizing ties and averaging negative log likelihoods differs from taking the negative log of the sum of compatible permutation probabilities. Averaging the losses penalizes unequal probabilities within tied groups as well. Repeated shuffling preserves this distinction.

### 2.5 Incorporate position discounts in training

When errors near the top are costly, weight pairwise gradients by the impact of a swap on the evaluation metric. Given current ranks $r_i,r_j$,

$$
|\Delta\mathrm{NDCG}_{ij}@K|=
\frac{|G(y_i)-G(y_j)|\,|D_K(r_i)-D_K(r_j)|}{Z_q}.
$$

For labels $(2,1,0)$, current candidate order $(2,3,1)$, and $K=2$, the ideal value is $3+1/\log_2 3$. Swapping candidate 1 with 2 changes the score by $2/Z_q$ in absolute value. Swapping 1 with 3 changes it by $3D(2)/Z_q$. Even equal score gaps would give different update strengths. Enumerating only pairs with **both endpoints in the top two** leaves candidate 1 without direct comparisons and misses both important swaps.

[Burges (2010)](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/) describes the progression from pairwise derivatives to LambdaRank and LambdaMART. A discrete rank metric is constant on an open region of fixed order. Multiplying by swap impact produces an update direction for changing that order. It is not an ordinary derivative of discrete NDCG. Implementations also differ in pair construction, discounts beyond the cutoff, score-gap factors, normalization, and second-order approximations. Section 4 reconstructs these differences.

### 2.6 Which scores support comparisons across queries?

Adding $c_q$ to all query scores, including outside options, preserves within-group differences, softmax probabilities, sequential choice likelihood, and order. Holding a no-choice score fixed while shifting only candidates changes choice probabilities. When only some pairs are used, treat candidates as vertices and realized comparisons as edges. Each connected component can shift as a unit. For positive fixed edge weights and finite scores, the unnormalized weighted sum of logistic pair losses has the following Hessian quadratic form in unrestricted scores.

$$
v^\top H v=\sum_{(i,j)\in\mathcal P_q}
 b_{qij}\sigma(d_{ij})\sigma(-d_{ij})(v_i-v_j)^2 .
$$

Its null space consists exactly of vectors constant on each component. Connectivity removes additional freedom to shift scores. It cannot ensure a finite minimum, since complete separation may still let gaps grow without bound. Shared parameters, penalties, or a fixed intercept can select a numerical solution without adding supervision about absolute levels. Positive rescaling usually changes the loss, so distinguish invariance of the order from invariance of the objective.

Consider a second-order factorization machine with query fields $u_q$ and candidate fields $v_{qi}$. Write

$$
s_{qi}=b+f(u_q)+g(v_{qi})+u_q^\top W v_{qi}.
$$

Here $f,g$ include the main effects and internal interactions of each set of fields, and $W$ represents interactions between them. Subtracting scores removes the intercept and the query-only term, leaving $g(v_{qi})-g(v_{qj})+u_q^\top W(v_{qi}-v_{qj})$. Removing query main effects may be harmless. Removing their interactions too can eliminate personalization. Normalizing each entire candidate row can make even query fields depend on the candidate. Check which encoded values are actually constant. [Chapter VIII §3](../specialized/factors.md#3-can-rare-combinations-borrow-information-from-others) discusses low-rank interactions and normalization.

**Worked check.** Two queries have scores $(2,1)$ and $(1,0)$. Add 2 to the second group. Both first items retain within-group probability $1/(1+e^{-1})\approx0.73106$, yet the global maximum moves from the first query to the second. If only one action is allowed globally or a common monetary threshold applies, estimate comparable gains using common events, time windows, exposure conditions, and costs. When at most one choice occurs and $p_i$ is conditional on a choice occurring, multiply by the probability of any choice to recover the unconditional probability. Changing candidates changes the conditioning set. When several events can occur together, forcing probabilities to sum to 1 is usually inappropriate.

[Yan et al. (2022)](https://research.google/pubs/scale-calibration-of-deep-ranking-models/) discuss calibrating the scale of ranking scores. Fit a separate pointwise model to absolute labels or add pointwise supervision to the same scores. Check within-query ordering, calibration by group, and the benefit of actions across requests on eligible requests excluded from fitting. If the raw score cannot distinguish requests with different base rates, no common calibration function of that scalar alone can recover the lost information. Add available context or restrict use to within-group comparisons.

### 2.7 Align events and units before combining prediction targets

Define the action, attribution rules, and observation window. Convert predictions to **expected benefit or cost per action**. Include position among the conditioning variables for comparisons across positions. Take one impression as the unit. Suppose a purchase requires a click and a return requires a purchase. Suppressing common conditions, let $p_c$ be the click probability given an impression, $p_o$ the purchase probability given a click, and $p_r$ the return probability given a purchase. Let $v$ be incremental value per click, $m$ contribution per purchase before returns, and $d$ the incremental loss per return. With fixed values and each event counted once,

$$
V=v p_c + p_c p_o(m-dp_r).
$$

This uses the chain rule for probabilities and permits dependent events. If the service already provides purchase probability per impression, substitute it for $p_c p_o$. Multiplying by click probability again would undercount. If $m$ already nets out expected returns, avoid subtracting them twice. For varying amounts, use the conditional mean under the corresponding event. Represent any other purchase paths or estimate gain after an impression directly. [Ma et al. (2018)](https://doi.org/10.1145/3209978.3210104) decompose clicks and conversions, clarifying the denominators. [Zhao et al. (2019) on multitask ranking at YouTube](https://research.google/pubs/recommending-what-video-to-watch-next-a-multitask-ranking-system/) illustrate how several predictions inform a single ranking decision. The project's action objective still determines the value weights.

**Arithmetic check.** Let $v=0,m=100,d=120$. Two items have $(p_c,p_o,p_r)$ of $(0.5,0.2,0.2)$ and $(0.3,0.3,0.1)$. Purchase probabilities per impression are 0.10 and 0.09, yet expected net contributions are 7.60 and 7.92. Rank the second item first. Compare realized net amounts per impression, calibration of each component, and final order. Checking return probabilities on purchases alone covers only one part of the decision. Inference about the benefit of actual reranking still requires the exposure and position conditions in §3. Section 6.2 identifies actions that also need joint information.

**Check two invariances when adding raw ranking scores.** In $V_i+\alpha s_i$, a common score shift preserves within-group order if $\alpha$ is common within that group. Order alone cannot establish a monetary value per score unit. With the net contributions above, $s=(1,0)$, and $\alpha=0.2$, the second item leads. Doubling $s$ preserves its own order but switches the combined decision to the first item. If coefficients vary by item, as when multiplying raw scores by item prices, even a common shift may reverse the result. To supplement a gain model, use out-of-fold scores, predictions made for observations excluded from the corresponding fit, as inputs and reestimate gain on eligible absolute outcomes. Alternatively, use independent validation to select a combination rule with explicit constraints. Compare gain alone, rank score alone, and the combination. Increasing a loss weight alone cannot guarantee a hard limit on an outcome.
