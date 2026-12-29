# Limit combinations and test interactions

Chapter V · [§§1–2](pairs.md) · §§3–4 · [§§5–6](support.md) · [§7](order.md) · [§8](reference.md) · [Sources](reference.md#references)

## 3. Limit candidate generation and plan the first comparisons

### 3.1 Estimate scale and trace dependencies before generating candidates

List permissible pairs of roles. Specify the allowed operations and maximum order for each type of pair. Compute signed differences in the direction defined by the application. For interchangeable roles, list each distinct pair once and exclude self-pairs where required. Count squared terms separately from products of distinct columns. When comparing one entity across times, first establish its role at each time.

| Generation rule | Maximum number of candidates or output width | Further questions |
|---|---:|---|
| Select two of $p$ columns and compute one symmetric quantity per pair | $p(p-1)/2$ | Do any pairs combine mutually exclusive roles? Do equivalent columns already exist? |
| Allow all pairs across groups of $p$ and $q$ members | $pq$ | Which pairs are admissible in practice? Which require restrictions by identifier, topology, or time? |
| Retain $r$ scalars for each of $m$ confirmed pairs | $mr$ | Do states, direction, and exceptions need additional columns? |
| Give each pair of categories from two single-selection fields with $I$ and $J$ categories its own column | $IJ$ | How many positions are active per row, how many combinations have been seen, and how many positions are reserved? |
| Combine $u_k$ and $v_k$ distinct members on the two sides of a row | At most $u_kv_k$ pairs in that row | Are all pairs permitted? How are repeated members weighted? What is the largest expansion for one request? |

With 10,000 numerical inputs there are 49,995,000 second-order products of distinct columns. Expanding all products over one million rows at 4 bytes per entry requires 199,980,000,000,000 bytes, about 200 terabytes, for the new dense values alone. Batching reduces peak storage but leaves all these candidates to process. Eliminate unjustified pairings and operations first.

Estimate costs separately for retrieval, lookup and matching, computation and temporary storage, the delivered layout, model parameters, and updates and maintenance. Identify which costs each change would affect. If a margin and a ratio share a specification, removing the ratio still leaves the specification to retrieve. A sparse encoding can reduce stored entries per row while requiring a large parameter table. For requests with several members, check average cost, requests with the most members, and cases in which several sources arrive late together.

### 3.2 Decide whether to construct a relationship explicitly from the model's operations

Identify where the current model struggles to use the relationship. It may lack the necessary expressive capacity, require too many splits, or struggle to learn the relationship from the available examples. These explanations call for different comparisons.

| Actual operation | Relationship to supply explicitly | Initial check |
|---|---|---|
| Linear scoring | Products, piecewise slopes, or adjustments for specified pairs | Whether the new column expands the set of possible scores or changes penalties or constraints |
| Fit a curve to each column separately and add the results | Combine inputs before fitting a curve, or add selected bivariate functions | Compare against sufficiently flexible individual curves to distinguish curvature from joint variation |
| Tree splits at thresholds on individual columns | Directed differences, valid ratios, or continuous safety margins | Oblique boundaries, separability after binning, support in leaves, and regions without coverage |
| Distances, nearest neighbors, and kernels | Relative scales, shared patterns, and directions of difference | Whether added coordinates give extra weight to directions already represented, and how neighbor order changes |
| Feedforward networks, factorization models, and cross networks | Key formulas, known compatibility terms, or stable relationships among attributes | Learning difficulty, accuracy, cold-start behavior, and inference cost under the same information and budget |
| Models that already generate combinations or target statistics internally | Role correspondences, constraints, or references inaccessible to the model | Actual combinations generated, eligible fitting data, and handling of new categories to avoid duplicating information |

Two examples illustrate how to check the distinction.

- **Expressive capacity.** Adding $a-b$ to an unconstrained linear score that already includes $a,b$ leaves the set of possible scores unchanged. If the model can fit a nonlinear function to each column separately, adding $a-b$ lets it fit a curve directly to the difference. For a tree with single-column splits, the boundary $a-b>c$ is oblique in the original coordinates. With the difference supplied, one threshold split suffices.
- **Model preferences.** Extending $(a,b)$ to $(a,b,a-b)$ adds $(\Delta a-\Delta b)^2$ to the squared Euclidean distance between two records. Equal changes in the same direction contribute nothing extra. Opposite changes receive more weight. A derived quantity recoverable from the original inputs can still change the model's judgment.

A model capable of representing a function may fail to select it during training. If learning appears difficult, check first whether the candidate model can learn the proposed relationship in regions supported by data. Then decide whether to add a column, revise fitting constraints, or obtain more data. Small synthetic examples serve only to check expected behavior.

### 3.3 Separate gains from new data and explicit computation from losses due to replacement

Let $X$ denote the original values and states currently available, $R$ the proposed references or attributes, and $H$ the candidate derived quantities. Identify which finding would change the engineering decision and make the corresponding comparison. Skip steps involving $R$ when no new source is proposed.

| Question | Designs to compare | Conditions to align and effects to report separately |
|---|---|---|
| Do the new data help? | $X$ versus $(X,R)$ | Align input cutoffs and permissions. Account for missing inputs and retrieval costs |
| Does explicit computation help? | $(X,R)$ versus $(X,R,H)$ | Give both designs access to the same underlying data and availability states. Compare learning difficulty and cost |
| Can original values be removed? | $(X,R,H)$ versus a design retaining only the necessary original values, references, and $H$ | At equal derived values, check levels, directions, identities, and cases with one side missing |
| Should a known relationship be fixed? | A learnable relationship of the same kind versus a constrained design | Report loss and constraint violations separately within the domain, at its boundaries, and outside it |

If a derived quantity also introduces a state such as “reviewed” or “specification available” for the first time, include the same eligible state in the comparison design. If the reference cannot be supplied directly and only a combined result is accessible, interpret the comparison as measuring the joint effect of access to the data and the computation.

Hold the target, roster of required outputs, data splits, and evaluation scale fixed. Use comparable budgets. First compare paired differences on outputs that both designs can produce and for which outcomes have matured. Then account for requests newly served, lost, served with reduced inputs, or referred elsewhere in each actual design. Report overall results for the target task. An improvement on the common subset provides no estimate for the remaining requests. For ranking, reconstruct the complete candidate roster. If different procedures share a probability threshold or feed a single ranking, also check calibration and comparability across procedures.

### 3.4 Set criteria for screening, adoption, and stopping

Divide candidates into three groups. For relationships required by definition or procedure, verify correctness first. For relationships supported by a mechanism whose precise form remains uncertain, compare a few clearly distinct representations. For exploratory discoveries, limit the search and verify the result on data independent of selection. Check authorization, feasibility of computation, and fallback behavior for all three groups.

Repeatedly changing groups, centers, cut points, or interaction order is itself model selection. Repeat every data-dependent step within the eligible training data for that round. If outcomes or residuals guided selection of a group, the selection data cannot also provide independent evidence for it (Cawley & Talbot, 2010). See [Chapter IX, §§1–2](../fitting/scope.md#1-separate-prediction-time-information-from-fitting-data) for fitting eligibility and Chapter X, §§[1–2](../selection/search.md#1-define-the-baseline-selection-unit-and-decision-criteria), [5](../selection/compression.md#5-choose-the-representation-and-its-capacity-by-task-loss) for selecting and compressing candidate groups.

| Initial decision | Supporting evidence | Reconsider when |
|---|---|---|
| Keep the existing representation | Necessary distinctions survive, costs are acceptable, and combinations offer no consistent gain | The model, target, budget, or population served changes |
| Add combinations alongside original values | Quality or computational efficiency improves with the same data, and key subgroups and fallbacks meet requirements | Extreme inputs, new combinations, or missing inputs become much more frequent |
| Replace some original values with combinations | The loss of distinctions is acceptable, coverage across states is verified, and replacement yields a real benefit | A new mechanism makes absolute level, scale, or direction important again |
| Restrict use or defer the combination | Only some regions have support, a critical reference cannot be reconstructed, or a constraint cannot be guaranteed | Comparable observations become available, measurements improve, or the history of available versions is recovered |

Decide in advance which quality, coverage, latency, and constraint requirements are mandatory and which can be traded against one another. Training gains for a few combinations, a smaller column count, or a clear interaction plot alone cannot justify adoption.

## 4. Assess predictive interactions on the relevant scale

### 4.1 Define interaction by comparing the same change under different conditions

**An explicit combination specifies how inputs are computed. A predictive interaction concerns whether the effect of one input varies with another.** The difference $x-z$ uses two inputs and is additive. Applying a threshold to $x-z$ can make the effect of a given increase in $x$ depend on whether $z$ puts the result near the threshold. A model can also produce an interaction through branches or joint representations without receiving a product column.

Choose the output $f$ to compare. Hold other conditions fixed and specify a change in $x$ from $x_0$ to $x_1$ under two conditions $z_0,z_1$. Take both increments in the same direction and calculate their difference,

$$
C=\big[f(x_1,z_1)-f(x_0,z_1)\big]
-\big[f(x_1,z_0)-f(x_0,z_0)\big].
$$

- If $f(x,z)=a(x)+b(z)$, all comparable four-point contrasts are zero, regardless of the curvature of either function.
- If the sole additional term is $\beta xz$, then $C=\beta(x_1-x_0)(z_1-z_0)$. To compare average interaction per unit change across intervals of different widths, divide $C$ by the product of the two increments when that product is nonzero. For categories without natural spacing, report contrasts between specified categories directly.
- If changes of the same size yield contrasts of opposite signs in different regions, a single fixed product coefficient generally cannot represent the pattern. Compare piecewise relationships, curves for different conditions, or selected bivariate functions (Lou et al., 2013).

One zero contrast establishes only that those particular changes cancel. On a full rectangular domain, if every four-point contrast vanishes, fixing a reference point gives $f(x,z)=f(x,z_0)+f(x_0,z)-f(x_0,z_0)$. Forbidden pairs, missing cells, or interdependent inputs prevent direct extension of this conclusion to the whole domain. See [§5.2](support.md#52-use-connectivity-to-check-the-basis-for-additive-estimates) for discrete pairs.

Record where the four values come from. Computing four outputs from the same model tests model behavior. Estimating four conditional means from comparable observations examines a relationship supported by the data. Deciding whether an action changes real outcomes additionally requires specifying the intervention and the basis for identifying its effect. Changing an input and rescoring alone cannot answer that question.

### 4.2 Report scores, probabilities, and consequences for action separately

A nonlinear output transformation changes increments. Suppose $x$ and $z$ each take values 0 and 1, and let the predicted probability $p$ satisfy

$$
\log\frac{p}{1-p}=(x+z-2)\log 2.
$$

On the log-odds scale, changing $x$ from 0 to 1 adds $\log 2$ to the score under either condition. On the probability scale, $p_{00}=1/5$, $p_{10}=p_{01}=1/3$, and $p_{11}=1/2$. The two increments are $2/15$ and $1/6$, a difference of $1/30$. A probability difference that varies with the condition does not by itself justify adding a product term to the original score. The magnitude or sign of an existing product coefficient also cannot be read directly as the interaction on the probability scale (Norton et al., 2004).

| Quantity of interest | Comparison |
|---|---|
| Linear predictor, log odds, or log mean | Examine main effects, products, and restrictions imposed by the link function on the relevant scale |
| Event probability or conditional mean | Return each point to the scale used for delivery before taking differences. For population averages, use the same population composition and weights |
| Specified quantile | Compare the same quantile directly across conditions. For a population quantile, mix the conditional distributions with common weights and then take the quantile. Averaging group quantiles generally gives a different result |
| Expected loss and whether to act | Report risks, loss weights, thresholds, and resource limits together. Distinguish a change in risk from a change in the decision rule |
| Ranking or selection | Hold the other candidates and the number of available places in the request fixed. Examine relative scores, order, and the selected set |

The same increase in risk multiplied by different loss amounts yields different expected costs. When both amount and risk are known, combine them directly according to the operational rule. Including their relationship in a risk model requires evidence that the conditions represented by the amount also predict the risk itself.

### 4.3 Establish common support and check for curvature and changes in composition

One curve can have very different slopes at low and high values. If each of two operating conditions covers only one of those ranges, comparing slopes from two straight lines makes it difficult to distinguish operating conditions from curvature (Hainmueller et al., 2019). Even identical marginal minima and maxima across conditions can conceal joint values concentrated in a narrow band.

1. **Map the feasible region.** Exclude synthetic combinations that violate definitions, conservation laws, or operating procedures. When changing an input, identify which dependent quantities must be recomputed.
2. **Identify common support.** List local observations, independent entities or batches, effective weights, periods, and sources under each condition. For continuous quantities, use neighborhoods meaningful in the domain and check sensitivity to their width.
3. **Hold the comparison population fixed.** Where possible, compare the same entities, similar entities, or populations of the same composition. For weighted means, use the same reference composition at all four points. Report cases without overlap separately. Extreme weights cannot supply absent records.
4. **Allow sufficiently flexible individual effects.** Compare plausible nonlinear main effects before adding conditional adjustments. If individual curves change the estimated interaction substantially, check curvature, truncation, switches in measurement range, and measurement error first.
5. **Check stability across batches.** Repeat comparisons across independent entities, batches, or periods. Report the magnitude, direction, and variability of the estimated differences. Flag extrapolation risk if most predictions fall outside common support.

If observations lie only on $z=x$, then $xz$ and $x^2$ agree on every record. Repeated measurements at those points can reduce measurement noise but cannot distinguish the two explanations. For important points off the diagonal, collect observations across conditions, introduce a formula with a justified domain of application, or restrict use explicitly.

### 4.4 Check implicit restrictions when choosing main effects, reference points, and penalties

For binary operating condition $g$ and numerical input $x$, consider the score

$$
f(x,g)=\beta_0+\beta_x x+\beta_g g+\beta_{xg}xg.
$$

The slope at $g=0$ is $\beta_x$, the group difference at $x=0$ is $\beta_g$, and the difference between slopes is $\beta_{xg}$. In the absence of other relevant terms, omitting $x$ fixes the reference group's slope at zero. Omitting $g$ forces the groups to meet at $x=0$. If there are no measurements near zero, an operating point supported by observations makes interpretation easier to verify.

Let $u=x-a$ and $v=g-b$. Expanding the same score gives

$$
f=(\beta_0+a\beta_x+b\beta_g+ab\beta_{xg})
+(\beta_x+b\beta_{xg})u
+(\beta_g+a\beta_{xg})v+\beta_{xg}uv.
$$

If the intercept, both main effects, and the product remain unconstrained, shifting the origins preserves the set of possible scores. Dropping main effects or imposing hard constraints can change that set. An ordinary squared penalty of finite strength preserves the set but can change the cost of equivalent scores. With $(\beta_x,\beta_g,\beta_{xg})=(2,3,4)$ and $(a,b)=(2,1)$, the nonintercept coefficients become $(6,11,4)$. Under equal squared penalties on the three terms, the sum of squared coefficients for the same score rises from 29 to 173. Refitting can therefore change predictions (Martini et al., 2019).

Centering can change coefficient interpretations and numerical conditioning. It cannot supply unobserved combinations. If a main effect and a bivariate function can both accommodate a curve depending only on $x$, moving that curve from one term to the other leaves the total score unchanged. To report their contributions separately, fix the reference distribution, weights, and constraints on the decomposition before interpreting the terms (Lengerich et al., 2020).

### 4.5 Distinguish reasons to retain main effects from grounds for screening out interactions

Strong hierarchy requires retaining both main effects for every interaction retained. Weak hierarchy requires at least one. Specify whether the constraint governs admission to the candidate set, final selection, or nonzero coefficients. Allowing main effects to enter estimation need not require nonzero estimates for both (Bien et al., 2013).

**Weak individual signals alone cannot rule out an interaction.** Let $x,z$ be independent, each taking $-1$ and $1$ with equal probability, and let $y=xz$. The conditional mean of $y$ given either input alone is zero. Together the inputs determine the outcome exactly. If all four combinations are equally frequent, a tree selecting splits by squared error gains nothing from splitting on either input alone at the root. A tree of depth 2 suffices to represent the outcome, yet greedy training that requires a positive gain at each step may stop at the root.

Reserve explicit comparisons for well-founded relationships involving compatibility, matching, switches, or direction. Screen other candidates using residuals after fitting main effects, while setting aside resources to examine relationships without pronounced main effects. If a mechanism requires three simultaneous conditions, a null result for pairwise comparisons leaves a three-way relationship possible. Decide whether to increase the order by considering how many combinations are observable, how costly extrapolation would be, and what can be verified.
