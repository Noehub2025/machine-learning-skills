# Assess support for new combinations and domain rules

Chapter V · [§§1–2](pairs.md) · [§§3–4](search.md) · §§5–6 · [§7](order.md) · [§8](reference.md) · [Sources](reference.md#references)

## 5. Decide what rare and unseen combinations can borrow

### 5.1 Distinguish permission, occurrence, observed outcomes, and support for estimation

A combination of two categories first identifies two members in specified roles. Multiplying nominal category codes gives a result that can change under recoding and can coincide for different pairs. Represent a pair using the two identities, an explicit joint key, or comparable attributes. Treat it as an unordered pair only when the roles are interchangeable.

Within each round's eligible data, build a roster for each side and a record of support for each combination. Distinguish pairs permitted by the rules, pairs with an actual opportunity for contact, pairs that occurred, and pairs with outcomes eligible for fitting. Count support in the unit to which predictions must generalize. Report repeated readings, independent individuals, independent batches, and distinct operating conditions separately.

| Finding | Check first | Initial treatment |
|---|---|---|
| Prohibited or inapplicable pair | Rule version and whether violations are themselves the prediction target | Exclude, flag the violation separately, or refer for investigation. A historical gap provides no evidence of low risk |
| Permitted pair without an opportunity for contact | Whether previous scheduling, display policies, or selection conditions created the gap | Identify where prediction extrapolates beyond the policy. Give priority to physical attributes or independent trials |
| Contact occurred but the outcome is unconfirmed | Whether the label window has matured and whether observing the outcome depends on the action taken | Retain the occurrence and count confirmed outcomes separately |
| Seen pair with few independent units | Whether the evidence comes from a single batch, source, or production trial | Rely mainly on the main effects of both sides or parent groups. Limit pair-specific adjustments |
| Both members seen but the joint key unseen | Whether observed pairs connect the two members and whether attributes transfer | Check the grounds for comparison in [§5.2](#52-use-connectivity-to-check-the-basis-for-additive-estimates) before deciding what to share |
| New identity on one or both sides | Availability of stable parent identities, specifications, or interface attributes | Use transferable attributes. Flag new identities and verify the fallback |
| Identity unavailable or match unresolved | Whether the gap concerns an entity, record, field, or evidence for matching | Handle according to the observation state. An unknown identity cannot establish a new combination |

A roster of seen combinations, a table of separately retained pair parameters, and hash buckets record different facts. A pair without a separate parameter may simply have been pooled. A matching bucket gives no proof that the pair has occurred. If permissions preclude retaining membership records, report what can be verified and which states remain indistinguishable.

### 5.2 Use connectivity to check the basis for additive estimates

Before estimating the level of a new pair from previously seen identities alone, state the model assumption. Suppose the level on the chosen output scale is

$$
f_{ij}=a_i+b_j.
$$

Form a bipartite graph with identities from the two sides as separate sets of vertices. Draw one edge for each distinct pair with an eligible outcome and positive fitting weight in the current fitting data. This checks the additive component involving the two identities alone. With other covariates, specify whether comparisons hold conditions fixed or require analysis of the full design matrix.

**Check whether the endpoints are connected.** When $(i,j_0)$, $(i_0,j_0)$, and $(i_0,j)$ all have eligible observations, additivity implies

$$
f_{ij}=f_{ij_0}-f_{i_0j_0}+f_{i_0j}.
$$

For longer paths, alternate addition and subtraction along the path. Adding a constant $c$ to every left term in one connected component and subtracting $c$ from every right term leaves scores within the component unchanged. If the endpoints of a proposed pair belong to different components, shifting just one component preserves every observed score while changing the new pair's score. Identities and observed outcomes alone therefore cannot determine a level across components. Regularization, priors, or additional attributes can select a value. State the extra conditions on which it depends (Abowd et al., 2002).

**Check whether the data permit a test of additivity.** A path lets differences carry across pairs under the additive assumption. When distinct paths form a cycle, they offer a check on the consistency of that transfer. Around any even cycle, the alternating sum of additive edge scores must vanish. A four-cell contrast represents the shortest such cycle. Longer cycles can exist without a complete four-cell rectangle.

Let $I,J$ count identities incident to edges on the two sides, $m$ count distinct observed pairs, and $c$ count connected components among these vertices. Let $X_{\mathrm{add}}$ be the additive design matrix with a full set of indicators for identities on both sides. Each component permits one free shift. Following its edges determines the remaining terms once the shift is chosen, leaving no other free shifts. Hence

$$
\operatorname{rank}(X_{\mathrm{add}})=I+J-c,\qquad
\text{number of independent contrasts for nonadditivity}=m-I-J+c.
$$

A free intercept already lies in the column space. The contrast count measures how many independent restrictions the design supplies relative to a model with a separate level for each pair. It gives neither a count of independent observations nor a guarantee of precise tests. In a component whose edges form a tree, any levels for the observed cells can be reproduced by adding the two sides' effects. More independent observations of an existing pair improve estimation of that cell without adding cycles.

For example, suppose three identities on each side are connected by six edges forming one cycle. Even without a complete four-cell rectangle, there is $6-3-3+1=1$ independent contrast. Removing any edge leaves all identities connected but reduces the contrast count to zero.

**Check departures using independent data.** Use estimates from observations of each pair under comparable conditions and account for sampling variation. Substituting the additive model's own fitted values forces the alternating sum to zero and cannot test the assumption. Different paths usually give different answers with noisy data. Fit on all comparable records in the fitting data, then check prediction errors on independent batches. An edge whose removal disconnects a component is a **bridge**. On the observed pairs, a separate adjustment for a bridge alone cannot be distinguished from changes to the main effects on the two sides. If connectivity depends largely on one batch, remove it and recheck. Where necessary, collect comparable observations of pairs that connect components or complete cycles.

### 5.3 Choose pair-specific adjustments, shared groups, or relationships among attributes

| Representation | How it shares information | Limits for new combinations |
|---|---|---|
| Main effects for both sides | Draw on records involving each identity in its role | Relies on additivity and connectivity. Individual pairs cannot vary freely |
| Main effects plus indicators for selected pairs | Add separate adjustments for specified pairs | An unmatched pair receives no such adjustment. Its true departure may still be nonzero |
| Hierarchical grouping and shrinkage | Borrow from a material family, equipment family, or parent combination | Relationships must transfer within groups. Unknown membership requires another reference |
| Inner product of vectors from the two sides | Reuse each member's vector across its pairs | New identifiers lack learned vectors. Relative orientations across groups and local exceptions may be unrecoverable |
| Direct computation from attributes | Compare specifications, dimensions, directions, or compatibility constraints | Applies to new identities when attributes are known and the relationship still holds |

For $s_{ij}=a_i+b_j+u_i^\top v_j$ with vectors of dimension $d$ on both sides, the matrix of interaction terms $u_i^\top v_j$ has rank at most $d$. Its $I+J$ vectors contain $(I+J)d$ scalar parameters in total, compared with $IJ$ parameters for a complete table of pair-specific effects. Factorization uses fewer parameters only if $(I+J)d<IJ$. If separate parameters are retained for just $m_0$ active combinations, compare $(I+J)d$ with $m_0$ and account separately for indexing, lookup, and updates. Sharing vectors restricts how independently the pair effects can vary (Rendle, 2010).

Connectivity constrains low-rank interactions differently from additive terms. Reversing the signs of all vectors on both sides of one disconnected component preserves inner products within that component but can reverse their signs across components. Even in a connected graph, observed pairs may be insufficient to determine missing entries in a low-rank table. If a few prohibited pairings require exact detection, retain deterministic rules and verify them separately.

If a condition changes only the response to one reading, use a shared curve and a slope adjustment for a specified family through the term $x\,\mathbf{1}\{g\in G\}$. A new identity can use the adjustment when its membership is confirmed. Keep unknown membership distinct from confirmed nonmembership. For adjustments based on historical success rates, verify category counts, overall references, shrinkage strength, and training-row isolation together under [Chapter IV, §8.3](../transforms/sharing.md#83-choose-which-category-differences-a-target-statistic-should-preserve) and [Chapter IX, §§3–4](../fitting/exclusions.md#3-generate-out-of-sample-features-within-the-eligible-training-data).

### 5.4 Limit automated search and test each kind of novelty separately

Before automatic generation, list permitted operations, input cutoffs, dimensions, and maximum order by role. Limit the number of candidates, active positions per row, fitting time, and prediction cost. Remove duplicates due to interchangeable argument order, expressions outside their domains, and unavailable references first. Columns that happen to agree in the current development batch may differ later.

Searches over discrete feature crosses are limited by existing bins and dictionaries. General expression searches also require checking the valid range of every intermediate quantity (Zhang et al., 2023). Cross networks can learn higher-order relationships within a model (Wang et al., 2021). If the model also generates category combinations and target statistics internally, inspect the order of operations, which labels are visible, and which combinations survive before deciding whether to supply them explicitly as well (Prokhorenkova et al., 2018).

**Match holdout conditions to deployment.** To test a new pair of known members, hold out all related records for the pair. Verify that each member still has other pairs in training and recompute connectivity. If one member disappears, the test now involves a new identity. For time-dependent tasks, reassess each case using the vocabulary and support records available then. Exclude later appearances when reconstructing earlier identities.

Check common seen pairs, rare seen pairs, new pairs of two known members, pairs with one new member, pairs with two new members, and missing identities separately. For each group, report required outputs, independent entities, availability, prediction error, and the actual procedure used. For tasks dominated by new pairs, include a comparison that uses only stable attributes and omits joint identities. Reassess the scope of sharing if most gains on new combinations come from a few repeated batches.

## 6. Translate domain knowledge into testable calculations and constraints

### 6.1 Decide when a result should stay fixed, reverse sign, or transform with the inputs

Specify whether a transformation changes record order, entity roles, measurement conventions, or the underlying state. Define the responses of the derived quantity and the final prediction separately. A representation is **invariant** under $T$ if $h(Tx)=h(x)$. It is **equivariant** if $h(Tx)=S_T h(x)$ for a specified output transformation $S_T$. State the actual transformation $T$ and the expected result.

| Input change | Possible required response | Additional checks |
|---|---|---|
| Permute an unordered group of members | The set-level result stays fixed. Outputs for individuals move with their members | Whether each member's attributes stay together and whether counts and repetitions matter |
| Exchange the start and end of a directed pair | A signed difference reverses sign and paired components exchange places | Whether the exchange is valid and whether it exchanges roles or merely the order of source rows |
| Shift a common origin | A difference between comparable quantities stays fixed. Original levels shift accordingly | Whether only calibration coordinates change or the actual level changes too |
| Multiply total and scale by the same positive factor | Intensity stays fixed. Totals and margins may change | Whether scale affects risk, estimation precision, or resource constraints |
| Rotate the common coordinate system | Euclidean distance stays fixed. Vector components transform with the coordinates | Whether external references such as gravity or a fixed orientation must also transform |

**Preserve correspondence within each member first.** Suppose the task is to select one person who can perform both jobs. First verify that both scores use a common scale on which higher is better. Let $a_i,b_i$ denote the scores for member $i$. Compare

$$
\max_i\min(a_i,b_i)
\quad\text{and}\quad
\min\!\left(\max_i a_i,\max_i b_i\right).
$$

The first selects the person with the best lower score. The second allows the two jobs to go to different members. The first value cannot exceed the second. Both ignore member order, yet they preserve different relationships. More generally, apply the same mapping to each member's complete attributes before aggregating over the set independently of order (Zaheer et al., 2017).

**Check the representation space before comparing vectors.** For $u,v$, verify the encoders, versions, coordinate meanings, normalization, and scope of content compared. Even at equal dimension, vectors from different encoders need evidence of joint training or alignment. For nonzero vectors, cosine similarity is

$$
s(u,v)=\frac{u^\top v}{\lVert u\rVert_2\lVert v\rVert_2}.
$$

The similarity is invariant to exchanging the vectors or scaling them separately by positive factors. To distinguish additions from deletions, retain the two representations in order or compute a directed change if coordinates are comparable. Keep norms separately if length carries intensity information. Record zero norm, empty content, and extraction failure separately. See Chapter VIII, §§[4](../content/extraction.md#4-use-frozen-pretrained-encoders-to-generate-inputs-for-conventional-models), [5](../content/alignment.md#5-decide-whether-and-how-to-align-local-units) for local correspondence within content and vector extraction.

### 6.2 Check dimensions, then scales and variable definitions

For each quantity in a formula, list its physical or operational definition, measurement time, unit, origin, direction, resolution, and source. Convert to common conventions before combining values. Standardizing pressure and flow separately allows comparison of their departures from their respective typical levels. Subtracting the standardized values cannot yield a pressure difference.

- **Addition, subtraction, and comparisons with limits.** All terms must admit interpretation on the same scale. Even in identical units, an actual value, cumulative value, rating, and plan for a particular period need separate justification before substitution.
- **Products, quotients, and powers.** Derive the units of the result and check which entities and time spans the numerator and denominator cover. A temperature difference of 10 degrees Celsius (°C) corresponds to 10 kelvins (K). For a ratio of thermodynamic temperatures, use values on an absolute scale (National Institute of Standards and Technology, Special Publication 330).
- **Logarithms, exponentials, and phases.** Make the arguments dimensionless. Record the reference scale, period, or conversion constant used. Convert offsets, thresholds, and error budgets with units whenever the units change.

For physical variables $x_1,\ldots,x_p$, column $j$ of a dimensional matrix $D$ can record the exponents of the base dimensions of $x_j$. If $D\alpha=0$, the corresponding product of powers $\prod_j x_j^{\alpha_j}$ is dimensionless wherever defined. Use quantities whose units convert by multiplication. First convert quantities with arbitrary origins to appropriate differences or absolute quantities. Check fractional powers of negative values, negative powers of zero, and near-zero denominators separately (Bakarji et al., 2022).

Dimensional consistency rules out some errors but rarely identifies a unique formula. For each candidate dimensionless group, vary the original quantities in ways that preserve the group. If the total, absolute load, capacity, or rate still alters the outcome of interest, retain the corresponding scale variable separately. Verify any further assumptions of geometric similarity, steady state, or uniform material. Where evidence is lacking, treat the formula as a candidate approximation.

### 6.3 Identify interactions, coefficient restrictions, and counterexamples in a formula

Separate a domain formula into a baseline response, an adjustment, and conditions of validity. Examine how each part varies with the inputs before deciding which coefficients to fix. Consider a multiplicative adjustment with baseline intensity $u$, prescribed reference $z_0$, proportionality coefficient $a$, and $\gamma$ in reciprocal units of $z$. Suppose the rule is

$$
r=a u\,[1+\gamma(z-z_0)]
=a u+a\gamma\,u(z-z_0).
$$

For fixed $a,\gamma,z_0$ and unchanged $u$, changing $z$ by $\Delta z$ changes $r$ by $a\gamma u\Delta z$ in the original units. When the baseline $au\ne0$, the change relative to that baseline is $\gamma\Delta z$. The first depends on $u$ and the second is independent of it. Decide whether the question concerns the total or the relative adjustment before assessing interaction.

| Extent of confidence in the formula | Representation or constraint for the model | What remains to be checked |
|---|---|---|
| Both form and coefficients are justified | Compute $r$ directly as a baseline or candidate input | Formula version, input substitutions, error, and behavior outside the domain |
| Only proportionality of the adjustment to $u$ is trusted | Supply $u$ and $u(z-z_0)$ and estimate separate weights | Restrictions on signs, ratios, or ranges of the weights, and whether the two terms vary independently |
| $z$ may still matter at $u=0$ | Add a separate $z-z_0$ term or fit an additional response | Whether relaxing the restriction at zero agrees with the target definition |
| The formula is trusted only under certain operating conditions | Compute it within its domain and retain the original quantities, applicability conditions, and an alternative representation | Jumps at boundaries, ability to predict outside the domain, and handling of unknown conditions |

With free weights $b_1,b_2$, the corresponding relative coefficient can be recovered as $b_2/b_1$ only when $b_1\ne0$. When $b_1$ is close to zero, the ratio can be highly unstable. If $a$ or $\gamma$ varies across entities, first include the relevant specifications or groups. Fitting fixed weights across entities adds an assumption that the relationship is shared.

Check $u=0$, $z=z_0$, adjustment factors near zero, and endpoints of the applicable interval. If the output must be nonnegative by definition but the formula can be negative, investigate departures from the domain, incorrect units, and failure of the mechanism. Clipping at zero introduces a new response and requires independent justification. If an input was inferred from the outcome to be predicted, eliminating the outcome symbol algebraically cannot make that input available earlier.

### 6.4 Distinguish a candidate input, a prediction baseline, and a mandatory constraint

| Design | What it can guarantee | What remains open |
|---|---|---|
| Allow only specified roles to pair | Excludes inadmissible relationships within the selection scope | Whether eligible combinations have predictive value |
| Add the formula value alongside the original inputs | The model has direct access to the relationship | Whether it uses the formula, its coefficients, or its monotonic direction |
| Replace a group of original quantities with the formula value | With all other inputs fixed, the model loses distinctions among records with equal formula values | Whether the merged cases carry the same risk |
| Predict an adjustment to the formula as a baseline | The result can be separated into a baseline and an adjustment | Whether the adjusted result respects the original bounds and conservation laws |
| Enforce the rule in the model or final decision procedure | The output can be required to satisfy the rule within the specified domain and execution paths | Whether other conditions, fallback procedures, and later calibration satisfy the same rule |

If the output must be exactly zero at $u=0$, supplying $u$ and $u(z-z_0)$ alone is insufficient. A free intercept, other inputs, or later calibration can all produce nonzero results. Check the main procedure, procedures with reduced inputs, and the final delivered value separately. Enforcing zero also requires confirmation that $u=0$. A missing reading cannot establish that condition.

When the constraint concerns a raw quantity, start the test from that quantity. If $H=h(x,z)$, imposing monotonicity on $x$ while holding $H$ fixed checks only one coordinate. Changing $x$ in practice also changes $H$. When $z$ can stay fixed and all terms are differentiable, the rate of change of the final score $F(x,H,z)$ along the actual input path is

$$
\frac{\mathrm d F}{\mathrm d x}
=\frac{\partial F}{\partial x}
+\frac{\partial F}{\partial H}\frac{\partial h}{\partial x}.
$$

With several dependent quantities, include all paths of change. Binning, selection, and fallback can introduce discontinuities. Recompute dependent quantities from valid inputs and check both sides of boundaries and transitions between procedures. A finite sample can reveal counterexamples. A guarantee over the entire domain requires proof from the formula, the structure of the constraints, or exhaustive enumeration of a finite state space.
