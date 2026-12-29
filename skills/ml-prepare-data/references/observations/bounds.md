# Calculate what partial information establishes

Chapter III · [§§1–2](quality.md) · [§3](fallback.md) · [§4](missingness.md) · [§§5–6](measurements.md) · §7 · [§8](imputation.md) · [Sources](imputation.md#references)

## 7. Determine what follows from partial information

### 7.1 Check whether the required result is already determined

Frame the question in terms of the final quantity of interest. One missing exact value may leave a sum unknown while still permitting an exact maximum or a threshold decision. For recurring calculations, derive the rule once from the units, domain, and endpoint conventions, then verify those premises for each batch.

Let $\mathcal S$ be the set of all joint inputs consistent with the reliable evidence, and let $f$ denote the desired calculation. Check the following in order.

1. **Can the evidence hold jointly?** If $\mathcal S$ is empty, check entities, times, units, and sources of constraints. Resolve the conflict before drawing conclusions from contradictory conditions.
2. **Is the operation defined?** Stop if it is undefined for every combination. If it is undefined for only some combinations, identify those separately. When reporting results for the remaining combinations alone, state the additional condition and preserve the original uncertainty about applicability.
3. **Is the result unique?** If the operation is defined throughout, examine $f(\mathcal S)=\lbrace f(x)\mid x\in\mathcal S\rbrace$. Deliver a single result directly if the set is a singleton. Two compatible inputs yielding different results suffice to disprove uniqueness.
4. **Can we answer a coarser question?** Retain supported ranges, candidates, or judgments. A conservative interval containing every possible value rules out results outside it. It cannot establish that every value inside is attainable.

Suppose one value is 4 and all we know about the other is $x<3$. Their maximum is 4 and their sum is strictly less than 7. Taking $x=1$ and $x=2$ shows that the sum is not unique. Are both values at least 3? No. Changing the bound to $x\le3$ admits a value for which the answer is yes. Use records like these, where the conclusion can change, to check endpoint handling.

### 7.2 Preserve joint constraints through transformations and combinations

**Identify repeated uses of the same unknown quantity.** Two payments have a verified total of 100. The first, $x$, lies in $[20,40]$, and the second, $y=100-x$, lies in $[60,80]$. Combining their endpoints freely gives conservative intervals of $[80,120]$ for their sum and $[100,160]$ for the weighted sum $2x+y$. Yet when the first takes its minimum of 20, the second must equal 80. They cannot both attain their minima at once.

With the joint constraint retained, the total remains 100 and the weighted sum satisfies

$$
2x+y=2x+(100-x)=100+x\in[120,140].
$$

Thus the weighted sum is at least 120 even though neither payment is known exactly.

For common denominators, totals and components, repeated measurements, and overlapping windows, record shared members and constraints before applying the following rules. To treat two separate measurements on the same entity as the same quantity, also check the entity's state and measurement errors.

| Operation | Conditions to check | Supported result |
|---|---|---|
| Monotone transformation | Entire input range lies in the domain, direction of monotonicity, and endpoint attainability | If $2\le x<5$, then $\log 2\le\log x<\log 5$ and $1/5<1/x\le1/2$ |
| Nonmonotone transformation | Interior turning points, jumps, or other extrema | If $-2\le x\le3$, then $0\le x^2\le9$. Evaluating only the endpoints misses zero |
| Ratio | Whether the denominator can reach or approach zero and whether the numerator changes with it | If $0<x\le2$, then $1/x$ is at least $1/2$ with no finite upper bound. If the numerator is also $x$, the ratio is always 1 |
| Binning or category mapping | Whether all feasible values fall in the same class and boundary assignments are clear | Retain a definite class or a set of possible classes. Assigning probabilities in proportion to interval lengths requires a distributional assumption |

**Preserve joint constraints for discrete candidates as well.** For a verified exhaustive candidate set under [§5.4](measurements.md#54-retain-partial-category-information-and-extraction-results), apply the full rule to each legal candidate using the same mapping version, then collect the possible results. For a conjunction, the same candidate must satisfy both conditions. Separate candidates satisfying one condition each do not suffice. A unique result follows only when it is defined and identical for every candidate. If the candidate list or mapping may be incomplete, retain the unresolved portion.

See Chapter IV, §§[4](../transforms/scales.md#4-choose-units-scales-and-the-direction-of-comparison), [5](../transforms/scales.md#5-choose-nonlinear-transformations-by-the-increments-that-matter), [6](../transforms/bins.md#6-choose-bins-piecewise-representations-and-cyclic-features) for transformation methods. Pass on the conditions of applicability, constraints that subsequent steps must preserve jointly, and distinctions lost. If a transformation would prevent reconstruction of a necessary judgment, make that judgment first or store the evidence separately.

### 7.3 Propagate absolute error bounds and standard uncertainty separately

For $D=A-B$, if absolute errors in the two inputs are at most $b_A,b_B$, the absolute error in the difference is at most $b_A+b_B$. A verified common additive offset of identical magnitude and sign cancels in the difference and accumulates in the sum.

For standard uncertainties, account for covariance. Under an additive error model, let $u_A,u_B$ be the two standard uncertainties. If both are nonzero, let $\rho$ denote the error correlation. Then

$$
u_D^2=u_A^2+u_B^2-2\rho u_Au_B.
$$

With $u_A=u_B=2$, uncorrelated errors give $u_D=\sqrt{8}$, whereas $\rho=0.75$ gives $u_D=\sqrt{2}$. If only the two standard uncertainties are known, the possible correlations imply $\lvert u_A-u_B\rvert\le u_D\le u_A+u_B$. The standard uncertainties have the same units as the difference.

The coefficient $\rho$ describes how errors vary together. Two columns of readings may be highly correlated simply because operating conditions affect both. Seek evidence of error correlation in shared calibration, independent repeat measurements, or residuals relative to a reference under matched conditions. Before using a local linear approximation for a nonlinear operation, verify its adequacy over the main range of values, particularly near zero denominators and discontinuities at thresholds (Taylor & Kuyatt, 1994, and Joint Committee for Guides in Metrology, 2008).

If each input has a 95% coverage interval, subtracting the second upper endpoint from the first lower endpoint and the second lower endpoint from the first upper endpoint gives an interval for the difference. It cannot automatically be labeled a 95% interval. To report coverage probability, state the evidence about joint errors and the construction method. To assess robustness alone, recompute the decision under specified error conditions and limit the conclusion to those conditions.

### 7.4 Infer totals, means, and counts when some members are missing

Fix the expected membership and weights first. Suppose there are $n>0$ confirmed applicable members with known nonnegative weights $w_i$ and $W=\sum_i w_i>0$. Each member has reliable bounds $l_i\le x_i\le h_i$. Set the two endpoints equal for a known point value. The weighted mean over all members satisfies

$$
\frac{\sum_i w_i l_i}{W}
\le \bar x_w=\frac{\sum_i w_i x_i}{W}
\le \frac{\sum_i w_i h_i}{W}.
$$

The two bounding numerators also bound the weighted total. If an upper endpoint is unattainable for any member with positive weight, the corresponding upper endpoint for the total is unattainable. Even if all endpoints are individually attainable, verify that they can be reached together. For signed weights, first bound each contribution to the numerator according to the sign of its weight. Reverse the inequalities on division if the weight sum is negative. The mean is undefined for a zero weight sum. If membership, weights, or the denominator are uncertain, return to [§7.1](#71-check-whether-the-required-result-is-already-determined) and evaluate compatible combinations jointly.

For the question “Do at least $r$ members satisfy the condition?”, let $a$ be the number confirmed to satisfy it and $u$ the number still unresolved. All remaining members are confirmed to fail it.

- If $a\ge r$, the answer is yes.
- If $a+u<r$, the answer is no.
- If $a<r\le a+u$, check joint constraints among the unresolved members. If opposite outcomes remain feasible, the answer is undetermined.

For a nonempty set, use $r=1$ for “at least one” and $r=n$ for “all.” Apply the task's empty-set convention to a confirmed empty set. When membership count is unknown, receiving no members cannot establish an empty set.

**Investigate the portions that could change the conclusion.** For each unknown member, examine the remaining possible outcomes when it lies on either side of the threshold. If only a threshold decision matters, reliable evidence of which side it falls on may suffice. If resolving any single member would still leave the question open, compare the costs of investigating several together and falling back directly.

### 7.5 Verify the actual members, denominators, and output states

Compare the full member roster with the list that actually entered the calculation. Skipping missing members usually produces a statistic for the known subset. Filling missing values with zero while retaining the original denominator fixes unknown contributions at zero. Neither result automatically represents the full population mean.

| Acceptance test | Fact to verify |
|---|---|
| Fix event times, availability times, operational order, and effective versions. Shuffle storage order or introduce a duplicate of the same version | Effective members, weights, and results remain unchanged. Retransmission cannot increase the independent observation count |
| Replace a point value with a report giving only a bound | The exact-value count falls. Decisions guaranteed by the bound remain valid |
| Withdraw a previously trusted constraint | Find all dependent results, recompute them, and retract conclusions that lost support |
| Vary estimates within the compatible range | Conclusions established by evidence remain unchanged. Results depending on assumptions identify the estimate used |
| Remove the last quantifiable member | Distinguish a known empty set, all values undetermined, and bounds alone. Suppress ordinary means without a valid denominator |

After withdrawal of a constraint, recompute results currently open to revision under the updated evidence. Retain the versions used for historical predictions. The record in [§8.7](imputation.md#87-record-observation-handling-and-verify-acceptance) checks membership, thresholds, and routing together.
