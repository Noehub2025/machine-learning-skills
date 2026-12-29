# Choose the order of operations and handle numerical limits

Chapter V · [§§1–2](pairs.md) · [§§3–4](search.md) · [§§5–6](support.md) · §7 · [§8](reference.md) · [Sources](reference.md#references)

## 7. Choose pairings, the order of operations, and numerical limits

### 7.1 Make time-aligned comparisons before losing correspondence

To determine whether two events coincide, whether two quantities move together, or how far apart they are at a particular time, pair the observations first, compute the comparison, and then aggregate. Separate distributions generally cannot recover joint variation. If only the levels attained by each side matter, avoid restricting both sides to times when they can be paired without a separate reason.

Let $P$ be the set of eligible pairs and $P_A,P_B$ the sets of eligible positions on each side considered separately. For $t\in P$, $t$ indexes a pair and $A_t,B_t$ are the selected readings. With asynchronous sampling, retain both actual sampling times. Each maximum below requires a nonempty set.

| Question | Calculation | Boundary condition |
|---|---|---|
| How far apart are the two separate peaks, with direction retained? | $\max_{t\in P_A}A_t-\max_{t\in P_B}B_t$ | The peaks may occur at different times. Verify coverage on each side separately |
| What is the largest signed difference of $A$ from $B$ at matching times? | $\max_{t\in P}(A_t-B_t)$ | If $A$ is always lower, the result remains negative |
| What is the largest magnitude of a simultaneous deviation? | $\max_{t\in P}\lvert A_t-B_t\rvert$ | Direction is lost. Retain the corresponding time and sign if direction matters |
| How large is the greatest excess of $A$ over $B$, counting only positive excess? | $\max_{t\in P}(A_t-B_t)_+$, where $u_+=\max(u,0)$ | Zero is justified when no pair shows an excess. An empty set of eligible pairs cannot establish zero |

With the same nonempty set of paired positions on both sides, compare $\max_{t\in P}A_t-\max_{t\in P}B_t$ with $\max_{t\in P}(A_t-B_t)$. Take $A=(2,8)$ and $B=(8,2)$. The difference between peaks is 0 and the maximum signed difference is 6. Changing only $B$ to $(2,8)$ leaves every quantile of each side unchanged but reduces the maximum signed difference to 0. Use these two records to detect a loss of correspondence before aggregation.

**Derive the synchronization tolerance from the error budget.** Select versions eligible at the time under [§2.2](pairs.md#22-select-members-and-references-from-versions-available-at-the-time), then pair readings by entity, phase, direction, and time separation. Specify the comparison time, whether observations must be no later than that time, whether readings from a slower channel can be reused, and how ties are resolved. An observation available by the prediction cutoff can still fall after the comparison time and violate the historical condition of interest.

If $B$ has a credible upper bound $v$ on its rate of change over the interval, so that $\lvert B(t)-B(s)\rvert\le v\lvert t-s\rvert$, substituting $B(s)$ for $B(t)$ introduces at most $v\lvert t-s\rvert$ of additional absolute error. When both readings miss the target time, derive bounds separately and combine them, accounting for clock errors as well. An average rate of change offers no such guarantee. If there are jumps, resets, or changes in operating mode, apply the bound only within an uninterrupted segment of the same state.

Report the distribution of time differences, the fraction unmatched, and reuse counts, including how each varies with operating conditions. Five fast readings paired with one slow reading yield five comparisons but only one observation of the slow channel. When gaps cluster around peaks, the observed maximum describes only the covered portion. See Chapter VI, §§[2](../history/cutoffs.md#2-reconstruct-the-information-available-at-each-input-cutoff), [3](../history/windows.md#3-define-sequence-boundaries-windows-and-comparable-positions) for organizing the historical range and versions available at each time.

### 7.2 Specify whether one event may contribute to several decisions

Let $i$ be an initiating event and $j$ a subsequent event. Let $E$ contain distinct pairs meeting the identity, timing, and eligibility rules. With complete observation, choose the operation according to what should count once.

| Unit to count | Contribution | Handling of repeated participation |
|---|---|---|
| Eligible pairs | Count each pair in $E$ once | An event can enter several pairs. Remove retransmitted copies first |
| Initiating events with at least one match | Count each $i$ with an eligible subsequent event once | Several matches for one start still count once |
| Distinct subsequent events in any window | Count each $j$ in at least one window once | Deduplicate events shared by several windows |
| Subsequent events assigned to a particular start | Assign events under an exclusivity rule, then count the specified units | Retain unassigned cases and conflicts. If both sides have capacity limits, solve the assignment subject to all limits together |

Suppose a single alarm falls in two maintenance windows and there are no other alarms. There are two pairs, two maintenance events with a match, and one distinct alarm. Assigning the alarm only to the nearest maintenance event leaves one maintenance event with an assigned alarm. This single record exposes the key differences between the four definitions. Temporal assignment alone cannot establish causation.

**Handle open windows separately.** A window $(t_i,t_i+H]$ excludes an event at the left endpoint and includes one at the right. For an existence test, a confirmed eligible match that cannot be withdrawn can establish presence early. Without a match, confirm zero only when the window has closed, source and matching coverage are complete, and late reports and withdrawals have been resolved under the rules. A confirmed count in an open window generally gives only a lower bound, provided events cannot be withdrawn or reassigned. Keep exclusive assignments provisional if later records could change them.

For each required output, check counts of initiating events, subsequent events, pairs, unmatched events, uses per member, and events remaining after assignment. When several outputs share an event, retain an identifier for that shared event for subsequent data splitting and error assessment. For aggregation across levels, use [Chapter VII, §1.2](../relationships/members.md#12-distinguish-the-output-selection-and-contribution-units) to identify the unit that contributes and [Chapter VII, §3.3](../relationships/aggregation.md#33-align-weights-with-the-target-population) to choose its weight.

### 7.3 Reorder operations only when membership, weights, and algebra permit it

For a common set of paired positions, take nonnegative weights $w_i$ with $\sum_i w_i=1$. Write $\bar A_w=\sum_i w_i A_i$ and define $\bar B_w$ analogously.

**Differences and weighted means.** With the same members and weights on both sides,

$$
\sum_i w_i(A_i-B_i)=\bar A_w-\bar B_w.
$$

This equality can fail if the sides are renormalized separately after a missing measurement or if one side weights by duration and the other by event. Decide whether the question concerns the mean difference at common positions or the difference between two groups' own means. Removing incomplete positions also changes the population represented.

**Products and weighted means.** Even when members and weights agree exactly,

$$
\sum_i w_i A_iB_i-\bar A_w\bar B_w
=\sum_i w_i(A_i-\bar A_w)(B_i-\bar B_w).
$$

The right side is the population covariance under these weights. Keeping both means alone loses joint variation. To reconstruct the mean product, retain the weighted sum of cross-products and the total weight while correspondence is still available.

**Ratios.** Before replacing individual numerators and denominators with totals, check whose contribution should have equal weight. Retain both quantities by group if later comparisons can change those weights. See [Chapter VII, §4.2](../relationships/aggregation.md#42-let-the-target-weights-determine-whether-to-pool-before-dividing) for the weighting identity, a numerical comparison and the treatment of zero denominators.

If only summaries will be retained, list every result that must later be reconstructed. Besides totals and counts, the calculation may require jointly valid positions, intervals of persistence, cross-products, counts on either side of thresholds, or identities of members attaining peaks. Summaries that recover a mean difference may fail to recover the maximum difference or the duration of a continuous exceedance.

### 7.4 Specify the denominator, its uncertainty, and minimum conditions for use

Establish why the denominator supports the comparison. Counts of opportunities, exposure times, specified capacities, measured baselines, and signed changes call for different responses to zero.

| Situation | Decision |
|---|---|
| Confirmed zero opportunities | Retain the zero count and leave the observed rate undefined. Identify the source of any separate prior estimate |
| Few but positive opportunities | The ratio is defined. Retain support or assess shrinkage estimates. The evidence behind $1/1$ differs from that behind $100/100$ |
| Negative denominator where a positive value is required | Investigate direction, units, failure codes, reversals, and version before considering any transformation. Avoid automatic absolute values |
| A baseline that may be negative | Check whether the direction of relative change remains interpretable. Keep the baseline and signed difference if needed |
| Denominator range includes or approaches zero arbitrarily closely | Check joint constraints and the range over which the operation is defined. Provide only bounds or use another representation if needed |
| Denominator unavailable | Preserve the unknown state. Neither zero opportunities nor a zero rate follows |

**Check joint feasibility.** When each opportunity permits at most one hit, the hit count $s$ and opportunity count $n$ must be integers satisfying $0\le s\le n$. The pair $(0,0)$ means no opportunities. Investigate mismatches, duplicate counting, or inconsistent coverage for $(1,0)$ and $(3,2)$. Events per unit of time can exceed 1. Uniform clipping can conceal errors in what is being counted.

**Derive a threshold from the error requirement.** Let $A,B$ be readings and $A+\delta_A,B+\delta_B$ the actual values. Assume hard error bounds $\lvert\delta_A\rvert\le e_A$ and $\lvert\delta_B\rvert\le e_B$. If $\lvert B\rvert>e_B$, putting the fractions over a common denominator gives

$$
\left|\frac{A+\delta_A}{B+\delta_B}-\frac{A}{B}\right|
\le \frac{e_A+\lvert A/B\rvert e_B}{\lvert B\rvert-e_B}.
$$

Compare the right side with the specified absolute error tolerance. For an exact positive reference $B$, the bound reduces to $e_A/B$. A bound above tolerance means only that this calculation cannot guarantee compliance. Tighten the bound using verified joint constraints or restrict the result to less demanding uses. Standard deviations of measurement errors cannot substitute for hard bounds.

When the denominator is well away from zero and perturbations are small, apply first-order uncertainty propagation to $q=A/B$. Let $u_A,u_B$ denote standard uncertainties and $u_{AB}$ the covariance of the two errors. Then

$$
u_q^2\approx
\frac{u_A^2}{B^2}
+\frac{A^2u_B^2}{B^4}
-\frac{2A\,u_{AB}}{B^3}.
$$

This is a local approximation. It cannot guarantee a bounded ratio if the denominator can cross zero (Taylor & Kuyatt, 1994, Appendix A). For intervals, inspect compatible values directly. If $A\in[9,11]$ and $B\in[1,3]$ with freely combinable endpoints, then $A/B\in[3,11]$. If numerator and denominator are the very same nonzero quantity, their ratio is identically 1. Combining endpoints independently would overstate its range.

**Distinguish adjustment of an estimate from a change of definition.** Adding a constant to the denominator changes the representation. Specify the constant's units, justification, and range of influence. Verify equivalence after a change of units. Prior shrinkage of an event rate specifies changes to both numerator and denominator. It provides no justification for adding arbitrary constants to denominators in physical measurements.

**Check for association induced by a shared denominator.** If $X,Y,Z$ are mutually independent, $Z>0$, and the required moments exist, then

$$
\operatorname{Cov}(X/Z,Y/Z)
=\mathrm E[X]\,\mathrm E[Y]\,\operatorname{Var}(1/Z).
$$

Dividing two independent quantities with positive means by the same varying scale can produce positive correlation. Examine relationships among the numerators and denominator separately, then recheck within ranges of comparable scale. If a numerator itself depends on scale, the identity need no longer hold (Kronmal, 1993).

### 7.5 Verify calculations at the actual precision and in execution order

**Establish eligibility before computing.** For division, logarithms, and negative powers, inspect the evaluation order. Filtering invalid results after evaluation can leave invalid operations in the computation. Evaluate only eligible members or first substitute safe values inside the domain for invalid positions and then restore the original states. If training requires differentiation, verify both forward outputs and backward gradients. Exclude placeholders from support counts, weighted denominators, and actual comparisons with thresholds.

**Choose precision for intermediate values.** The product $50{,}000\times50{,}000=2{,}500{,}000{,}000$ exceeds the maximum signed 32-bit integer. Use a sufficiently wide representation before multiplication. When subtracting large numbers, check significant digits on reading the source records. Once both operands have rounded to the same value, increasing precision cannot restore the difference. Check repeated multiplication, unit conversion, and accumulation across batches for overflow, underflow, and rounding.

**Check shapes by result key.** Comparing two groups of $n$ values element by element should yield $n$ results. Treating one group as a row and the other as a column can produce $n^2$ results. Even with the correct count, shifting one side by a row can corrupt every pair. Check member keys, order, column positions, duplicate writes, and values left over from the previous batch.

**Separate numerical error from differences in action.** For the same input in training and deployment, check states, precision, threshold assignment, and final outputs separately. Relative error alone is inadequate near zero. If a numerical difference crosses an operational boundary, apply the prescribed rule for rounding, retesting, or unresolved cases even when the error is within tolerance.
