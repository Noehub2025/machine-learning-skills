# Represent intervals, thresholds and cycles

Chapter IV · [§§1–3](matrix.md) · [§§4–5](scales.md) · §6 · [§7](categories.md) · [§8](sharing.md) · [Sources](sharing.md#references)

## 6. Choose bins, piecewise representations, and cyclic features

### 6.1 Decide which positions can share a result

Binning maps each interval to a category. If only the bin index is supplied, the field loses position, order, and spacing within each interval. To assess whether binning is appropriate, determine whether a cut point reflects a rule that changes the action taken, a reporting convention, an approximation imposed by resource limits, or a possible turning point suggested by data.

| Relationship the model should use | Initial representation | Comparison to retain |
|---|---|---|
| A rule treats every value in a tier identically | Tier or tier indicators | Verify boundary values and the rule version against source records |
| A jump at a threshold with a trend within each tier | Original value and a few threshold indicators | Compare separately with the original value alone and tiers alone |
| A change in growth rate with continuity across the cut | Original value plus hinge terms, or the fraction traversed in each segment | Check continuity, segment slopes, and extrapolation |
| Binning serves only to reduce storage or limit candidate splits | Choose a resolution within the resource limit | Compare the extent of merging at critical positions with measured savings |
| No clear turning point and a model that can find thresholds | Preserve original resolution | Try fixed boundaries once stable evidence emerges |

To check information loss, select objects near opposite ends of the same bin and another pair very close together on opposite sides of a cut. Reconsider bin indices alone if the first pair needs to be distinguished and the second should experience no abrupt change. With enough development data, inspect residual errors by original position within each bin and check the finding on held-out data. Fewer bins change which relationships the model can express. Pay particular attention to the loss from dichotomizing a continuous quantity (Collins et al., 2016).

### 6.2 Fix cut points, endpoint inclusion, and empty-bin handling

Define the valid range before choosing internal cut points. Enforce these two rules separately. Using only internal cuts usually assigns values intended for exclusion to the first or last bin.

| Basis for the cut points | Direct control | Further checks |
|---|---|---|
| Operational rule in effect | Specified positions and endpoint inclusion | Whether the same version applies in development and prediction, and whether any tiers lack examples |
| Equal widths | Span of each bin over a specified interval | Whether extremes widen the entire range and most records fall in a few bins |
| Training quantiles | Similar support counts in the fitting data when ties are infrequent | Repeated cuts from ties, changes in the shares of new records, and widths of tail bins |
| Target-guided search | Makes differences in outcomes between selected adjacent intervals easier to exploit | Search range, minimum support, repeated trials, and independent checks. Restrict label use under [§3.2](matrix.md#32-verify-the-source-of-each-rule-eligible-fitting-data-and-time-of-use) (Fayyad & Irani, 1993) |

Let the allowed range be $[L,U]$, with strictly increasing internal cuts $L<t_1<\cdots<t_m<U$. If equality assigns a value to the right bin and the overall upper endpoint $U$ is valid, the zero-based bin index after the range check is

$$
B(x)=\sum_{j=1}^{m}\mathbf{1}\{x\ge t_j\}.
$$

If equality assigns the value to the left bin, use strict greater-than comparisons. Test each cut point itself and the nearest smaller and larger representable values. At each outer endpoint, test the limit itself and a value just outside it. Establish when comparisons take place relative to unit conversion, quantization, and rounding. Use values representable at that step.

Suppose all values from 9 through 10 are valid, 10 is the only cut in that span, and equality goes to the right. The interval $[9,10)$ lies in the left bin, while $[9,10]$ can reach both bins. For an interval report, use the bins reachable by all compatible values taken together. Substitution of the midpoint would discard possible assignments.

**Distinguish three cases of inadequate support.**

- **Coincident cuts.** Many identical values can produce equal quantiles. Keeping equal values in the same bin can preclude equal counts. Record the actual number and positions of bins after resolving duplicate cuts.
- **An existing bin without members during fitting.** A valid new value may enter it. An independent indicator has learned no effect specific to the bin. Decide in advance whether to borrow a relationship from neighboring segments or use a fallback.
- **A previously occupied bin that remains empty in new batches.** Investigate source outages, changes of range, and the composition of the population. Removing the empty bin at prediction time can shift every subsequent position.

### 6.3 Choose steps, continuous line segments, or position within a bin

A linear score receiving a single integer bin index assigns the same increment to each transition, even if widths differ. A separate indicator per bin permits independent levels. An indicator for reaching each cut makes each coefficient the increment at that transition. Constraining all increments to the same direction gives a monotone step function. All three discard within-bin position.

**For a continuous relationship, constrain the segment slopes directly.** For knots $t_j$ in increasing order, let $(u)_+=\max(0,u)$. A continuous piecewise linear score can be written as

$$
f(x)=b+\beta x+\sum_{j=1}^{m}\gamma_j(x-t_j)_+.
$$

The slope starts at $\beta$ and becomes $\beta+\sum_{j=1}^{k}\gamma_j$ after the first $k$ knots. For a nondecreasing function of $x$, require a nonnegative cumulative slope on every segment. A negative $\gamma_j$ merely decreases the slope. If a threshold also requires a jump, add an indicator specifying which side includes equality. Monotonicity then requires nonnegative slopes and a nonnegative net jump from left to right at each threshold. At a shared threshold, use a consistent equality rule or check that the value at the threshold lies between its one-sided limits. If other model terms depend on $x$, constraining this term alone cannot guarantee a monotone final output.

**For progress through each segment, specify how the ends extend.** With endpoints $a_j<a_{j+1}$, the fraction traversed in segment $j$ can be expressed as

$$
u_j(x)=\min\!\left(1,\max\!\left(0,\frac{x-a_j}{a_{j+1}-a_j}\right)\right).
$$

This form fixes values below the first endpoint and above the last endpoint at their respective limits. To preserve distinctions among valid new values in the tails, specify how to extend the first or last segment or retain the excess separately. Recalculate width, first-layer parameters, and prediction costs for these multicolumn numerical representations under [§2](matrix.md#2-estimate-storage-and-computation-for-a-mixed-feature-matrix) (Gorishniy et al., 2022).

### 6.4 Check adjacency across the cycle boundary and equivalence across cycles

Confirm two assumptions. The beginning and end of a cycle must be adjacent for the task, and states one cycle apart must be able to share this part of the representation. Retain noncyclic quantities separately if trend, cycle number, or cumulative operating time also matters.

For fixed period $T>0$, origin $t_0$, and position $t$, define

$$
\phi(t)=2\pi(t-t_0)/T,\qquad
v(t)=(\cos\phi(t),\sin\phi(t)).
$$

For a phase difference $\Delta\phi$, the squared Euclidean distance between the vectors is $2-2\cos(\Delta\phi)$. An equal phase difference gives the same distance across the boundary as within a cycle. Changing the common origin simply rotates the coordinates. Scaling the sine and cosine by different factors can destroy this equality of distances.

- **Distances.** Keep both coordinates and use a common scale. A single component can merge distinct phases. Even if discrete phases remain distinguishable, one component generally fails to preserve distances on the circle. Check adjacent positions across the boundary, identical phases in different cycles, and positions half a cycle apart.
- **Linear scores.** One sine–cosine pair provides variation at a single frequency. It cannot assign arbitrary levels to all seven weekdays. Compare a few harmonics when several oscillations matter or category indicators when each day needs an independent level.
- **Trees with axis-aligned splits.** A rotation preserves distances but can change the number of splits needed along individual axes. If a few schedule states directly determine the result, retain their indicators and compare them with the cyclic representation.

**Define phase before aligning calendars.** To compare progress through the year, divide the number of complete calendar days elapsed by the number of days in that year, 365 or 366. To align identical months and days, specify a separate correspondence for February 29. Progress through a month, days until month-end, and the ordinal business day of a month also require different references. Use the business calendar known at the time for holidays and adjusted working days.

In regions that change clocks by one hour for daylight saving time, a transition day can last 23 or 25 hours. For comparisons by local clock time, identify skipped and repeated intervals. If the two occurrences of a repeated time need to be distinguished, retain their respective time-zone offsets. For elapsed time, subtract uniquely identified instants. For the fraction of a day elapsed, use the actual duration between consecutive local day boundaries as the denominator.

See [Chapter II, §§1–2](../examples/requests.md#1-identify-which-entities-require-predictions-and-when) for assigning observations to times and [Chapter VI, §3](../history/windows.md#3-define-sequence-boundaries-windows-and-comparable-positions) for calendar and historical alignment.
