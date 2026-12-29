# Choose units, scaling and nonlinear transformations

Chapter IV · [§§1–3](matrix.md) · §§4–5 · [§6](bins.md) · [§7](categories.md) · [§8](sharing.md) · [Sources](sharing.md#references)

## 4. Choose units, scales, and the direction of comparison

### 4.1 Distinguish unit conversions from changes of reference

Before converting units, confirm that the two records describe the same quantity. For a conversion $x'=ax+b$ with $a\ne0$, apply the rule appropriate to the type of value.

| Original quantity | Conversion | Acceptance check |
|---|---|---|
| Point value, absolute threshold, or center | Apply the full conversion $ax+b$ | Check the origin and at least one nonzero reference |
| Difference between two points | $\Delta x'=a\Delta x$ | The offset cancels. If $a<0$, the direction reverses |
| Positive scale, standard deviation, or absolute error bound | Multiply by $\lvert a\rvert$ | The corresponding variance scales by $a^2$. Check the origin separately for relative errors |
| One-sided bound or interval | Transform each endpoint, preserving whether that endpoint is included | If $a<0$, exchange the lower and upper ends and reverse the inequality |

A temperature of 20 degrees Celsius (°C) corresponds to 293.15 kelvins (K). A rise of 5 °C corresponds to a rise of 5 K. The ratio of two Celsius readings depends on the origin and cannot represent a ratio of thermodynamic temperatures (National Institute of Standards and Technology, NIST). Likewise, before taking ratios or logarithms, confirm that the origin and reference quantity have clear meanings.

Subtracting a separate mean from each input changes the comparison. The difference between two raw readings is $x_1-x_2$. After centering each on its own mean, $a_1$ or $a_2$, the difference is $(x_1-x_2)-(a_1-a_2)$. To compare original levels, subtract in common units first or keep both references so that the original difference can be recovered. Take the absolute value if only the magnitude of the gap matters. Estimate separate centers if the comparison concerns how far each reading departs from its own norm.

Dividing by rated equipment power or adjusting prices by an index also requires the relevant equipment identity, base period, specification version, and index publication time, as applicable. Use a conversion for a prediction only if its references were available by the input cutoff. See Chapter V, §§[7](../interactions/order.md#7-choose-pairings-the-order-of-operations-and-numerical-limits), [8](../interactions/reference.md#8-choose-reproducible-references-and-verify-the-design) for choosing references and combining quantities.

### 4.2 Derive each scale from its intended contribution to distance

Ask how large a difference in one dimension should have as much effect as a given difference in another. Suppose column $j$ is centered on $a_j$, common to all objects being compared, and divided by a positive scale $s_j$. The squared Euclidean distance between two records is

$$
d^2(x,x')=\sum_j\frac{(x_j-x'_j)^2}{s_j^2}.
$$

The common center cancels, and each dimension receives weight $1/s_j^2$. To make one unit of allowable deviation contribute 1, use that deviation as the scale. Convert both the difference and its scale when changing units. Converting the values alone changes relative weights. For cosine similarity or inner products, even subtraction of a common center can change the result.

**Distinguish neighbor order, neighborhood extent, and kernel values.** Multiplying all scales by $c>0$ divides every distance by $c$. In exact arithmetic, nearest-neighbor order is unchanged. To retain the same members in a radius-based neighborhood, also divide the radius by $c$. For a kernel $K=\exp(-\gamma d^2)$, multiply $\gamma$ by $c^2$ to preserve kernel values. When only some dimensions change scale, a single adjustment generally cannot recover all distance relationships.

If the task supplies no comparable scales, try a comparison using standard deviations or interquantile ranges from training data. For the first neighbors retrieved, decompose distances by original field or group. Pay particular attention to high-dimensional blocks, rare indicators, and highly redundant measurements. Similar variance per column does not guarantee comparable influence per group. For objects known to belong close together, those expected to be far apart, and boundary cases, record which inputs dominate distance and how neighbors change after conversion (de Amorim et al., 2023).

### 4.3 Check how scaling affects regularization and optimization

Consider a linear score with a free intercept $b$ and unconstrained coefficients. Let $z=(x-a)/s$ with $s>0$. The same score can be written as

$$
b+\beta x=(b+\beta a)+(s\beta)z.
$$

The transformation preserves the set of linear scores the model can express. With an unpenalized intercept and the same penalty strength $\lambda$ in both coordinate systems, the penalty incurred by a given score can still change. Let $\theta=s\beta$ be the new coefficient.

| Penalty | Original penalty | Cost at unchanged strength in the new coordinates | Penalty on the new coefficient that preserves the original cost |
|---|---|---|---|
| Squared | $\lambda\beta^2$ | $\lambda s^2\beta^2$ | $(\lambda/s^2)\theta^2$ |
| Absolute value | $\lambda\lvert\beta\rvert$ | $\lambda s\lvert\beta\rvert$ | $(\lambda/s)\lvert\theta\rvert$ |

The table assumes a fixed loss function, sample weights, and loss normalization. For multiple columns substitute each $s_j$ separately. When the scales differ, changing one global penalty strength generally cannot preserve their relative weights. To impose similar constraints on the contributions of typical increments, choose scales that represent those increments. With a penalized or absent intercept or constrained coefficients, express the complete score and constraints in the new coordinates before judging equivalence.

**Check binary indicators separately.** Compute the population variance using the proportion $p$ of ones in the fitting data. For $0<p<1$, after division by the standard deviation, one mismatch between 0 and 1 contributes the following to squared Euclidean distance.

$$
\frac{1}{p(1-p)}.
$$

The contribution is 4 at $p=0.5$ and approximately 101 at $p=0.01$. For the same score difference $\beta$ on the original scale, a squared penalty of unchanged strength in the new coordinates costs only $\lambda p(1-p)\beta^2$. A rare indicator can thus weigh more heavily in distances while allowing a larger original score difference at low penalty cost. The actual estimate also depends on support counts and other inputs (Gelman, 2008, and Larsson & Wallin, 2025).

Scaling also changes gradient magnitudes, the effective size of updates, and the time to satisfy stopping criteria. If two theoretically equivalent linear representations yield different predictions, first check effective penalties, the intercept, repeated scaling inside the model, and convergence. Results after a fixed training time can inform a comparison of computational efficiency. They cannot by themselves establish a difference in expressive capacity.

### 4.4 Choose the center, denominator, and axis of computation

| Intended comparison | Possible reference | Check separately |
|---|---|---|
| In physical units or units of allowable deviation | Keep the values or divide by a specified positive scale | Whether the origin, units, and specified scale apply to every object |
| Position relative to typical variation | Subtract the mean and divide by the standard deviation by column | Sample weights, variance denominator, extremes, and estimation period |
| Position relative to the middle of the distribution | Subtract the median and divide by the interquartile range or another interquantile range | Ties can give a zero denominator. A robust denominator does not bound the output |
| Linear position between fitted extrema | $(x-x_{\min})/(x_{\max}-x_{\min})$ | Reliability of extrema, a possible zero range, and whether new values can fall outside $[0,1]$ |
| Retain zeros in sparse inputs | Divide by a positive scale alone, possibly the largest absolute value | All-zero columns, what zero means, and whether later operations preserve sparsity |
| Direction or composition of the components of one object | Divide each row by its norm or a positive total | Whether components are comparable, the denominator can vanish, and length or total must be retained separately |

**Diagnose a failed denominator first.** An entirely missing column offers no data for estimation. A constant column has no variation within the observed scope. Defer its use or reserve its position and monitor for the first change. A zero interquartile range can coexist with rare, important positive values. Inspect distinct values and their support before keeping the raw values, choosing another positive scale, or adding an occurrence indicator. When the scale is very small, compare measurement errors and differences on the same transformed scale. Adding an arbitrary small constant sets the effective weight of that dimension.

**Fix the order of imputation and fitting.** For 2, 4, and a missing value, fitting on the two observed values gives a mean of 3 and a population standard deviation of 1. Imputing 3 before fitting on all three gives a standard deviation of $\sqrt{2/3}$. Both procedures can map the placeholder to zero, but the original measurements end up 2 and $\sqrt{6}$ units apart, respectively. Record which states contributed to estimation.

**Row normalization loses magnitude.** Dividing nonzero vectors by their Euclidean norm maps positive multiples of one another to the same point. Keep a separate norm or total if intensity matters. A zero vector has no direction. When components have both signs, their sum can be zero even for a nonzero vector. Keep empty content, no matches, and failed retrieval distinct instead of assigning one default vector to all three.

**Compositions of a whole.** When nonnegative, mutually exclusive components account for a positive total in full, their shares sum to 1 and are linearly dependent with a free intercept. In a linear model, omit one reference share or constrain the coefficients. Keep the total separately if it also matters.

For multiplicative comparisons among $d$ strictly positive shares, select a reference to suit the comparison (Aitchison, 1982, and Quinn et al., 2019).

- **Relative to one component.** Select reference component $r$. For $j\ne r$, use the additive log-ratio (ALR) $\log(p_j/p_r)$. Changing the reference still permits recovery of the same composition, but Euclidean distances between examples may change, and equal penalties on all coefficients may yield different fits.
- **Relative to the whole composition.** Use the geometric mean of the shares as the reference. The centered log-ratio (CLR) is $z_j=\log p_j-\frac{1}{d}\sum_{\ell=1}^d\log p_\ell$. Each row satisfies $\sum_j z_j=0$. A unique interpretation of linear coefficients requires an additional constraint or independent coordinates.

For zero values, distinguish structural absence, nondetection, and rounding to zero. Removing zero components separately in each row changes the composition being compared. Adding the same constant changes ratios among small shares.

**Hit rates over repeated opportunities.** For $n>0$ eligible opportunities and $r$ hits, retain the observed rate $r/n$ and the support count $n$. Assume that trials are conditionally independent with a common success probability. Under a beta prior with shape parameters $\alpha,\beta>0$, the posterior mean is $(r+\alpha)/(n+\alpha+\beta)$. This estimate depends on those assumptions. When $n=0$ is confirmed, the posterior equals the prior and its mean is $\alpha/(\alpha+\beta)$. The observed rate remains undefined. Record an unknown denominator as a separate state (Johnson et al., 2021).

If support changes the reliability of a given rate, including the rate and support as separate terms in a linear score permits only additive contributions. To vary the effect of the rate with support, test an interaction, conditional estimation, or shrinkage. Check the reference data under [§3.2](matrix.md#32-verify-the-source-of-each-rule-eligible-fitting-data-and-time-of-use).

## 5. Choose nonlinear transformations by the increments that matter

### 5.1 Compare absolute, multiplicative, and quantile changes

Choose meaningful starting values $x$ and increments $\Delta$ across the usual range, on both sides of decision thresholds, and at unusually high and low values. Compute

$$
\Delta_f(x)=f(x+\Delta)-f(x).
$$

For a linear term with coefficient $\beta$ on the transformed input, the score changes by $\beta\Delta_f(x)$. For distance methods, check the separation contributed by this dimension. For trees that split at thresholds, also examine the cut points in [§5.2](#52-check-tree-cut-points-even-when-order-is-preserved). Skewness in the raw histogram alone gives no basis for deciding which part of the range should carry less weight.

| Changes that should have equal or similar meaning | Representations to compare | Tradeoff |
|---|---|---|
| Equal absolute increments | Original values or a linear transformation at a fixed scale | The same multiplicative change produces greater separation at larger magnitudes |
| Equal positive ratios | For positive values use $\log(x/s)$ with $s>0$ in the same units as $x$ | Undefined at zero. Equal absolute errors can be amplified at small positive values |
| Absolute differences near zero and ratios at large values | Use $\log(1+x/s)$ within its domain | The reference $s$ sets the transition scale. Compressing large values also weakens fine distinctions among them |
| Changes in position relative to a reference population | Use a frozen empirical distribution or set of reference quantiles | Spacing changes, sparse regions may contract, and ties reveal no internal order |
| Both signs matter, but large changes can have less influence | Try the inverse hyperbolic sine $\operatorname{asinh}(x/s)$ for $s>0$ | Preserves direction and compresses both sides symmetrically. Compare alternatives if the two sides have different meanings |

**Specify the units of the reference quantity.** For the natural logarithm $f(x)=\log(1+x/s)$, the derivative is $f'(x)=1/(s+x)$. Near zero, the change per unit is approximately $1/s$. For positive values much larger than $s$, equal proportional changes produce approximately equal increments. If $s$ is 1 second, change it to 1,000 milliseconds when recording in milliseconds. Simply adding the numerical value 1 in either unit changes where the transition occurs.

When zero confirms that an event never occurred in the observation period, retain an occurrence indicator alongside the transformation of positive values if needed. Specify the placeholder and flag for nonoccurrence in advance. If negative values indicate reverse flows, reversals, or corrections, decide whether direction matters. Taking absolute values can merge opposite directions. Clipping all negative values to zero merges them with zero and with one another.

### 5.2 Check tree cut points even when order is preserved

A strictly increasing transformation preserves order and ties in exact arithmetic. Suppose a tree examines splits between every adjacent pair of distinct training values, and gain depends only on the records assigned to each side, their weights, and their outcomes. The candidate partitions of training records are identical before and after transformation. This leaves open the assignment of new values in the gaps.

For adjacent training values 1 and 9, taking the arithmetic midpoint in the original coordinates gives a cut point of 5. Taking the midpoint after a natural logarithm and converting back gives $\exp[(\log 1+\log 9)/2]=3$. A new value of 4 takes different branches even though the two training records have exactly the same partition (Galili & Meilijson, 2016).

**For histogram splits, inspect the cut points actually available to the model.** If bins are fixed before training and subsequent splits use only bin indices, two values in the same bin cannot be separated through this column. Greater tree depth or more rounds cannot recover the distinction. Inspect critical intervals in each column. A configured maximum bin count says little about the resolution attained in a particular interval.

| Basis for binning | Possible effects of many zeros and a long tail | Changes to check |
|---|---|---|
| Equal widths or allocation by numerical spacing | A few extreme values widen the range. Common small positive values may share a bin with zero | Compare actual cut points before and after logarithmic compression. Compression may separate small values while merging previously distinct tail values |
| Quantiles by rank or cumulative weight (Chen & Guestrin, 2016) | Several quantiles may coincide at zero, leaving few candidate cuts in the tail | Check whether zero has a separate bin, how repeated cuts are treated, and whether sampling covers the tail. With fixed records, weights, and ties, a strictly increasing transformation preserves training groups if they depend only on order and those weights |

Convert cut points back to the original units. For zero, the smallest positive value, both sides of critical thresholds, and the tails, list the bins occupied, sample counts, and weights. If critical distinctions have disappeared, consider a separate indicator for zero or an operational threshold, or more bins for that column. First revise sampling if the data used for binning missed the critical range. Compare local errors, overall loss, and resource use on the same held-out requests.

**Diagnose discrepancies at their first appearance.**

- **Training partitions already differ.** Check precision, truncation, new ties, preliminary binning, candidate sampling, and tie-breaking for equal gain. Candidates generated at fixed widths usually depend on the coordinate system.
- **Training partitions agree, but new values take different branches.** Add tests within training gaps, at actual cut points, and on both sides. Check interpolation and which side includes equality. Prioritize gaps that frequently receive new requests.
- **Inputs differ, but all paths agree.** Check whether the two values fall on the same side of every relevant cut point. If the task also requires distinctions beyond the training range, examine extrapolation separately.

### 5.3 Specify the valid range, fitted range, and rules for extension separately

The **valid range** follows from the definition of the quantity and the collection conditions. The **fitted range** describes the records used for a particular estimate. The **range over which distinctions matter** depends on the task. A saturated instrument may establish only a lower bound. A contractual cap can limit a charge. The largest training value by itself defines none of these limits.

Check validity first, then specify how to handle new values. Outside the verified scope of service, a finite transformation result alone gives no assurance of a reliable prediction.

| Choice | What survives beyond the fitted range | Verify before delivery |
|---|---|---|
| Extend at the same slope | A fixed multiple of the original spacing, possibly beyond the output range seen during fitting | Whether the model can accept the result, the slope is justified, and extremes dominate predictions |
| Clip to specified endpoints | Values beyond each end merge with that endpoint | Whether equivalence is acceptable. Retain a direction flag or excess amount if distinctions still matter |
| Compress continuously | A strictly increasing compression can preserve order in real arithmetic while gradually reducing spacing | Whether finite precision merges values too early and whether intermediate calculations are safe at extremes |
| Convert to relative position | Rank information relative to a reference population | Capping or extension at the ends, interpolation in the interior, ties, and sample weights |
| Discontinue use outside the range | Identifies the region where the existing model lacks reliable support | Conditions for discontinuing use, fallback inputs, and the number of affected requests |

For example, a dimensionless $z$ can be compressed smoothly using

$$
g(z)=\frac{z}{\sqrt{1+(z/c)^2}},\qquad c>0.
$$

The function is strictly increasing on the real line and takes values in $(-c,c)$. Hard clipping maps two distinct inputs above $c$ to $c$, whereas smooth compression gives distinct theoretical outputs. In actual computations, squaring a large value may overflow, and differences near the endpoints may fall below output precision. Check the distinguishable range as in [§3.1](matrix.md#31-use-pairs-of-inputs-to-locate-the-first-loss-of-information) (Holzmüller et al., 2024).

**Fix the reference for quantile mappings.** One option maps $x$ to the proportion of reference records at or below it. Another interpolates between specified quantiles. They behave differently in gaps. For many ties, specify whether to use the fraction strictly below, the fraction at or below, or their midpoint. If an inverse distribution function then maps probabilities to an unbounded scale, define finite handling for probabilities 0 and 1 and specify which values will merge as a result.

If several reference quantiles share one original value, first assign that value a unique output by the agreed rule. Between adjacent reference points $(x_i,q_i)$ and $(x_{i+1},q_{i+1})$ with $x_i<x_{i+1}$, linear interpolation has local slope $(q_{i+1}-q_i)/(x_{i+1}-x_i)$. A new batch can concentrate in a region of very low slope even if every value remains in range. By period and interval, check the share of requests, the transformed separation for important increments, and errors. Reestimating the mapping for each batch changes the meaning of a given reading across batches. Revalidate the combination of model and mapping.

### 5.4 Check the domain and numerical precision before computation

The domain of a transformation must include each valid value the system intends to accept. For intervals or sets of candidates, check all compatible values. If some cannot be transformed, retain the conditions and unresolved state. A calculation limited to eligible candidates cannot establish a result for all of them.

| Transformation | Domain and constraints | Boundaries to test |
|---|---|---|
| $\log(x/s)$ | $s>0,\ x>0$ | Zero, very small positive values, and values that underflow to zero after unit conversion |
| $\log(1+x/s)$ | $s>0,\ x>-s$ | $-s$ and both sides, zero, and positive and negative changes small relative to $s$ |
| Real square root | $x\ge0$ | Zero, negative values after differencing or reversals, and measurement error near zero |
| Reciprocal | $x\ne0$ | Both sides of zero, valid values near zero, and changes of sign due to measurement error |
| Power transformations | The usual Box–Cox form requires positive values. Yeo–Johnson accepts real values | Logarithmic branches at special parameter values, stability near those values, new ranges, and any subsequent standardization |

A shift based on the current minimum can make all development values positive without ensuring that the next batch stays in the domain. A shift needs a defensible lower bound and fixed units. For a fitted power transformation, record the estimation method, the examples used, and any subsequent processing. A marginal distribution closer to normal does not guarantee lower predictive loss (Box & Cox, 1964, and Yeo & Johnson, 2000).

**Check the power parameter's sensitivity to the tails.** A few extreme values can substantially change the maximum likelihood estimate of $\lambda$ (Raymaekers & Rousseeuw, 2024). Verify the source records. Within the eligible fitting data, compare a fit using all records with one that reduces the influence of extremes. Examine parameters, spacing among common values, and tail errors. Evidence of sensitivity alone does not justify removing valid extremes.

**Test valid values outside the fitted range.** Power transformations can also amplify tails. For example, when $\lambda>1$, the Box–Cox slope $x^{\lambda-1}$ increases with positive $x$. For Yeo–Johnson, also check the negative branch with power $2-\lambda$ and its logarithmic case. Verify intermediate powers and final outputs at the precision actually used. Check for finite gradients as well if training differentiates through the transformation.

For $\log(1+u)$ with very small $u$, computing $1+u$ first may round it to 1, making the result indistinguishable from that for zero. Use an operation designed to retain small increments, such as the mathematical library function `log1p`, and compare with a high-precision reference at deployment precision. Exclude invalid positions or substitute values safe for the operation before computing, then enforce the rule for which positions contribute. During training, also check gradients, especially where the function is finite but its derivative is unbounded, as with a square root at zero.
