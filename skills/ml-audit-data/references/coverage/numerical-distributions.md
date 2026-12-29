# Examine the Distribution of a Numerical Property

Determine which target values, input sizes, lengths, or other task-relevant quantities the data represents. Explain where observations concentrate and which conditions supply them. Reuse adequate findings and select the numerical summary or comparison needed to answer the question.

State the dataset or subset, what one value describes, and its unit. Reuse the established property definition and comparison groups. Keep values associated with their inputs, objects, or recorded relationships when the comparison needs those associations. If what to measure or which records belong in the comparison remains unresolved, use [task-relevant input and result comparisons](data-quantity-and-distribution.md#examine-the-input-and-result-differences-relevant-to-the-task).

Use exact measurements for quantiles and interval proportions. For each proportion, use the exact measurement count in the selected dataset, subset, or group as the denominator. Report counts alongside proportions. State interval boundaries and whether each endpoint is included. Keep records that supply only upper or lower limits, and records with unknown values, separate. If no exact measurements are available, skip quantile calculations and leave these proportions undefined.

For any interval, also count records whose known bounds establish that they lie inside it: every value allowed by the bound must fall within the interval. Keep this count separate from the exact measurements and their proportions. If the available information cannot determine interval membership, report those records as unresolved. Recorded bounds can therefore establish that a range is represented even when no exact measurement falls there, while unresolved records prevent a complete count.

## Establish the extent and concentration of recorded values

If the task or existing analysis already specifies a range to count, use its boundaries directly. Use an overview when the question instead concerns the extent or concentration of the distribution. [Task importance and rarity][target-relevance]

When the established target definition uses zero to mean no event, report counts with and without the event. Summarize magnitudes within the nonzero subset. This distinguishes data about event occurrence from the measurements available for learning its magnitude. [Occurrence and magnitude][target-components]

For an overview, use the exact measurement count, minimum, maximum, and quantiles at increments of 10 percentage points as a practical starting point. Compare the numerical widths between successive quantiles: a wider interval spreads a similar share of the ordered observations across a larger range. Repeated values can prevent equal shares; if several quantiles coincide, count observations at that value. Report the ranges and quantile levels that establish the concentration. This identifies which values most observations describe, while the minimum and maximum establish only their outer extent. [Numerical summaries][statistics-options], [Quantile calculation][quantiles]

If the overview leaves unclear whether a range has fewer observations than surrounding values, compare interval counts across that range and its neighbors. Reuse suitable boundaries or a width that matches the resolution at which the task distinguishes values. For a comparison on the original scale, use equal-width intervals.

For an original-scale comparison without suitable boundaries or a task-defined width, use automatic equal-width binning that combines the Sturges and Freedman–Diaconis rules. Sturges sets the interval count from the number of observations. Freedman–Diaconis uses that number and the interquartile range, the span between the 25th and 75th percentiles, to estimate interval width. The combined strategy uses both data quantity and spread to set an initial resolution. Use a maintained implementation, such as `numpy.histogram_bin_edges(values, bins="auto")`, with `values` containing the exact measurements in the comparison range. No plot is required. [Automatic binning rules and an implementation][interval-boundaries]

When positive values span a wide range, original-scale intervals can combine much of the data into a few intervals while leaving many intervals in the tail. Use a logarithmic scale when finer detail is needed across both regions. Equal widths on this scale give equal ratios between successive boundaries. Reuse suitable logarithmic boundaries, or apply the automatic method above to the logarithms of the positive exact values. Convert the boundaries back to original units and count the original values in those intervals. For this summary, use the positive exact-value count as the proportion denominator. Report zero and negative counts separately under their established meanings. [Distribution summaries across a wide range][logarithmic-summaries], [Logarithmic spacing][logarithmic-spacing]

Compare adjacent counts to establish whether fewer observations occur in one interval or across a wider range. Original-scale intervals compare equal numerical widths; logarithmic intervals compare equal-ratio ranges. Return the boundaries in original units so the conclusion identifies the actual values represented. For an interval with no exact measurements, report the nearest exact values on either side where available. Their separation locates the gap among exact measurements. Together, the interval counts describe where the measured data is concentrated and how far the less represented ranges extend. Selecting a transformed model input or target remains a modeling decision.

## Compare the selected sources or conditions

Use the existing groups to answer which conditions supply the relevant values. Compare their available range counts or quantile summaries directly. When interval counts are needed, use common boundaries across groups. If calculated automatically, derive them from the combined exact values on the selected original or logarithmic scale. [Common interval boundaries][interval-boundaries]

If groups supply different ranges, identify which conditions supply each range relevant to the question. The combined span then describes coverage across those conditions, rather than coverage within each one. For an overlapping range, compare the number of exact measurements from each group. The corresponding proportions describe how common the range is among the exact measurements used in that group's summary. To describe coverage across all records in a group, use these counts together with the separate counts established by recorded bounds. State how many records still have unresolved interval membership.

## Return the distribution finding

Return the conclusion reached in the selected analysis, with its supporting quantities and any unresolved coverage, to the requesting inquiry. Finish when that answers the data question. Read [learning support](learning-support.md) only when the remaining question is how the recorded ranges relate to a condition the model must handle.

[quantiles]: https://numpy.org/doc/stable/reference/generated/numpy.quantile.html
[interval-boundaries]: https://numpy.org/doc/stable/reference/generated/numpy.histogram_bin_edges.html
[statistics-options]: https://www.tensorflow.org/tfx/data_validation/api_docs/python/tfdv/StatsOptions
[target-components]: https://scikit-learn.org/stable/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html
[target-relevance]: https://proceedings.mlr.press/v74/branco17a/branco17a.pdf
[logarithmic-summaries]: https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/metrics-otel-histograms.html
[logarithmic-spacing]: https://numpy.org/doc/stable/reference/generated/numpy.geomspace.html
