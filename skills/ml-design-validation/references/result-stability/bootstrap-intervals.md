# Estimate Required Intervals From Saved Predictions

Use bootstrap when a required confidence interval must preserve the evaluation metric and sampling arrangement. Establish the claim, data uses, and independence of the evaluated units through [statistical assessment](statistical-assessment.md#define-the-required-statistical-assessment). This calculation resamples saved predictions from fixed models; it does not repeat training or random generation.

## Estimate a score or model difference with bootstrap

Use bootstrap for a required interval when the [mean-score guidance](mean-score-comparison.md#compare-mean-per-case-scores-or-errors) selects it, or when the calculation must preserve pooled scoring, unequal weights, or related records. Repeatedly draw from the evaluation data and recompute the score or difference between fixed models. First identify the independent records or groups available for that calculation, then preserve the sampling design and metric when choosing the interval method.

### 1. Preserve the sampling design and metric

Use the evaluation plan to identify which records can be drawn independently:

- Draw individual records when they were sampled independently and each contains a complete scored answer.
- Draw whole objects or events when each supplies related records. Whenever an object or event is selected, include all its associated records.
- Keep every item of a scored set or ranked list together within its selected record or object. [Grouped evaluation practice][grouped-evaluation], [Field and Welsh, 2007][clusters]

Each record or complete group selected this way is a **resampling unit**. Draw units with equal probability unless the sampling design specifies otherwise. Grouping changes what is drawn together; it does not change the metric into an equally weighted average of group scores.

Count these independent units, including within each source when drawing separately by source. Check how many units contain the outcomes needed by the metric. Compare these counts with the selected procedure's sample-size requirements; many related records within an object do not supply evidence about more objects. [Field and Welsh, 2007][clusters]

When only one or two independent units represent the required population or outcome, or existing analysis shows that they supply most of the gain, report their counts and the observed score or difference. Do not use the ordinary bootstrap intervals below to establish acceptance or significance from that limited support. A calculated interval can exclude zero even though too few objects support the claim. Use an established small-sample procedure only if its assumptions are supported for this metric and sampling design; otherwise leave the statistical conclusion unresolved. Use [additional-evaluation guidance](additional-evaluation-cases.md#decide-whether-to-collect-more-evaluation-cases) when that conclusion is still needed. More bootstrap draws cannot add independent objects. [Small-sample bootstrap limitations][bootstrap-limits]

For a weighted mean, carry each record's error or score and its evaluation weight together. In each resample, sum the weighted values and divide by the sum of the included weights, counting repeated records each time. For whole-object draws, include every record in each selected object before calculating this mean. Keep the evaluation weights in the scoring calculation; using them as draw probabilities as well would change their effect. [Bootstrap calculations][bootstrap-calculation]

When the score assigns fixed proportions to specified data sources, draw separately within each source. Recalculate each source's score and combine them using those fixed proportions, or apply the evaluator's corresponding weighted calculation for a pooled metric. Each resampled object or event must belong to only one source for these separate draws. When the evaluation instead samples sources to support a claim about other sources from the same population, draw whole sources with their records. Overlapping groups need a procedure that preserves all required relationships.

If weights correct unequal probabilities of entering the dataset, use the sampling plan's bootstrap procedure. Retaining those weights during ordinary equal-probability draws is not enough to establish that the interval reflects that sampling design. [Cluster and sampling-design distinctions][clusters]

For dependent time records, use a block-bootstrap procedure only when its block duration preserves the relevant dependence and the distribution is approximately stable over the analyzed period. It draws contiguous stretches together. If these conditions cannot be established, retain the separate period results and seek a time-series analysis suited to the required claim; leave the interval requirement unresolved. [Künsch, 1989][blocks]

### 2. Choose the interval method and recalculate

Preserve any method specified by the acceptance protocol. Otherwise, use the evaluator's interval procedure when it supports both the metric and the sampling arrangement above.

For an equally weighted mean over independent cases, or a difference between two such means, start with a **bias-corrected and accelerated (BCa) bootstrap interval** when the mean-score guidance selects bootstrap. Supply the original values to [SciPy's bootstrap function](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html), with the mean or mean difference as the statistic. For two models, align the lists by case and enable paired resampling. BCa allows asymmetric bounds without assuming a symmetric distribution. [NIST bootstrap methods][bootstrap-methods]

For pooled metrics, fixed evaluation weights, or whole-object sampling, start with a **percentile bootstrap interval** when no suitable evaluator procedure is available. Recalculate the original metric on each resample as below, then use percentiles of the resulting scores or differences. This also covers weighted mean errors and mean errors from objects with several related records. Ordinary row-based BCa input would lose those group relationships. A different interval method must support the same sampling arrangement and metric. [Bootstrap interval implementations][bootstrap-intervals], [Grouped evaluation practice][grouped-evaluation], [Koehn, 2004][paired-evaluation], [Benchmark reporting][benchmark]

Use the selected implementation's documented draw count, unless the evaluation protocol specifies another value. SciPy's BCa procedure defaults to 9,999 repetitions. For a calculation without an established default, start with 2,000 repetitions as a computational recommendation.

For the independent records or groups established above, each repetition must:

1. Draw the original number of resampling units with replacement, within each source or class when required. A unit can therefore be selected more than once. Carry its outcomes and saved predictions together. For two models, use the same selected units and repetitions for both. Give repeated objects distinct instance identifiers so scoring retains every occurrence.
2. Recompute the whole metric with the original weights and aggregation rule. Mean errors can use saved case errors. Metrics based on pooled counts or rankings need those calculations repeated.
3. Save the model's score or the paired difference, using positive differences to indicate improvement. [Applied 2,000-draw calculation][acceptance-code], [Paired bootstrap comparison][paired-evaluation]

### 3. Obtain the interval and judge the result

If some resamples cannot be scored, or every resample gives the same score or model difference, use [bootstrap diagnostics](bootstrap-diagnostics.md#check-missing-or-identical-bootstrap-scores) before interpreting the interval.

For BCa, request the required confidence level and side from the implementation and use its returned endpoints. For a two-sided 95% percentile interval, take the 2.5th and 97.5th percentiles of the saved scores or differences. For a one-sided 95% percentile lower or upper bound, take the 5th or 95th percentile, respectively. [SciPy's bootstrap interval methods](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)

If an endpoint is close to the acceptance limit, or to zero in a model comparison, calculate another batch of draws from the same evaluation data with a different random seed. Increase the draw count if the batches give different conclusions, then recalculate the interval from all draws using the selected method. This reduces simulation error in the endpoints; it does not add evaluation evidence. Once the endpoints are stable, use [comparison interpretation](statistical-assessment.md#interpret-tests-and-intervals-for-a-model-comparison) or the [acceptance rule](statistical-assessment.md#interpret-an-interval-against-a-task-limit) to report the result and decide whether further assessment is needed. [Endpoint simulation error][endpoint-error]

[clusters]: https://bemlar.ism.ac.jp/zhuang/Refs/Refs/field2007jrssb.pdf
[blocks]: https://doi.org/10.1214/aos/1176347265
[endpoint-error]: https://pmc.ncbi.nlm.nih.gov/articles/PMC7958418/
[acceptance-code]: https://github.com/Path-AI/NASH_DDT_Manuscript/blob/main/run_cv_analysis_manuscript.py#L69-L80
[benchmark]: https://www.nature.com/articles/s41586-021-03819-2
[paired-evaluation]: https://aclanthology.org/W04-3250/
[grouped-evaluation]: https://www.nature.com/articles/s41586-026-10675-5
[bootstrap-methods]: https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/bootplot.htm
[bootstrap-limits]: https://bootbca.r-forge.r-project.org/manual/BCa.html
[bootstrap-calculation]: https://stat.ethz.ch/R-manual/R-devel/library/boot/html/boot.html
[bootstrap-intervals]: https://stat.ethz.ch/R-manual/R-devel/library/boot/html/boot.ci.html
