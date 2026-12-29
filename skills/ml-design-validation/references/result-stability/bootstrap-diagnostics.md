# Resolve Missing or Identical Bootstrap Scores

Use this investigation only when an attempted bootstrap calculation returns undefined scores or the same result in every resample. Start with the resampling arrangement and saved outputs from [bootstrap intervals](bootstrap-intervals.md). Return a corrected calculation or the specific evidence that prevents the required statistical conclusion.

## Check missing or identical bootstrap scores

Use the saved resamples and evaluator outputs to identify the cause before using the interval for acceptance or the required model-comparison report.

### When some resamples cannot be scored

Count the affected resamples. Use the evaluator's message to identify the unmet calculation requirement, such as an absent class or a zero denominator. Compare the relevant counts in an affected resample with those in the original evaluation data. Apply any existing scoring rule for empty cases consistently to both; do not invent a replacement score or silently discard failed resamples to complete the interval.

If the original evaluation data lack a class or outcome required by the metric, report what is missing. Obtain those outcomes through the planned evaluation sampling before estimating an interval. Repeatedly drawing from the same data cannot supply an absent outcome.

If the original data contain both classes but some resamples lose one, the area under the receiver operating characteristic curve (AUROC) cannot be calculated in those resamples. For binary AUROC with independent cases, use class-stratified bootstrap: draw with replacement within each class, retaining its original count, then recompute AUROC. This keeps both classes present. Keep related records together when the evaluation requires whole-object resampling; row-level class stratification does not replace that procedure. [pROC's bootstrap guidance](https://search.r-project.org/CRAN/refmans/pROC/html/ci.auc.html)

For other metrics, keep the established sampling design and scoring rules. If these still leave undefined results, report the failure count and the missing calculation inputs, and leave the interval unresolved. Use that finding to identify the additional evaluation cases needed or request a statistical procedure for the named metric and sampling design.

### When every resample gives the same result

Inspect scores before display rounding. If the stored values differ, calculate the interval from those values and report enough digits to show its width. If the stored values are identical, verify that the sampled cases and their repetition counts vary and that each score is calculated from its corresponding resample. Correct any sampling or scoring error and repeat the calculation.

If the calculation is correct, examine the saved predictions and outcomes. For two models with identical scored predictions on every evaluated case, report no observed difference on those cases; the data do not establish a gain. For a single model's accuracy, recall, or error rate, use the [count-based interval](performance-acceptance.md#check-accuracy-recall-or-an-error-rate-against-a-requirement) when its sampling conditions hold.

For other constant results, record the unchanged value and the predictions, outcomes, or metric contributions responsible. Report that this bootstrap run does not provide a usable uncertainty estimate, and keep the required acceptance or significance conclusion unresolved. Supply these findings with the metric and sampling design when seeking another interval method; changing methods solely to remove a warning does not resolve the cause. [SciPy's guidance on identical bootstrap results](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)
