# Establish Where Feedback Is Available

Use the section for the current question about observation scope or outcome completion. Reuse documented label meanings; read [definitions](meaning-and-scope.md#identify-how-labels-and-feedback-were-defined) if they are unclear. Limit findings to the sources, periods, and producing procedures inspected.

## Determine which results are known

Read the assessment, collection, and export rules to establish what was measured or judged for each relevant sample or part and which results were retained. A missing value, omitted part, or absent response can reflect no observation, incomplete recording, or an assessed result encoded by omission. Use the recording rule to distinguish them.

Treat an omitted category as absent only if it was checked and the labeling rules require it to be recorded when found. This conclusion applies only to the parts examined; unchecked categories or parts remain unknown. [Explicit positive, negative, and unannotated states][open-images]

If labels were obtained using different measurement or assessment methods, identify which records used each method. Read the collection instructions to determine whether certain types of samples receive labels through one method while others use another. Use the methods' known limits from [label definitions](meaning-and-scope.md#identify-how-labels-and-feedback-were-defined) to explain which records need a different interpretation and why. Keep a recorded result with limited precision or reliability distinct from an unobserved result. [Reference procedures and selective verification][reference-procedures]

When documented rules or existing assessments show that certain values or parts are more likely to be omitted or measured inaccurately, explain the consequence for learning. A model trained to reproduce these records can also reproduce those omissions or systematic deviations, especially when its inputs identify the affected cases. Retain the documented limitation and its relationship to those records. If only a difference in methods is established, report that fact without claiming a bias or its direction. [Input-dependent reporting][reporting-bias]

Report how many samples have the labels or feedback required for the intended learning task. If only parts of samples are labeled, also report how many parts have labels. When the known limitations of labeling methods affect how their results can be used, report counts for those methods separately. [Selected attributes and fractional labels][civil-comments]

When feedback depends on what was shown or done, check the logs to identify the items actually displayed or the actions actually taken. An item that was not displayed has no observed response. An action that was not taken has no observed outcome. Broader questions about how the observed cases represent the intended population belong to coverage analysis. [Swaminathan and Joachims, 2015][logged-feedback]

For rule-generated or model-generated labels, use the generation records to distinguish assigned labels, abstentions, and labels excluded by a selection threshold. An abstention supplies no label. Include the procedure and execution stage when they determine which samples received labels. Apply existing quality findings only to the records and generation procedure they cover. [Generated-label coverage and abstention][weak-supervision]

## Determine whether an outcome is complete

Use this section when outcomes arrive later, accumulate over time, or can be prevented by another event. Establish when observation begins, how long each sample was followed, and the target period if specified. Check reporting delays as well as observation length: an event may occur before its report arrives. Completing the observation period does not make a label final while relevant reports are pending. [Badanidiyuru et al., 2021][delayed-feedback]

When several event types are recorded, identify which count toward the target and whether another event prevents the target event. Such an event is a **competing event**. For a task about which event occurs first, a different event occurring first prevents the target event from being first, even if it could occur later. An event that only changes the target event's likelihood does not, on that basis, prevent it. Preserve event types and times separately from the end of observation. [Therneau, Crowson, and Atkinson][competing-events]

For a target defined as whether an event occurs within a fixed period, a confirmed occurrence within that period establishes a positive result. If the target also requires that event to occur first, establish its order relative to competing events. A negative result is known after the full period has been observed and relevant reporting is complete, with no target event. It can also be known earlier when a competing event has occurred and the records establish that the target event did not occur before it. [Event occurrence within a prediction period][competing-outcomes]

If observation stops with no target or competing event observed, retain the last time their absence was established. The event time is **right-censored**: observation ended before the event time became known. This does not establish a negative result for a period extending beyond that observation. If an event occurred between two observations, retain those time bounds. If the available times cannot establish which event occurred first, report that order as unknown rather than assign a result that depends on it. [Incomplete event observations][censoring]

For a count or total, the first event does not determine the final amount. Use the provider's rule for when an outcome is final if it applies to the current target. If the rule is missing or reporting delays remain unclear, compare existing snapshots for older samples or inspect event and reporting times to determine how labels changed as reports arrived. Report final results, what incomplete records establish, and the missing information. Model design uses these facts to choose how to learn from the available outcomes.

Use these findings to [report the supervision available for modeling](../../SKILL.md#return-and-save-the-data-conclusion): which results are known, which cases they describe, and what remains unobserved or incomplete.

[open-images]: https://storage.googleapis.com/openimages/web/factsfigures_v7.html
[civil-comments]: https://www.tensorflow.org/datasets/catalog/civil_comments
[logged-feedback]: https://jmlr.csail.mit.edu/papers/v16/swaminathan15a.html
[delayed-feedback]: https://research.google/pubs/handling-many-conversions-per-click-in-modeling-delayed-feedback/
[censoring]: https://www.itl.nist.gov/div898/handbook/apr/section1/apr131.htm
[competing-events]: https://therneau.r-universe.dev/survival/doc/compete.pdf
[competing-outcomes]: https://www.bmj.com/content/377/bmj-2021-069249
[weak-supervision]: https://snorkel.readthedocs.io/en/master/packages/_autosummary/labeling/snorkel.labeling.LFAnalysis.html
[reference-procedures]: https://www.fda.gov/regulatory-information/search-fda-guidance-documents/statistical-guidance-reporting-results-studies-evaluating-diagnostic-tests-guidance-industry-and-fda
[reporting-bias]: https://openaccess.thecvf.com/content_cvpr_2016/html/Misra_Seeing_Through_the_CVPR_2016_paper.html
