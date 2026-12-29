# Find opportunities for improvement

## Before exploration

Determine which records and labels can inform development before the first analysis that can change a source, feature, method or setting. Reuse an applicable allocation. If the boundary is unclear, resolve it with `ml-design-validation` before using affected outcomes. Permitted checks of field definitions, access and timing can proceed without exposing reserved feedback.

Trace earlier selections, including choices made before training. [Choosing features with all labels](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) already uses those outcomes. A later split cannot restore their independence. Identify untouched evidence or ask validation what claim remains supportable.

## Find a useful change

Look for a reason a change could improve the required result or its cost. Use the project objective to select where to look.

- **A measured gap.** Locate the costly errors or delays. Check which cases reach the affected step. If several methods fail on the same cases, investigate a shared input or evaluation problem before tuning them separately.
- **An unused resource.** Ask what an observation, supervision source, existing model or spare capacity lets the system do. Check access, timing and which cases benefit. An input available only during training can still change what the system learns.
- **A restriction introduced by the design.** Identify who fixed the prediction target, inputs, candidate set or computation at prediction time. Ask what becomes possible if a design restriction changes while the requirement stays fixed. Seek an alternative from `ml-design-approach` when this could improve even a viable route.

For each serious option, identify the affected cases, expected change in the final outcome and the observation that could rule it out. With little local evidence, identify the premise borrowed from another setting. Avoid expanding options that lack a plausible mechanism.

## Check how much could change

Hold the other components fixed. Identify the units, weights and allowed changes in the actual scoring rule. Estimate the most favorable result the change permits. State which assumptions make it an upper bound and where it applies.

For example, suppose each query has one correct item and success means returning it first. Count each query once. A reorderer can succeed only if it may move the correct item to first place. If 72 of 100 queries permit that move or already rank it first, the best possible accuracy on these queries is at most 72%. Items restricted to filling empty slots cannot displace the first item.

If the required result exceeds that bound, investigate how the candidate set is built. If coverage later improves, reconsider ordering. Use the actual scoring rule for partial credit, multiple answers or coupled choices. A sample bound alone cannot establish a population limit.

Check feasible combinations before excluding a change. If two changes address the same errors, adding their individual gains can count the same correction twice. If one removes a prerequisite for the other, a weak result in isolation can conceal a useful combination.
