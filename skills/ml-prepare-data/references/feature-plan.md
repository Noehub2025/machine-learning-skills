# Develop a feature plan

## Identify what could change a prediction

Start with one required output. Establish its key, target period, input cutoff and permitted sources. Use the population that must receive results, including cases with no matching record. If these are unclear, [separate requests, outputs and training examples](examples/requests.md). Distinguish a task restriction from a limit of the current pipeline.

Use the most direct usable inputs or the current design as the reference. Identify cases in which the same reference values could warrant different predictions. Look for differences in source detail, relationships, time, observation quality or conditions of use. Also identify changes that should leave the prediction stable. For a revision, trace the observed error or cost to the earliest choice that could explain it.

Consider what produces the outcome and how the project records it. If available facts leave an important relationship unclear, [investigate it](evidence.md#discover-predictive-information). Check whether the proposed signal exists by the cutoff. If no permitted input can supply it, identify the missing observation and [return the source or route decision](cooperation.md#sources-and-models). Continue with feasible inputs.

## Seek evidence that distinguishes candidates

Reuse applicable analyses. Propose [focused exploration](design/exploration.md#33-choose-exploratory-analyses-that-address-the-question) for a specific uncertainty. Include relationships that the initial explanation might miss. Use only permitted development records and labels. Specify what the caller should compare, what stays fixed, the relevant population and which result favors each choice. Separate a pattern found during exploration from evidence on independent data.

Do not wait for a complete audit. When measurements are pending, state the provisional choice, its premise and the result that could change it. Keep unknown coverage distinct from confirmed absence.

## Choose a construction

Group features that share a predictive purpose and a construction rule into a family. For each credible family, identify the observations, the relationship, the comparison or summary and the output unit. Check which cases would become indistinguishable. Consider explicit calculations and independently learned representations. Check whether the predictor can [learn the relationship](design/representation.md#52-match-explicit-computations-to-the-models-capabilities) from the original inputs.

If the model is open, identify common inputs first. Preserve details that plausible predictors need. Use the receiver's requirements to specify differences between constructions. Reconsider the [model or source](cooperation.md#sources-and-models) if a required distinction or a feasibility constraint changes which solutions can work.

At this stage, investigate a candidate in detail only if the answer could change its priority or feasibility. For a deferred option, retain its rationale and the condition for reconsidering it.

## Recommend and specify

Exclude infeasible designs. Account for fallback cases, new entities, serving conditions and actual costs. Compare the preferred proposal with the current inputs and the strongest credible alternative. Identify the project evidence that favors it. If the evidence is inconclusive, give the engineering judgment and the assumption it depends on. Keep existing inputs when no change has a credible advantage.

Separate expected performance from [what to try first](design/priorities.md#64-establish-common-inputs-and-prioritize-comparisons). Recommend a switchable alternative if it resolves a material uncertainty at little extra cost. Flag costly acquisition, training or recomputation for a separate decision by the caller. A longer candidate list is useful only when it exposes a different tradeoff.

Give an implementable [specification](implementation.md#specify-the-computation) for selected families and alternatives worth comparing now. State shared rules once. For each difference, give the expected behavior at a boundary, the comparison that could change the choice and the adjustment each outcome would support.

Choose the comparison that answers the question.

- To estimate the benefit of supplying a feature, [refit each alternative](selection/value.md#33-refit-affected-components-when-assessing-removal) with comparable training procedures, budgets and evaluation conditions. Changing inputs to a fixed model tests its response to that change.
- To assess loss of a source, trace every use of it through fitting, other inputs, routing and fallbacks. Removing a single column can leave the source available elsewhere.
- To choose a system, compare complete, suitably configured alternatives. To attribute a change to a cause, identify a control that separates competing explanations.
