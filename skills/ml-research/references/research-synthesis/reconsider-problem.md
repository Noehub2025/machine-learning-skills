# Reconsider Research Directions and Resource Choices

Use the relevant section to judge what to improve, whether to retain a restrictive research premise, or where to invest resources. Start with the task requirements and findings already obtained through [research synthesis](../synthesize-findings.md#identify-the-understanding-that-the-task-needs). Resolve the current choice using those findings; the three sections are not a required sequence.

## Connect the reported improvement to the task's goal

Start with the reported findings and any available explanation. Use the relevant comparisons or analyses to identify how the improved quantity contributes to the outcome the task needs, and what could limit that contribution. Direct measurements under relevant conditions can support this judgment even when the mechanism remains unresolved. For faster execution, reducing arithmetic operations may have little effect when data movement accounts for most of the runtime. Measurements separating these costs can indicate which improvement would shorten execution. [FlashAttention][attention]

Use [mechanism analysis](explain-results.md#develop-the-missing-mechanism-connection) only when the judgment depends on understanding a relationship that the available findings do not explain.

Support further work on the studied quantity when the findings connect its improvement to the required outcome under relevant conditions. When another factor limits that benefit, identify what must change for further progress to matter. Use the inspected findings about that factor to propose a more useful focus when supported. A possible limit suggested by research can guide the task without being a confirmed diagnosis of the project.

## Examine the assumption that restricts the options

Use this section when a premise in the inspected research excludes an identifiable technical route. State the route and explain why the premise excludes it. Establish why the research adopts the premise and whether that reason also applies to the task's required result or constraints. [Questioning consequential assumptions][assumptions]

Retain the restriction when removing it would violate the task's output requirements or constraints. When the task permits another route, examine how the inspected alternatives achieve the required function without that premise. Identify what makes the alternative possible and which requirements it introduces. Distinguish permission to pursue the route from evidence that a method can carry it out; removing a premise alone does not establish a workable alternative.

## Explain which resource conditions change the recommendation

Start with the resource choice the task needs to make. For a fixed budget, compare the outcomes that the allocations could achieve within it. When the task specifies a required result, compare the costs of achieving it. If the question is whether to invest more, compare the added benefit with the added cost. Use the task's stated priorities and constraints to choose the comparison.

Read the relevant comparisons, curves, or cost analyses from the inspected research. Establish which costs they include and whether their target benefit answers this resource question. Counting training cost alone can favor a different allocation from counting training and later predictions. Frequent predictions can make extra training of a smaller model worthwhile through lower inference costs. [Training allocation][chinchilla], [Including inference costs][inference-cost]

Identify the data quantities, model sizes, and training budgets actually tested together, with their measured gains and costs. When resources change together, the result supports that combined allocation. Look for a comparison separating the changes only if the task needs to choose which investment helps alone. Gains predicted by extending a fitted curve beyond the tested ranges are **extrapolations**; keep them distinct from measured results. [Evidence range and extrapolation][inference-range]

Recommend the allocation that the findings support under this comparison. Include any additional resource or capability needed to obtain its benefit. Progressively smaller gains can remain useful when they meet a task need at an acceptable cost. An extrapolated gain can support a proposed direction, with its dependence on the fitted trend explicit. If a project quantity such as expected prediction volume could reverse the choice, explain which values favor each option. Use a range supported by the research when available; otherwise identify the deciding quantity without inventing a cutoff. Where the findings cannot support a preference, return that unresolved choice through the shared procedure.

Use the shared [further-reading procedure](../synthesize-findings.md#read-further-only-for-the-connection-that-matters) for consequential gaps, and bring the findings to [the synthesis conclusion](../synthesize-findings.md#return-a-useful-insight-and-preserve-its-reasoning).

[attention]: https://arxiv.org/abs/2205.14135
[assumptions]: https://www.4cities.eu/wp-content/uploads/2021/11/ALVESSON-and-SANDBERG-Generating-research-questions-through-problematization.pdf
[chinchilla]: https://deepmind.google/blog/an-empirical-analysis-of-compute-optimal-large-language-model-training/
[inference-cost]: https://proceedings.mlr.press/v235/sardana24a.html
[inference-range]: https://arxiv.org/html/2401.00448v3#S5
