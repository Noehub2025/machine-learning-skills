# Develop Validation Guidance That Another Task Can Use

Use this reference when constructing a validation method that the existing guidance does not supply, or reviewing a substantive change to that guidance. It defines the content needed for a usable recommendation. [Adaptation](adapt-validation-to-new-conditions.md) coordinates research reuse or invocation, then applies the findings and checks the task solution. Research supplies evidence; validation retains the applicability judgment. Review and activation of reusable instructions belong to [guidance maintenance](extend-validation-guidance.md).

## Use reviewed guidance to judge the needed depth

Start with the applicable method already read. Identify which judgment it explains well and which judgment the new content must add. Compare the proposed reasoning with a relevant reviewed example, without importing that example's method into the task.

For an operational procedure, use [training limits and model-state selection](validation-plan/training-budget-early-stopping-and-checkpoint-selection.md#establish-the-budget-and-selection-rules): it separates decisions that use different information and explains their execution order. For scoring, use the applicable passage in [ranked-list evaluation](metrics-and-subgroups/ranked-lists.md): it connects the required result to a metric, defines the calculation, and explains choices that change its meaning. Select the relevant passage and the definitions needed to understand it; do not load both examples by default. These are requester-reviewed quality examples. A newly saved method does not automatically acquire that status.

Match their clarity of decisions and mechanisms, not their headings or length. The new guidance should let an agent with introductory machine learning knowledge choose and execute a procedure without reconstructing missing reasoning. Each following section addresses a quality requirement; apply mathematical or diagnostic requirements only where that content is present.

## Connect the task condition to an executable method

Establish what information the task supplies, what judgment or result is needed, and what would complete the work. Start with the ordinary procedure under those conditions. When transferring an operation from the originating experiment, identify what information or behavior it controls and why that control is needed. Check whether the later task supplies its required inputs and whether its observation conditions match actual use. Preserve the purpose where it applies, adapting the operation to the available inputs. The originating implementation is one way to meet that requirement. Omit operations whose purpose is absent from the later task.

For each recommendation, explain the deciding condition, starting action, reason, and finding that changes the next action. Where alternatives satisfy the same requirement, state what favors the recommended one. Require another check, experiment, or restriction on reuse only when the existing evidence cannot meet that requirement. An explanation request does not by itself require training.

Define applicability through the relevant data and computation. A task name or model family cannot substitute for those conditions. Explain the general judgment first; retain an application example only if it clarifies a condition, mechanism, or operation that transfers.

## Explain what makes the procedure valid

Trace the information used, the intermediate result produced, and the prediction or decision that consumes it. Explain why the available observations or reference answers support the intended judgment, rather than merely allowing a calculation. State what must remain fixed and which assumption would require a different method. When combining methods, check that their data uses and calculations can hold together; listing individually valid steps does not establish a valid combination.

For diagnosis, connect plausible causes to changes in available information, its representation, or its use by the model or evaluator. Identify which existing observations support or contradict each consequential explanation and how the next action differs. Keep observations, hypotheses, and confirmed causes distinct. A further experiment should distinguish explanations that lead to different useful actions.

Match the strength of the conclusion to the evidence. Ordinary development can combine a reasonable explanation with measured benefits, important regressions, sample support, and cost. Strict attribution, repeated training, and statistical assessment need a consequential unresolved question or an explicit requirement. If the evidence conflicts, explain the tradeoff and which missing finding could change the recommendation. Stop when the requested judgment is supported or further investigation is not worth its cost.

## Support the actual recommendation and its starting choices

Inspect the source's procedure and conditions, including the information available to each operation. A source must support the recommendation being made, not merely mention the method. Distinguish a documented implementation, an experiment's setting, demonstrated behavior, and a proposed engineering starting choice. Link sources beside the claims they support. Explain any material adaptation; a warning about uncertainty does not justify an unsupported operation.

For a numerical recommendation, explain what the value controls and why it is a useful start. Distinguish an investigation trigger, an initial sample or repetition count, a task tolerance, and a condition required for valid estimation. Keep the purpose and stage that justify a fixed count or stopping rule; an experiment's chosen count does not become a general requirement. State what observation, cost, or expected benefit calls for adjustment. Words such as "large" or "similar" need an operational starting criterion when they determine a branch.

Before interpreting a calculation, establish its required inputs and independent evidence. Check that exclusions or sampling preserve what the metric needs. If a result is undefined or the evidence cannot support the requested claim, explain what remains reportable and what would resolve the gap. Keep that outcome distinct from a valid test that finds no statistically significant difference. For cheaper screening, explain the information lost and when a consequential choice needs confirmation at the intended scale.

## Make the instructions complete without repeating other methods

Use English prose with explicit subjects, conditions, actions, and reasons. Retain precise technical terms and explain their role at first use. Expand abbreviations in each independently readable file. Give each step a distinct result used by the next step or the original question. A table should answer one question; separate observations from causes and actions, and explain how conditions that can coexist are handled together.

Use mathematics when it removes an ambiguity in the operation or judgment. Follow authoritative notation and define symbols, index ranges, units, denominators, normalization, direction of improvement, and valid input ranges. For settings a later task may change, explain which errors or evidence they emphasize, why the starting choice fits, and what finding calls for adjustment. State when changing a setting changes the meaning of the result, so old and new values cannot be compared directly. An established implementation usually needs these decisions and input/output guidance rather than a derivation. Correct arithmetic alone does not establish valid assumptions.

Keep each detailed method in one place. Link existing operations and retain the local context needed to use them. Do not rely on unprovided project facts, another chapter's unstated definition, or external citations for an essential instruction. Remove review history and disclaimers that change no action. Repeated difficulty explaining a passage calls for reconsidering its judgment or responsibility, not another synonym.

The language target remains ASD Simplified Technical English (ASD-STE100), Issue 9. Verify compliance against the [official rules and dictionary](https://www.asd-ste100.org/STE_downloads.html) before claiming it. If that audit is incomplete, record the limitation separately from the content review; a readability check does not establish full compliance.
