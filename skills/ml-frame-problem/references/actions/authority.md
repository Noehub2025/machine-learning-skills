# 5. Separate authority to advise, decide, and act

## 5.1 Who may set the decision rule?

Check the governing specification, authorization records, or arrangements confirmed by the responsible party. **Who can set the trade-offs? Who approves the rule and changes to it? Who can decide an individual exception?** Different roles may hold these responsibilities. Risk management guidance calls for explicit responsibilities and oversight for people and systems. The applicable organizational arrangements determine actual authority. [43]

For an established rule, verify scope, version, input meaning, threshold, ties, and exceptions. Even at the same threshold, substituting an ordinal score for a probability or a risk under another action for risk under the original policy can change decisions. The person responsible for the rule must confirm that the new input preserves the intended meaning or approve a revision.

For an open rule, present benefits, harms, and who bears each to the person authorized to weigh them. Until a trade-off is approved, keep consequences separate and retain all binding limits. A default model threshold, past action frequency, or an available technical function cannot settle the choice. See [Chapter VI §5](../success/priorities.md#5-decide-which-losses-cannot-be-offset-and-what-constitutes-improvement) for formal success criteria and acceptable trade-offs.

## 5.2 Who can put a decision into effect at each step?

Ask **what happens if no one intervenes after this step**. If a recommendation requires explicit approval before anything proceeds, name the approver. If silence leads to automatic execution, identify the authority for that behavior, its scope, and the deadline for stopping it. These arrangements require different oversight. [3, 43]

| Step | Authority and responsibility to confirm |
|---|---|
| Provide evidence or advice | Who may receive, forward, or use it? May the system propose an action or only provide evidence? Can the recipient decline, correct, or request more information? |
| Apply an established rule | Does the system merely test a condition, or does satisfying it make a decision binding? Who may revise the rule, suspend it, or resolve conflicts? |
| Decide and approve | Who has final authority for an individual action? For preauthorized automatic decisions, which cases, amounts, periods, and exceptions does the authorization cover? |
| Submit and execute | Who can submit the operation and who can make it take effect externally? Which cases, parameters, and versions are approved? Who must reconfirm when scope changes or the basis for approval expires? |
| Stop, reverse, or compensate | Who can stop an action before it takes effect, reverse it afterward, or initiate compensation? Which effects are irreversible? Who takes over when confirmation is missing or compensation fails? |

Some platforms allow confirmation requirements for individual operations before a tool runs. Match confirmation to the specific operation as approved. Permission to generate parameters alone gives no authority to submit or execute. If the target, quantity, or a consequential parameter changes after approval, check whether the existing authorization covers the change. [44]

After an external effect occurs, distinguish undoing the change from taking a new compensating action. Concurrent work may make restoring an old value destructive to later valid changes. Even after full restoration, other recipients may already have acted on the intermediate result. [45] Update the delivery specification under [Chapter III §§5.1–5.2](../delivery/exceptions.md#51-distinguish-advice-submission-and-execution) with the scope of reversal, what an acknowledgment proves, and what the recipient must receive when status remains uncertain.

## 5.3 What can a human reviewer change?

Make human oversight concrete. Who can inspect the evidence, detect unsuitable inputs, reject advice, or choose another action? Do they have the time, information, and authority to do so while the decision can still change? Interaction research distinguishes dismissal from correction. Access to a display alone guarantees neither. [46]

If review occurs only after the action takes effect, specify which later steps reviewers can stop, what records they can correct, and which remedies they can initiate. People may have supplied essential information, screened exceptions, or limited the scale of action. Removing approval on individual cases can change who receives an action, when it occurs, and which outcomes enter the record. Reassess historical support under [§3](evidence.md#3-determine-which-questions-the-records-can-answer) even if the predictor, score, and threshold are unchanged.

Keep **advice, decision, execution, and outcome** separate in operational records. Someone may reject advice and still take the same action through another channel. An approved action may never occur. A receipt can establish a particular step. It cannot by itself establish that advice changed a decision or that the decision improved the outcome.

## Sources

[3] Parasuraman R, Sheridan TB, Wickens CD (2000). [A Model for Types and Levels of Human Interaction with Automation](https://doi.org/10.1109/3468.844354). *IEEE Transactions on Systems, Man, and Cybernetics – Part A: Systems and Humans*, 30(3), 286–297, Figure 2 and Table 1.

[43] National Institute of Standards and Technology (2023). [Artificial Intelligence Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1). NIST AI 100-1, GOVERN 3.2 and MAP 3.5.

[44] Amazon Web Services. [Get user confirmation before invoking action group function](https://docs.aws.amazon.com/bedrock/latest/userguide/agents-userconfirmation.html). *Amazon Bedrock User Guide*, configuring confirmation for each operation before invocation.

[45] Microsoft (2026). [Compensating Transaction Pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/compensating-transaction). *Azure Architecture Center*, concurrent changes and limits of compensation.

[46] Amershi S, Weld D, Vorvoreanu M, et al. (2019). [Guidelines for Human-AI Interaction](https://www.microsoft.com/en-us/research/publication/guidelines-for-human-ai-interaction/). *CHI ’19*, Table 1, Guidelines 8 and 9.
