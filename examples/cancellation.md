# Can we trust the improvement from support tickets?

This example uses fictional records. No model has been fitted.

A team scores active subscriptions every Monday at 09:00. It wants to rank accounts by the chance of cancellation over the next seven days. The team reports a higher validation score after adding ticket text. Each row stores the latest version of a ticket.

| Time | Event | Known by Monday at 09:00? |
| --- | --- | --- |
| Sunday 16:00 | The customer opens a ticket about a billing error. | Yes |
| Monday 09:00 | The system scores the account. | This is the cutoff. |
| Tuesday 11:00 | The customer cancels. A support agent edits the ticket to say “cancelled and refunded.” | No |

## Ask the agent

> Use ml-workflow. We can afford one more comparison. Review the table above and recommend what to check first, what to compare and when we should reject the ticket feature. Give advice only.

## What should change the decision?

1. [Frame the target](../skills/ml-frame-problem/SKILL.md). Confirm who appears in Monday's list and how many accounts the team can contact. The score should reflect that decision. A cancellation risk score alone cannot tell us which customers would respond to a call.
2. [Audit the history](../skills/ml-audit-data/SKILL.md). Check whether the team can reconstruct the text that the scoring system could actually read at 09:00. A filter on the opening date leaves the Tuesday edit in the record.
3. [Choose the input](../skills/ml-prepare-data/SKILL.md). With version history, select the last version available by the cutoff. Without it, exclude the mutable text. A count of tickets opened before the cutoff may still be usable if creation times and visibility are reliable.
4. [Design the comparison](../skills/ml-design-validation/SKILL.md). Keep the same eligible accounts, prediction times, label windows and fitting budget for both models. Train only on outcomes already available at each training cutoff. Compare the baseline with the safe feature on later weeks. If the team can call 100 accounts, show how many cancellations each ranking captures in those 100 and how the difference varies by week.

If only the latest text exists, use the comparison for a feature whose history can be verified. If no safe feature can be constructed, keep the baseline and start collecting snapshots. A high score with Tuesday's edit cannot support the proposed Monday decision.
