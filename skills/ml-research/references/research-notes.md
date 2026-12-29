# Save Research That Another Task Can Reuse

Select the section needed to judge reuse, update a changed conclusion, or create a usable note and index. An adequate answer under unchanged conditions needs no record redesign. Return the relevant answer and note location to [the requesting task](../SKILL.md#save-the-useful-finding-and-return-to-the-task).

## Read the relevant answer and judge whether it still applies

Use the research index's questions and reading conditions to select notes for the current task. Read their answers, supporting reasoning, and conditions. If the indexed notes do not answer the question, search note names and headings for the task, method, or operation before starting another investigation. The index can omit notes that have not yet been used or added. [Targeted retrieval][context]

Compare the conditions supporting the part you need with the current task. Use supplied facts and linked task, data, or decision records; consult the root project index only to locate a missing relevant record. For a method recommendation, these conditions may include required information, supervision, or resources. For a software operation, check the relevant release and configuration. Reuse an answer when those conditions still hold and it answers the question. Identify an unresolved project fact instead of repeating data inspection or inferring it from a paper. A research-based proposal remains a proposal unless a linked project result establishes its effect.

If a changed condition or new evidence could alter the answer, use [targeted updates](#update-only-the-conclusions-affected-by-a-change) to judge the affected claim. Carry forward findings whose conditions still apply.

The source-check date records when supporting material was last inspected; it does not set an expiry date. A request for current software behavior or evidence of a relevant change can require rechecking. Merely opening a note in a later task does not. When existing findings suffice, return their answer and note location. Keep the note and its inspection date unchanged. If an existing index omits the note just used, add its entry under the [index rules](#create-and-maintain-the-research-index).

## Update only the conclusions affected by a change

For a changed conclusion, follow [correction](save-findings.md#correct-a-conclusion) and the notices for confirmed uses. Preserve unaffected findings.

## Record the information needed to use the answer

Use the [common saving rules](save-findings.md#preserve-the-answer) once. Read only the rows for unanswered questions. Combine relevant details without repeating evidence.

| Question being answered | Information to retain |
| --- | --- |
| What explains a domain observation or makes information useful for prediction? | How the observation is produced, the relationship that makes it useful, and the conditions under which that relationship holds. Distinguish an observed association from a supported mechanism. Explain how project observations could supply the relevant information. |
| Which method is a practical candidate? | The capability supplied, supporting evidence, required inputs and supervision, and consequential implementation or resource costs. Preserve why the next action is reuse or exploration. For an idea deferred rather than rejected, retain the condition that would make it worth revisiting. |
| How does a method work, or can it be adapted? | How inputs, representations, computation, training signals, and outputs connect where relevant to the question. Distinguish an adaptation demonstrated in the sources from a proposed direction for this project. Retain the reason for that direction and its unresolved assumption. |
| What does a software interface or model release support? | The exact release, relevant operation, inputs, outputs, configuration, and limits. Distinguish documented behavior, behavior inferred from implementation, and anything actually executed. Include a command or example only when it helps perform the operation. |
| Does a reported performance or efficiency result support this use? | The measured result, comparison, data, metric, training or execution conditions, and differences that affect its applicability. State which comparison the evidence supports and what still requires project measurement. |
| What becomes clearer or possible by connecting research findings? | The explanation, technical choice, revised question, or proposed direction; the evidence and reasoning behind it; and what follows for the task. Retain the function and relationships supporting a proposed transfer, or the resource and benefit ranges supporting an investment choice, when relevant. Distinguish research-based hypotheses from observed project effects, and preserve the unresolved condition that could change the conclusion. |

For other questions, retain the reasoning needed to act on the answer. Omit unrelated experiments and comparisons.

## Write or update the topic note

For a new topic, name the file after its subject. Use an existing format or adapt the [template](../assets/topic-note.md). Combine headings for short notes. Cite the inspected arXiv revision and permanent links to code lines. Include a relative link and version for saved originals. [arXiv versions][arxiv-versions], [Permanent code links][code-links]

## Create and maintain the research index

Use [the note index procedure](save-findings.md#save-the-note-before-its-index) when adding an entry or changing its scope.

## Register research in the shared project index

Use [registration](save-findings.md#register-the-collection-when-needed) only for the first save or a missing pointer.

[arxiv-versions]: https://info.arxiv.org/help/arxiv_identifier.html
[code-links]: https://docs.github.com/en/repositories/working-with-files/using-files/getting-permanent-links-to-files

[context]: https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents#context-retrieval-and-agentic-search
