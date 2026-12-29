# Save findings and correct their uses

## Preserve the answer

Keep an existing format. Update the relevant note or create one for a distinct question. Give the answer and limits. Link project records and exact sources beside claims, including versions, code commits and local originals. Separate findings from inference. For a method give required inputs, mechanism, implementation work, untested assumption and next action or reason to defer. Link runs in place. A saved proposal has no approval status.

Use the [layout](../assets/topic-note.md) only if needed. For other questions consult the matching [note content](research-notes.md#record-the-information-needed-to-use-the-answer).

## Save the note before its index

Write the note first. Preserve existing formats, including Markdown. Add only used notes. For new entries or unclear fields follow the [index template](../assets/research-index.yaml). Replace placeholders. Use plain values without aliases. Verify paths and restrictions. Reread and merge concurrent edits. Helpers do not update indexes. Exclude secrets and retained originals from routine publication.

## Correct a conclusion

Compare the affected claim and reasoning with new evidence or conditions. Obtain missing project facts from records. Revisit sources only for consequential gaps or unassessed changes. Synthesize unresolved connections. Revise answers, reasoning, and reuse conditions together. Show restrictions beside the answer and retain valid alternatives. Keep the replaced conclusion and reason when they prevent repeated work. Even a change of interpretation can require notices.

## Notify confirmed dependent records

For changed or narrowed conclusions, follow links and search notes, plans, configuration rationale, and experiment records by path, claim, or method. Confirm dependence on the changed part; matching names is insufficient. Update affected research claims. Mark each dependent plan or decision record with the affected choice, unresolved condition, and corrected finding. Repair misleading index entries. The correcting task owns these notices.

Preserve unaffected conclusions and past measurements. Return affected locations and pending judgments for development to resolve. Keep uncertain uses explicit. Leave implementation and experiments to the caller.

## Register the collection when needed

After saving the note and index, add any missing pointer in the existing project guide. On first shared-store saving or a missing root pointer, preserve the root format and repair or add one research-index pointer, not individual topics. If the root index is absent, create only:

```yaml
records:
  - question: "Where are reusable research findings?"
    read_when: ["External evidence is needed."]
    path: "research/index.yaml"
```

Paths are relative to their index. Reopen the root only for pointer repair or an affected plan's entry. Standalone stores need no root. Do not create empty task records or migrate collections.
