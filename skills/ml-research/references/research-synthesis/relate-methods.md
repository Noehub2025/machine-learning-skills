# Relate Methods by Their Functions and Dependencies

Use with [shared synthesis](../synthesize-findings.md) to distinguish equivalent operations, alternatives, and useful combinations. The connection may suggest a direction that no individual paper proposes.

## Establish the relevant functions and dependencies

Compare information used, computation or learning, and the role of its output. Across domains, map functional relationships even when names or data types differ. When notation obscures correspondence, use common terms while preserving definitions. Establish equivalence under explicit conditions; retain differences in computation, approximation, and required information.

Trace dependencies: an input's meaning, scale, and accompanying information; a learned representation's objective; or shared influence on the same representation or training process. Components can interact without directly passing outputs.

## Derive technical choices from the relationship

For alternatives serving the same function, determine what changes the available information, possible result, or cost. Check whether substitution preserves required conditions or forces other changes; include those changes in its cost. Use inspected results to state when each alternative is preferable.

For combined use, trace how each operation changes information, constraints, or learning behavior the other relies on. It may enable the other, suppress needed information, conflict with its requirements, or repeat its effect. Explain the resulting capability, required coordination, or unnecessary cost. Select relevant relationships, not a fixed checklist.

A derivation can establish a valid substitution without establishing a benefit. Explain what would improve and assess evidence for that effect. Separate results do not establish joint gains; a mechanism can still justify exploration with the expected interaction explicit. Inspect joint results when available. For an unresolved consequential connection, use [further reading](../synthesize-findings.md#read-further-only-for-the-connection-that-matters).

Return the technical choice, its supporting relationship, and conditions that could change it to [the conclusion](../synthesize-findings.md#return-a-useful-insight-and-preserve-its-reasoning).
