# Establish design conditions

## Starting point

For a new predictor, establish what one prediction must return, which observations are available by that time and what changes at deployment. Use the project’s existing audit for coverage and label availability, its validation plan for evaluation units and important errors, and its approach for the agreed prediction procedure and resource limits. Carry forward only facts that bear on the open decision. A revised head with an unchanged task can start directly at its readout.

Apply hard output, information, interface and deployment requirements first. Among feasible candidates, use the strongest relevant project results. For a new model, aim for the best expected task performance within the budget. Identify the data variety, supervision and prior knowledge that justify trying one candidate first.

| Project evidence | Engineering starting point | What would change it |
| --- | --- | --- |
| Few independent entities or settings and a reliable relationship | Build in the relationship and share parameters where the same rule applies. | A necessary distinction disappears, or different cases require different mappings. |
| The relationship is useful but admits exceptions | Keep the supported structure and allow a trainable correction where exceptions can enter. | The correction cannot access the features that distinguish those cases. |
| Evidence for any particular relationship is weak | Compare simple feasible candidates whose assumptions differ on the open question. | Evaluation variation masks the difference, or accumulating coverage supports a stronger assumption. |
| Little labeled data and a compatible trained model | Start with its representation and a task readout or limited adaptation. | A readout on frozen features misses a needed capability, or the input interface cannot preserve it. |
| A working model has a measured limitation | Relax the particular constraint or add capacity where it addresses the failure. | A supervision or update problem explains the observed limitation. |

Use distinct entities, time periods and scenes as appropriate when judging coverage. Many correlated rows can describe little independent variation. For multiple outputs, inspect the valid supervision and its weight for each one. Separate a hard prior, such as a forbidden source of information, from a pattern the network should be allowed to learn exceptions to.
