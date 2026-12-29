# Transfer an existing ability by distillation from a fixed teacher

## Starting point

Use a fixed teacher when its predictions or features encode an ability the student should retain. Match inputs and target meanings, choose a temperature or feature mapping for that signal, and verify the delivered student on the intended task.

## 3.5 Transfer an existing ability by distillation from a fixed teacher

Choose distillation when a suitable model or ensemble exists but deployment needs a smaller, faster, differently structured model or one with different inputs. The existing model that supplies targets is the **teacher**. The model learning from them is the **student**. Decide what should transfer.

| Ability to transfer | Starting point | When to adjust |
| --- | --- | --- |
| Final task decisions | Transfer task outputs and retain available ground-truth label supervision. | Outputs cannot express a specifically required intermediate ability. |
| Relative judgments across classes | Use soft target distributions where suitable. | The teacher is overconfident or unreliable, or the target exceeds student capacity. |
| A particular intermediate representation | Match features with corresponding meanings. | Coordinates, granularity, or meaning differ. |
| Relationships among examples | Transfer similarities, distances, or other relationships. | Elementwise feature matching lacks a defensible correspondence. |

Soft targets convey class relationships beyond a hard label. Ground truth and teacher targets can train the same student. When softening class probabilities, give teacher and student the same temperature $T$. In the high-temperature approximation, gradients from the soft-target term shrink roughly as $1/T^2$. The original method multiplies that term by $T^2$ to maintain its scale relative to the ground-truth term. Changing only one probability transformation, or changing temperature without adjusting the weight, changes the relative influence. [Hinton et al., 2015][hinton-et-al-2015]

**Training.** Keep teacher parameters fixed. The teacher supplies the agreed outputs or features. The student predicts from inputs available at deployment and updates from losses that express the intended transfer.

- Assess the teacher's task fit separately from its size.
- Matching feature widths do not establish corresponding coordinate meanings.
- If the teacher uses information the student can neither observe nor infer, change the target or prediction meaning to reflect what the student can reproduce.
- If some teacher behavior conflicts with task requirements, limit the transfer and retain constraints from reliable supervision.

**Final use.** Keep the student and all modules on its prediction path. Remove modules that served only to align features during training.

[hinton-et-al-2015]: https://arxiv.org/abs/1503.02531
