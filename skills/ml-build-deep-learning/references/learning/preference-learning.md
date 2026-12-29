# Preference learning for ranking or generation

## Starting point

For paired preferences, distinguish a ranking score from the policy that will generate outputs. Specify the source and coverage of comparisons, the reference policy if used, and which objective and sampling policy define deployment.

## 4.5 Preference learning for ranking or generation

Consider preferences when supervision tells you which of two results is more suitable under the same condition.

- For ranking fixed candidates, use relation-based or ranking learning in [Section 3.2](contrastive-learning.md#32-contrastive-metric-and-relation-based-learning).
- To change what a model generates, specify how preferences should change output probabilities and how to limit changes to existing abilities.

Two procedures for changing a generator are common.

- **Learn a reward model, then update the generator with reinforcement learning.** A Kullback–Leibler divergence (KL) penalty relative to a reference model controls the extent of the change. This procedure needs an extra reward model and online sampling. [Ouyang et al., 2022][ouyang-et-al-2022]
- **Direct preference optimization (DPO)** constructs a generator objective directly from preferred and rejected outputs for the same condition, the trainable generator, and a reference model. It dispenses with separately training a reward model. The coefficient $\beta$ controls the strength of the constraint on deviation from the reference. Paired preference data alone does not establish that this generative procedure fits the task. [Rafailov et al., 2023][rafailov-et-al-2023]

Start with the behavior the preference expresses, its scope, and its relative strength. In original DPO the reference remains fixed during training. Use the updated generator for prediction.

[ouyang-et-al-2022]: https://arxiv.org/abs/2203.02155
[rafailov-et-al-2023]: https://arxiv.org/abs/2305.18290
