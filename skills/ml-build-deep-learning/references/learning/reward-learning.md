# Learn decisions from the consequences of actions

## Starting point

For recorded actions, first decide whether training should reproduce expert choices or improve the expected cumulative reward. Expert choices can supply targets for imitation. To learn from consequences, identify the reward, how far ahead it matters, and whether the learner can collect new interactions.

## 4.6 Learn decisions from the consequences of actions

A **policy** selects an action from the available observations. The same recorded trajectories can support different learning objectives.

- **Imitate expert choices.** When the expert's action is the desired answer, start with [direct supervision](direct-supervision.md#starting-point) on the recorded observations and actions. If the learned policy reaches states poorly covered by the demonstrations, check whether an expert can label actions in those states. Dataset Aggregation (DAgger) uses this additional supervision. [Ross et al., 2011][ross-et-al-2011]
- **Improve cumulative reward using fixed records.** When rewards are recorded or can be derived from the trajectories and no new interaction is available, consider offline reinforcement learning. Check which actions the records cover in the states where the proposed policy would take them. Estimates for rarely observed actions can be unreliable enough to favor a poor policy. Choose an offline method that accounts for that uncertainty. [Levine et al., 2020][levine-et-al-2020]
- **Improve cumulative reward with new interactions.** If the learner can act in the environment, consider methods that use fresh observations and rewards. Proximal policy optimization (PPO), for example, collects trajectories with the current policy before updating it. [Schulman et al., 2017][schulman-et-al-2017]

When training uses an auxiliary network, such as one that estimates future returns, specify how each network is updated.

**Final use.** Execute the learned policy or specified decision procedure. Retain auxiliary networks, such as a value estimator, when that procedure reads them.

[schulman-et-al-2017]: https://arxiv.org/abs/1707.06347
[levine-et-al-2020]: https://arxiv.org/abs/2005.01643
[ross-et-al-2011]: https://proceedings.mlr.press/v15/ross11a.html
