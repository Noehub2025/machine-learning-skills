# Train local conditional predictions that compose into a sequence

## Starting point

For sequential generation, define the prediction order, visible prefix, target shift and stopping rule. Match training masks to inference. Compare the consequences of conditioning on known prefixes in training and generated prefixes in use.

## 3.8 Train local conditional predictions that compose into a sequence

Use autoregressive prediction when outputs have ordered parts and earlier results can condition later ones, or when a suitable autoregressive model has already been selected. For example, an autoregressive probability model factorizes a complete prediction as

$$
p_\theta(y\mid x) = \prod_{t=1}^{T} p_\theta(y_t\mid x,y_{<t}).
$$

Here $x$ is the conditioning input, $y=(y_1,\ldots,y_T)$ the full target, $y_t$ its item at position $t$, $y_{<t}$ its prefix, $T$ the target length, and $\theta$ the model parameters.

**Starting point.** Train each valid position on the true prefix from the data. This is **teacher forcing**. For the factorization above, it gives maximum-likelihood training. [Sutskever et al., 2014][sutskever-et-al-2014]

| Requirement | Training arrangement | Purpose |
| --- | --- | --- |
| Learn to respond to the condition. | Supervise the response positions. | Align the objective with the conditional task. |
| Also learn to model the conditioning content. | Add an explicit objective for it. | Express the additional ability in training. |
| Output lengths vary. | Define valid positions and the unit of aggregation. | Control contributions from sequences of different lengths. |
| Learn under conditions created by the model's own outputs. | Specify how to produce those conditions and what justifies the targets there. | Train the required closed-loop behavior. |
| The objective uses whole-sequence outcomes, preferences, or discrete choices. | Choose a learning procedure compatible with that objective. | Train parameters for the complete requirement. |

Training exclusively on true prefixes and predicting from self-generated prefixes exposes the network to different conditioning distributions. This is called **exposure bias**. Scheduled sampling, for example, replaces some true prefix values with predictions. It can reduce the discrepancy in prefix exposure, but the new condition changes the problem. Establish whether the original target remains appropriate there. [Bengio et al., 2015][bengio-et-al-2015]

**Final use.** Decode one item at a time, using previous outputs as conditions. For pretraining, connect the model to downstream training as specified in [Section 2](choose-learning-procedure.md#2-design-a-learning-procedure-for-the-task-and-conditions). See Section 4 for methods that use sequence-level preferences or action rewards.

[sutskever-et-al-2014]: https://arxiv.org/abs/1409.3215
[bengio-et-al-2015]: https://arxiv.org/abs/1506.03099
