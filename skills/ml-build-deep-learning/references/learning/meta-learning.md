# Meta-learning for adaptation from a few new examples

## Starting point

If deployment includes adaptation from a few examples, define a task, its support observations and the separate query outcomes used for feedback. Reproduce the permitted adaptation procedure at evaluation.

## 4.7 Meta-learning for adaptation from a few new examples

With few examples per new task, consider both ordinary pretraining followed by adaptation and training explicitly for adaptation. The latter requires training tasks whose organization reflects how the model may use information on a new task.

Model-agnostic meta-learning (MAML) can proceed as follows. [Finn et al., 2017][finn-et-al-2017]

1. Within each training task, use one subset of data to take an adaptation step or steps.
2. Evaluate the adapted model on other data from the same task to form the objective.
3. Use that objective to train the shared initial parameters.

The target is performance **after the specified adaptation**. Define the within-task data split, adapting parameters, and how the outer objective updates the shared initialization. Differentiating fully through gradient updates involves second derivatives and can be costly in computation and memory. A first-order approximation omits these terms and changes the outer update direction. Record that choice.

Other meta-learning methods adapt without parameter updates. Prototypical networks form class prototypes by averaging the features of the few labeled examples and classify by distance to each prototype. Deliver the learned parameters and the exact procedure that uses the new task information. [Snell et al., 2017][snell-et-al-2017]

[finn-et-al-2017]: https://arxiv.org/abs/1703.03400
[snell-et-al-2017]: https://arxiv.org/abs/1703.05175
