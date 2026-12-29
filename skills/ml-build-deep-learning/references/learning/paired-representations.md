# Learn related representations without explicit negatives

## Starting point

When two views should share a representation without explicit negatives, define the view relation and how the method discourages a constant solution. Track the student, target or statistical constraints and identify the representation used downstream.

## 3.4 Learn related representations without explicit negatives

Consider these methods when two observations have a reliable pairing or predictive relationship and you want related features without explicitly using other examples as negatives. Address two requirements together.

1. What consistency or predictive relationship should hold between the observations?
2. What prevents all inputs from producing the same representation or losing distinctions needed for use?

Constant output satisfies a simple equality constraint. Preventing this collapse still leaves open which meanings or details the representation retains. Choose correspondences and information requirements that fit the use.

When a network generates reference features, specify the complete update procedure. For example:

- One network receives an observation and predicts reference features of a second observation.
- A second network produces those reference features.
- Gradients update the predicting network.
- A specified parameter average updates the reference network.

An **exponential moving average (EMA)** combines a fraction of the old parameters with a fraction of the corresponding current parameters at each update.

Bootstrap Your Own Latent (BYOL) combines an encoder, projection, an online-only predictor, stopped target-side gradients, and parameter averaging for the target encoder and projection. Averaging has a role within this procedure. By itself it provides no assurance that useful features emerge. [Grill et al., 2020][grill-et-al-2020]

The components can play different roles. SimSiam learned useful representations with shared parameters and no EMA. Removing the stop-gradient operation or the predictor led to collapse in the reported ablations. [Chen and He, 2021][chen-and-he-2021]

Another approach constrains variation and redundancy alongside consistency. Variance-Invariance-Covariance Regularization (VICReg) uses variance and covariance terms to discourage constant features and redundancy across dimensions. [Bardes et al., 2022][bardes-et-al-2022]

| Condition | Starting point | Reason or adjustment |
| --- | --- | --- |
| Positive pairs have a sound basis, and explicit negatives are undesirable. | Use a complete recipe that addresses consistency and collapse. | Removing negatives from a contrastive loss alone leaves the collapse problem unresolved. |
| Downstream use requires direction, state, or local detail. | Include that information in the choice of observations and targets. | Avoid enforcing invariance to a difference that must survive. |
| A local observation should predict features from another view. | Determine which target information the input can support. | If much is unpredictable, restructure the task or change the target's meaning. |
| You plan to remove a predictor, parameter averaging, or a representation constraint. | Explain how the new procedure defines the learning relationship and addresses collapse. | Removing components can change training in different ways. |

**Final use.** Transfer the encoder or representation the method specifies. Original BYOL keeps the online encoder. The other training modules leave this readout path. Continue training for the downstream task as required. Here the reference features emerge during training. A fixed teacher, discussed next, already has the ability to transfer.

[grill-et-al-2020]: https://arxiv.org/abs/2006.07733
[chen-and-he-2021]: https://arxiv.org/abs/2011.10566
[bardes-et-al-2022]: https://arxiv.org/abs/2105.04906
