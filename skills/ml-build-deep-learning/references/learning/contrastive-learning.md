# Contrastive, metric, and relation-based learning

## Starting point

Define which pairs should be close and why the chosen comparisons teach the downstream distinction. Specify the candidate pool, what counts as a negative, how features are produced and which branch receives gradients. Queue entries keep their stored values until eviction.

## 3.2 Contrastive, metric, and relation-based learning

Use this family when reliable correspondence, similarity, or relative ordering can supervise a representation or matching function. Distinguish two uses.

| Purpose | Training requirement | Use of the result |
| --- | --- | --- |
| Retrieval, matching, or identification is the final task. | Give a correct match an appropriate score relative to competing examples. | Retain the specified representations and scoring function for prediction. |
| The representation is for a later task. | Define a discrimination problem whose targets come from the data. | Transfer the encoder and required features, then train on the actual task. |

For pretraining, explain why the discrimination problem might teach information the downstream task needs, as in [Section 2](choose-learning-procedure.md#2-design-a-learning-procedure-for-the-task-and-conditions).

### Define the relationship before choosing the objective

A **query** is the example for which a match is sought. A **positive** should match it under the selected relationship. A **negative** is an example the training task asks the model to distinguish from it. Positives and negatives form the **candidate set** for that query. Identity, class, pairing records, or the way examples are constructed can define the relationship.

| Condition | Starting point | Reason or adjustment |
| --- | --- | --- |
| The task distinguishes individual identities or objects. | Define matches by identity or object. | Two same-class items may represent different identities. |
| Same-class items should have similar representations. | Use class membership to define relationships. | Preserve within-class differences when states or instances must still be distinguished. |
| A query has several correct answers. | Decide whether all must be supported or any acceptable answer suffices. | Raising the total score of the positive set can favor a few easy answers. |
| Different transformations of the same image train the representation. | Choose the changes and extent of correspondence from the abilities in [Section 2](choose-learning-procedure.md#2-design-a-learning-procedure-for-the-task-and-conditions). | Revise crops, color changes, or other transformations when they alter important cues. |
| Data contain duplicates, synonyms, or additional correct matches. | Incorporate known matches into the target. | Avoid pushing apart items the final application should match. |
| Only pairwise similarities or relative preferences are available. | Use a pairwise or ranking objective consistent with them. | Such evidence need not imply one unique correct candidate. |

Supervised contrastive learning can define several positives by class. Giving each positive its own contribution by summing outside the logarithm differs from requiring collective support for the positive set by summing inside it. The former performed better in the authors' experiments. [Khosla et al., 2020][khosla-et-al-2020]

Treating other examples provisionally as negatives is a modeling assumption. It does not require an independent negative label for each pair. Reconsider the assumption if many additional matches occur in the data.

### Turn the relationship into scores and targets

For reliable one-to-one matches, start with cross-entropy over a candidate set. Encode the query and candidates, score their matches, and increase the probability of the correct match relative to the others. This form is commonly called InfoNCE, a noise-contrastive estimation objective. [van den Oord et al., 2018][van-den-oord-et-al-2018]

Specify the following together.

- **Score and normalization.** Choose whether matching depends on direction, distance, or vector magnitude according to the actual application.
- **Multiple positives.** Give each required answer a learning signal when all must be supported. If any acceptable answer suffices, design the target accordingly.
- **Candidate set.** Its sources and composition define the comparisons the model learns to make and affect the proportion of false and easy negatives.
- **Temperature.** Some methods divide scores by a positive number, the temperature, before applying softmax. It changes the concentration of probabilities and the resulting learning signal. Carry it over with the similarity, normalization, and candidate construction of a suitable recipe.

### Choose updates that fit how candidate features are computed

The current network can encode and train candidates in the same batch. Reusing candidates from previous batches requires a way to reconcile old and current representations.

MoCo stores earlier candidate representations in a queue, allowing the candidate count to differ from the current batch size. Gradients update the query encoder. A moving average of the query encoder's parameters updates the key encoder. New keys come from this slowly changing encoder. Keys already in the queue retain their values until eviction. This arrangement is worth considering when the contrastive task calls for a large candidate set and reuse of recently computed features. [He et al., 2020][he-et-al-2020]

Decide where to apply the objective. Constraining a projected representation leaves other intermediate features free to carry different information. In SimCLR, augmentation combinations and nonlinear projection mattered. The features before projection worked better on the downstream tasks studied than the projected features. [Chen et al., 2020][chen-et-al-2020]

**Training and use.** Specify branch gradients, parameter sharing, and the update of historical candidates. For retrieval, retain the prescribed representation and score. For pretraining, pass on the encoder or features the downstream task needs. Keep the projection head if the selected readout uses it. A task that needs local features can read them even if the pretraining loss used a global vector.

[he-et-al-2020]: https://arxiv.org/abs/1911.05722
[khosla-et-al-2020]: https://arxiv.org/abs/2004.11362
[van-den-oord-et-al-2018]: https://arxiv.org/abs/1807.03748
[chen-et-al-2020]: https://proceedings.mlr.press/v119/chen20j.html
