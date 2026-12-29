# Coarse supervision and unknown correspondence

## Starting point

When labels describe a collection or a sequence with unknown internal correspondence, specify the allowed assignments and aggregate over or match them. Check whether a shortcut can satisfy coarse labels while giving wrong local predictions.

## 3.7 Coarse supervision and unknown correspondence

Use this guidance when the labels do not correspond directly to every fine-grained prediction, but a set, allowable class range, or alignment provides supervision. Distinguish coarse information in a label from known target content whose correspondence to predictions is unknown.

| Available information | Training task | Ability and limitation |
| --- | --- | --- |
| One label describes a group. | Form a group prediction from its members and train it with the group label. | This supervises group judgments. Individual judgments need further evidence. |
| The true class belongs to a coarse class or allowed set. | Supervise the allowed outcomes, for example their total probability. | Constrain the class range while leaving the unknown fine class unspecified. |
| Target objects are known but output slots have no fixed order. | Match predictions to targets, supervise the matches, and define unmatched predictions. | Return an object set. Ground-truth matching is used during training. |
| A sequence is labeled but local alignment is unknown. | Define a sequence objective over alignments consistent with the task assumptions. | Learn the sequence prediction and supply its decoding rules. |
| Only some positions have labels. | Supervise reliable positions and treat others according to the chosen method. | Keep unlabeled positions distinct from negatives. |

Multiple-instance learning can aggregate member representations into a set prediction and train it with the set label. [Ilse et al., 2018][ilse-et-al-2018]

For unordered objects, matching assigns predictions to targets. The subsequent loss trains the matched predictions. The Detection Transformer (DETR) gives unmatched predictions a “no object” target. Gradients through the discrete assignment itself are unnecessary. [Carion et al., 2020][carion-et-al-2020]

Connectionist temporal classification (CTC) defines an objective over multiple alignments. Its collapse rule merges consecutive repeated labels along a path and removes blanks to obtain the target. Alignment is monotonic. The input length must at least equal the target length plus the number of adjacent repeated target labels, because identical neighboring target labels require an intervening blank. These rules limit the unknown correspondences it can represent. [Graves et al., 2006][graves-et-al-2006]

**Training and use.** Update the prediction network through the chosen aggregation, the post-matching loss, or the sequence objective. Keep the corresponding set, object, or sequence prediction path. If deployment requires finer decisions than the labels supply, retain the explanation of what additional evidence supports them from [Section 2](choose-learning-procedure.md#2-design-a-learning-procedure-for-the-task-and-conditions).

[ilse-et-al-2018]: https://proceedings.mlr.press/v80/ilse18a.html
[carion-et-al-2020]: https://arxiv.org/abs/2005.12872
[graves-et-al-2006]: https://www.cs.toronto.edu/~graves/icml_2006.pdf
