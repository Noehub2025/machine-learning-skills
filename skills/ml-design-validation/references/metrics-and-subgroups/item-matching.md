# Score Items and Relationships

Use this guidance when scoring sets of items, relationships, or trees requires defining correspondence and complete-item correctness. The target items supplied for evaluation are the reference items. Compare the final items or relationships, regardless of whether the model produced labels, a serialized sequence, or construction actions. Preserve an established evaluator when it already resolves these decisions.

## Establish correspondence and correctness

When predictions refer to fixed input items, align those items first, then compare their required attributes and relationships. If models use different units, convert or align their outputs to common input identities before comparison; equal array positions alone do not establish correspondence. For relationships, both endpoints must refer to the same underlying items. Otherwise, match the returned items within each input before counting correct, extra, and missed items.

Establish [what can be evaluated](define-and-verify-evaluation.md#establish-what-can-be-evaluated). Some exclusions depend on matching a prediction to an item whose attributes are only partly known; preserve that step before excluding it. [Partial-label matching][relationships]

For exact matching, represent each item by all attributes and relationships that must agree. Match complete items, not each attribute independently. For a single continuous span, compare its start, end, and required type together. [Span evaluation][spans]

For an item made of several spans, compare every component span and the relationships required by the target definition. Different internal spans can share the same outer boundaries, so those boundaries alone do not identify the complete item. [Complete span representations][span-components] If correctness includes a relationship between items, compare its endpoints and relationship type together. [Relationship evaluation][relationships]

If each reference item represents one distinct target, use one-to-one matching: each prediction and reference item can participate in at most one match. A duplicate prediction cannot earn another correct item from the same reference item. Keep the duplicate-removal rule used to produce the final output; do not remove duplicates only to improve evaluation.

If a distance or overlap tolerance replaces exact equality, specify which pairs qualify and how competing matches are resolved. Preserve matching order and tie rules: confidence-ordered matching and an assignment that maximizes matches can produce different counts. For image objects, use [Match detected objects](spatial-scores.md#match-detected-objects). Do not apply one-to-one matching unchanged when one reference item represents several targets. [Detection matching][detection]

## Score the final items or relationships

For one required decision per fixed input item, report the fraction whose required attributes agree, including the relationship endpoint and type when both matter. This requires the same evaluated items across models. When predicted and reference items can be missing or extra, use matching counts: a matched item is a true positive (TP), an unmatched prediction is a false positive (FP), and an unmatched reference item is a false negative (FN). A wrong required attribute can cause both a false prediction and a missed target. Scoring only matched items omits these failures.

Precision is the fraction of returned items that are correct; recall is the fraction of required items recovered. Use F1 when both types of error should affect selection:

\[
P=\frac{TP}{TP+FP},\qquad R=\frac{TP}{TP+FN},\qquad F_1=\frac{2TP}{2TP+FP+FN}.
\]

Use [result-set aggregation](aggregation.md#aggregate-result-sets) when deciding between per-input scores and pooled counts, including empty-set treatment. If the whole structure must be correct, also report the fraction of complete answers satisfying every required condition; correct individual relationships do not establish a valid complete structure. [Item scoring][spans]

[spans]: https://spacy.io/api/scorer#score_spans
[relationships]: https://storage.googleapis.com/openimages/web/evaluation.html
[detection]: https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py
[span-components]: https://aclanthology.org/2021.acl-long.451.pdf
