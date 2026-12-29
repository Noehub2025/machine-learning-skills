# Score Spatial Regions and Detected Objects

Select guidance by what the prediction must get right: which pixels or voxels belong to each class, where their boundaries lie, or which individual objects are present. Use [Panoptic segmentation](#panoptic-segmentation) when the task needs class labels across the image and separate identities for individual objects. Keep the scored unit explicit: pixels or voxels for class regions, individual objects for detection.

For predicted region \(A\) and annotated region \(B\), intersection over union (IoU), also called the Jaccard index, is

\[
\mathrm{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|}.
\]

Here \(|\cdot|\) measures area or volume; binary masks use pixel or voxel counts. Two empty regions make the ratio undefined. Preserve the evaluator's empty-case convention.

## Segmentation overlap

IoU and Dice measure region overlap, penalizing extra and missing pixels or voxels. Use them when evaluation needs agreement in region membership, as in semantic segmentation. Correctly excluded background does not increase either score, which is useful when background dominates the image.

For the regions defined above,

\[
\mathrm{Dice}=\frac{2|A\cap B|}{|A|+|B|},\qquad
\mathrm{Dice}=\frac{2\mathrm{IoU}}{1+\mathrm{IoU}}.
\]

Both are higher-is-better. For each mask pair with nonzero denominators, they give the same ordering. Neither measures an additional kind of error, and small foreground regions alone do not justify choosing Dice over IoU. [Related overlap metrics][metrics-reloaded]

Either IoU or Dice is suitable for region overlap. As an engineering starting point, use IoU for general semantic segmentation and Dice for medical organ or lesion segmentation. These choices follow common evaluation conventions and make results easier to compare and communicate within each field; they do not mean that either metric measures overlap better. [Scene-segmentation evaluation][semantic], [Medical-segmentation evaluation][nnunet-selection]

Decide which images and classes should contribute equally. Calculate scores per image and average when each image should have equal weight. Pooling intersection and denominator counts across images instead gives larger regions more influence: IoU weights images by their union size; Dice weights them by the sum of predicted and annotated sizes. Use mean intersection over union (mIoU) for equal class weighting:

\[
\mathrm{mIoU}=\frac{1}{K}\sum_{k=1}^{K}\mathrm{IoU}_k,
\]

where \(K\) is the number of included classes. Average class Dice scores in the same way for mean Dice. Fix the class list, background inclusion, ignored pixels, and empty-class rules. [Class aggregation][semantic]

Choose one primary overlap metric before comparing candidates. Report both when comparisons with existing results need the other metric. Their separately averaged scores can rank candidates differently, so calculate each metric before averaging; do not convert an averaged IoU into mean Dice. If precision or recall is required, count pixels or voxels of the evaluated class.

If correctness requires a boundary to stay within a specified distance, add [Boundary accuracy](#boundary-accuracy). Both overlap metrics can penalize the same displacement more for a small region than a large one. Neither establishes that a position tolerance was met. [Overlap limitations][metrics-reloaded]

Report overlap separately on images containing the class, retaining missed regions. On images without that class, report predicted foreground and the number of affected images. Define the score for two empty masks; many correctly empty images can otherwise hide poor segmentation of present targets. Merging all objects of a class into one mask does not evaluate whether individual objects were separated correctly.

## Boundary accuracy

Use boundary metrics when a segmentation can cover most of the correct region yet place parts of its contour too far from the annotation. Select the metric according to whether average displacement, large local errors, or compliance with a position tolerance matters. Evaluate each required class or matched object separately.

Let \(S_A\) be the predicted boundary and \(S_B\) the annotated boundary, both nonempty. For a point \(a\) on the predicted boundary, its shortest Euclidean distance to the annotated boundary is

\[
d(a,S_B)=\min_{b\in S_B}\|a-b\|_2.
\]

Calculate these distances from prediction to annotation and from annotation to prediction. The reverse distance \(d(b,S_A)\) starts at point \(b\) on the annotated boundary. Compute distances in the task's units. For physical distances, scale each coordinate axis by its pixel or voxel spacing before calculating distance; do not use one average spacing when axes differ. Fix boundary extraction and sampling across candidates.

For a 2D contour, each boundary element represents a length; for a 3D surface, it represents an area. On the predicted boundary \(S_A\), \(w_a\) is the length or area represented by element \(a\), and \(W_A=\sum_{a\in S_A}w_a\) is the total boundary length or surface area. On the annotated boundary \(S_B\), \(w_b\) is the length or area represented by element \(b\), and \(W_B=\sum_{b\in S_B}w_b\) is its total. Each element's location supplies the point used for its distance calculation. Some evaluators instead give every sampled point a weight of one; then \(W_A\) and \(W_B\) count points. Preserve the evaluator's weighting convention. [Boundary representation and spacing][surface-metrics]

| Required assessment | Metric and selection condition |
| --- | --- |
| Overall contour placement matters, and isolated large errors are checked separately if required. | Average symmetric surface distance (ASSD) measures the mean distance between boundaries; lower is better. A low average does not rule out large local errors. |
| Detect large local deviations without letting a few extreme boundary points dominate the score. | 95th-percentile Hausdorff distance (HD95); lower is better. If even one excessive deviation is unacceptable, check the maximum Hausdorff distance instead. |
| Boundary shifts within an agreed tolerance are acceptable; larger shifts count as errors. | Surface Dice at tolerance \(\delta\); higher is better. Choose and apply the tolerance as described below. |

A pooled, weighted ASSD combines distances from both boundaries. Multiply each distance by the length or area it represents, add those contributions, and divide by the combined boundary length or area:

\[
\mathrm{ASSD}=\frac{\sum_{a\in S_A}w_a d(a,S_B)+\sum_{b\in S_B}w_b d(b,S_A)}{W_A+W_B}.
\]

With unit weights, the pooled formula averages all sampled distances from both boundaries. Some evaluators first calculate a mean distance for each direction, then average those two means with equal weight. Pooling gives more influence to the boundary with greater total weight; averaging the two means gives each boundary equal influence. Preserve the required convention. [Pooled surface distances][assd], [Directional area-weighted distances][surface-code]

For HD95, the following convention calculates the 95th percentile separately for prediction-to-annotation and annotation-to-prediction distances, then takes the larger value:

\[
\mathrm{HD95}=\max\left\{Q_{0.95}\bigl(d(S_A,S_B)\bigr),Q_{0.95}\bigl(d(S_B,S_A)\bigr)\right\},
\]

Here \(d(S_A,S_B)\) is the collection of prediction-to-annotation distances; \(d(S_B,S_A)\) contains the reverse distances. \(Q_{0.95}\) is the distance at or below which 95% of the collection's weight falls. Keep the percentile at 95 for HD95; changing it changes the metric. Some evaluators combine both distance collections before taking one percentile. Preserve the required convention. HD95 can leave the most extreme errors above its reported value. [Robust Hausdorff calculation][surface-code]

For \(I(E)=1\) when condition \(E\) holds and zero otherwise,

\[
\mathrm{SurfaceDice}_{\delta}=\frac{\sum_{a\in S_A}w_a I(d(a,S_B)\le\delta)+\sum_{b\in S_B}w_b I(d(b,S_A)\le\delta)}{W_A+W_B}.
\]

For each boundary element, count its length or area in the numerator only if its nearest point on the other boundary is at most \(\delta\) away. Apply this in both directions. Surface Dice measures the fraction of boundary within tolerance; region Dice measures foreground overlap. [Surface Dice definition][surface-code]

Choose \(\delta\) before comparing models:

- Keep a benchmark's specified tolerance. Otherwise, use the largest boundary displacement that the intended use accepts, in the same units as the distances.
- If the aim is agreement within normal annotation variation, obtain independent annotations of representative cases. For each class, calculate nearest-boundary distances between annotators in both directions and pool them across cases. Their 95th percentile is a published starting choice for \(\delta\); check that the resulting tolerance is acceptable for the task. Do not estimate it from model errors. [Annotation-based tolerances][surface-tolerance]
- If neither an accepted position error nor annotation evidence is available, report ASSD and HD95 while resolving the tolerance. Do not assume that one pixel or one millimeter is acceptable for every task.

Classes can have different tolerances, but use the same class-specific values for every candidate. Increasing \(\delta\) can only increase or preserve a fixed prediction's Surface Dice. If several tolerances remain plausible, report each separately; do not choose the one that makes a preferred model win.

An empty prediction or annotation has no boundary for these distance calculations. Report missing or false regions and retain the evaluator's explicit empty-case rule. Do not discard those failures when averaging boundary scores. For object-level evaluation, retain detection results too: distances on matched objects alone omit missed objects.

## Match detected objects

Each detection represents one object, usually as a bounding box or a separate mask for that object. Use an IoU threshold for matching when a correct detection must cover the object's extent sufficiently well. If only the object's position matters, or annotations supply only points, use a specified distance or point-in-region rule instead. Preserve a required evaluator's matching criterion. [Localization criteria][metrics-reloaded]

Match predictions to annotated objects in the same image under the evaluator's class and location rules. An IoU threshold sets the minimum required overlap. Preserve matching order, duplicate handling, and ignored annotations. Under one-to-one matching, one annotated object can account for only one correct detection. When classes or regions are not fully annotated, establish [what can be evaluated](define-and-verify-evaluation.md#establish-what-can-be-evaluated) before counting unmatched predictions as errors.

For bounding-box evaluation, compute IoU between boxes. For instance segmentation, compute IoU between individual object masks. Box average precision and mask average precision evaluate different regions; a good enclosing box does not establish an accurate mask. Keep object identities instead of merging masks of the same class. [Box and mask evaluation][coco]

Calculate detection precision and recall from object matches. A correctly matched predicted object counts as a true positive. An unmatched prediction counts as a false positive; an unmatched annotated object counts as a false negative. Apply the evaluator's exclusions and zero-denominator rules. [Matching implementation][detection]

## Detection scores and confidence

Average precision (AP) summarizes precision as the confidence cutoff changes and recall increases. It rewards finding real objects and assigning higher confidence to correct detections than to false detections. Use it to compare these behaviors across cutoffs. First apply [Match detected objects](#match-detected-objects). For each class, sort evaluated detections across images by confidence from highest to lowest, retaining their matching results. Lowering the cutoff includes more predictions and gives another precision-recall pair. Calculate AP from this curve using the evaluator's interpolation and averaging rules.

Mean average precision (mAP) averages class AP values. Use it to give the included classes equal influence in the detection score. At each required IoU threshold, recalculate matching and AP. The confidence cutoff controls which predictions are retained; the IoU threshold controls the location agreement needed for a match.

| Required comparison | Calculation |
| --- | --- |
| Check how performance changes when tighter box or mask overlap is required. | AP50 uses IoU 0.50; AP75 uses the stricter 0.75 threshold. Keep the included classes explicit. |
| Reproduce a benchmark requiring COCO-style detection scoring. | AP@[.50:.05:.95] averages AP over ten IoU thresholds from 0.50 through 0.95, in steps of 0.05, and over the included classes. |
| Each image can retain at most a fixed number of detections. Measure the proportion of annotated objects found among the retained detections. | Average recall (AR) at a maximum detection count uses the highest-confidence predictions allowed by that cap, then averages recall over the specified IoU thresholds and classes. |

For a prescribed benchmark, retain its thresholds, class averaging, and detection caps. Without a prescribed overlap threshold, start by reporting AP50 and AP75. Check whether matches near those thresholds locate objects accurately enough for their intended use; fix the primary threshold from that requirement, not the highest AP. IoU has no universal conversion to position error because object size and shape affect it. [AP and AR definitions][coco]

Set the maximum to the number of detections the system can retain. Specify whether it applies across all classes in an image or separately to each class.

Report required object sizes separately; do not transfer pixel-area cutoffs across different resolutions or physical scales.

Do not choose an implementation from the metric name alone. Check whether it integrates precision as the confidence cutoff varies or averages per-image detection scores at specified overlap thresholds. Reproduce the required calculation; these procedures are not interchangeable. [Per-image detection evaluator][wheat]

If use delivers detections at a fixed confidence cutoff, also report misses and false detections at that cutoff. Keep filtering and duplicate removal the same as in actual use. Better AP does not ensure fewer errors at the selected cutoff.

## Recall under a false-detection limit

Free-response receiver operating characteristic (FROC) evaluation measures target recall against the average number of false detections per image or scan. Use it when a detector must find true targets while limiting unnecessary review or follow-up. Set that burden as a false-detection limit and compare recall at the limit. Apply [Match detected objects](#match-detected-objects), including the task's location rule, which can use overlap or distance.

At confidence cutoff \(t\), let \(F(t)\) count unmatched predictions, \(D(t)\) count detected annotated objects, \(N\) count evaluated acquisitions, and \(G\) count annotated objects. Plot

\[
\mathrm{FPPerAcquisition}(t)=\frac{F(t)}{N},\qquad
\mathrm{Recall}(t)=\frac{D(t)}{G}.
\]

Include acquisitions with no target in \(N\) and count their false detections. There is generally no natural count of true-negative objects, so false detections per acquisition is not the ordinary classification false-positive rate. No annotated objects means recall is unavailable. [FROC evaluation][froc]

Retain prescribed false-detection limits. Otherwise, divide the acceptable number of unnecessary reviews or follow-ups by the expected number of images or scans over the same period. This sets an average burden, not a maximum for every image. Keep the unit and limit fixed across candidates. Use the prescribed interpolation rule to obtain recall at each limit. If averaging recall over several limits, record their values and weights.

For a cutoff intended for use, evaluate distinct confidence cutoffs on tuning data with the same matching, filtering, and detection caps. Choose the cutoff giving the highest recall while meeting the false-detection limit. Freeze it, then report recall and false detections per acquisition on independent evaluation data; the tuning limit need not hold there.

## Panoptic segmentation

Panoptic quality (PQ) combines overlap of matched segments with penalties for missed and extra segments. Use it when evaluation must assess both segment shapes and identification of separate objects. This fits panoptic segmentation, which labels the whole image and distinguishes objects of the same class. Each evaluated pixel belongs to one segment; retain both individual object segments and class regions that are not divided into separate objects.

Under the standard definition, match same-class segments within each image only when IoU is strictly greater than 0.5. This threshold defines standard PQ; do not tune it. Non-overlapping segments make these matches unique. For one class, let \(M\) contain matched pairs \((p,g)\), where \(p\) is a predicted segment and \(g\) its annotated match. Let \(F\) contain unmatched predicted segments and \(N\) unmatched annotated segments. Here \(|M|,|F|,|N|\) count pairs or segments, not pixels:

\[
\mathrm{PQ}=\frac{\sum_{(p,g)\in M}\mathrm{IoU}(p,g)}{|M|+\frac{1}{2}|F|+\frac{1}{2}|N|}.
\]

Higher is better. The numerator rewards overlap of matched segments; the denominator also penalizes false and missed segments. Sum each class's contributions across images before calculating its PQ, then average the required class scores. Preserve ignored-region and absent-class rules. [Kirillov et al., 2019][panoptic]

When diagnosing PQ, report segmentation quality, the mean IoU of matched pairs, and recognition quality, \(\frac{|M|}{|M|+\frac{1}{2}|F|+\frac{1}{2}|N|}\). Their product equals PQ for a class with matches; it need not hold after independently averaging the components across classes. No matches leaves segmentation quality undefined. Keep separate results for classes representing individual objects and classes representing undivided regions when required. [Class aggregation and ignored regions][panoptic-code]

[metrics-reloaded]: https://www.nature.com/articles/s41592-023-02151-z
[semantic]: https://www.cityscapes-dataset.com/benchmarks/
[surface-metrics]: https://monai.readthedocs.io/en/stable/metrics.html
[surface-code]: https://github.com/google-deepmind/surface-distance/blob/master/surface_distance/metrics.py
[surface-tolerance]: https://arxiv.org/html/1809.04430
[assd]: https://loli.github.io/medpy/generated/medpy.metric.binary.assd.html
[coco]: https://cocodataset.org/dataset/detection-eval.htm
[detection]: https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py
[wheat]: https://www.kaggle.com/competitions/global-wheat-detection/overview/timeline
[froc]: https://luna16.grand-challenge.org/Evaluation/
[panoptic]: https://arxiv.org/html/1801.00868v3
[panoptic-code]: https://github.com/cocodataset/panopticapi/blob/master/panopticapi/evaluation.py
[nnunet-selection]: https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/evaluation/find_best_configuration.py
