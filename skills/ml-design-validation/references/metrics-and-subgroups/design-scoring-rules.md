# Adapt or Design Scoring Rules

## Define what a better score must mean

Identify which requirement existing metrics miss, using the [final result and its errors](define-and-verify-evaluation.md#define-the-final-result-and-its-errors).

## Establish acceptable tradeoffs

Compare predictions on the same cases. Establish relevant tradeoffs from task requirements, observed consequences, or independent quality judgments:

- **Error severity.** Contrast many small errors with a few large errors of the same total absolute error. Determine tolerable errors, how harm increases beyond them, and unacceptable failures.
- **Individual predictions and combined results.** Determine whether each correct prediction is useful on its own or whether several predictions must work together to produce a useful answer. Contrast more partly correct answers with fewer complete answers; identify failures that make the whole answer unusable.
- **Exchanges between dimensions.** Establish how much correctness can be lost for more coverage, or how much performance on required cases can decline for average gains. Keep mandatory limits outside these exchanges.

Record preferred, tied, and unacceptable results and their reasons. Retain separate scores when preferences remain unresolved; do not infer preferences from which candidate wins. [Amigó et al., 2019, Section 3](https://www.damianospina.com/publication/amigo-2019-comparison/amigo-2019-comparison.pdf)

## Construct the comparison and penalties

### Preserve relationships within the result

Reuse aligned comparisons, ranked pairs, sequence alignment, or [item matching](item-matching.md) as appropriate. Preserve the attributes and relationships that determine whether the answer is useful.

When each input can produce a different number of predicted items, count missed target items, extra predictions, and duplicate predictions as well as successful matches, within the established evaluation scope.

### Derive penalties from the consequences

When each error type has a fixed cost and costs add, minimize mean cost \(M\). Let \(N_j\) count errors of type \(j\), \(c_j\) be the cost per error, and \(n\) count evaluated units:

\[
M=\frac{1}{n}\sum_j c_jN_j.
\]

Use consistent units and count each consequence once. If costs still add but vary with error size or context, calculate each case's cost before averaging. [Gneiting, 2011, Section 2][point]

If each error requires follow-up action and the cost per case changes with the number of cases to handle, calculate the total cost from that relationship instead of assigning a fixed cost to every error.

If error costs cannot be quantified, define penalties from the task's requirements. Decide whether errors matter in the target's original units or as a proportion of its value, whether underprediction and overprediction have different consequences, and whether errors within a specified tolerance are acceptable. Set tolerances from task limits or measurement and labeling precision.

Check whether answering fewer cases, repeating items, or widening predicted ranges changes the score in a way that matches the task's requirements. If it does not, locate omitted errors, repeated credit, or a denominator that changes the intended comparison.

Correct matching, counts, or normalization causing the mismatch. Add a cost term only for an omitted consequence; set its size from task costs or tradeoffs.

## Choose denominators and contributions

A denominator determines what a ratio describes. Precision measures correctness among returned positives; recall measures coverage among actual positives.

Use [aggregation](aggregation.md) for contributions across records, objects, classes, and sources. Distinguish population weights from error costs. For relative scores, define the reference: required work, attainable performance, or a baseline. Check whether dividing by it gives large and small cases the intended influence.

Keep a shared normalization reference fixed across candidates. Candidate-dependent minima and maxima can change model preferences when another candidate is added. Metric-defined denominators can legitimately depend on predictions, as precision does; inspect their meaning rather than prohibiting them.

## Combine evaluation dimensions

When a requirement must hold regardless of other metrics, verify that the rule or a separate check rejects results that fail it.

### Set directions, scales, and weights

First put components in the same direction. For an arithmetic score to maximize, negate error components. Set scales and weights from the permitted tradeoffs; equal ranges do not imply equal value. Avoid double credit for one improvement and retain component results. [Composite indicator design, Sections 1.5–1.7][composites]

For the three means below, \(m\) is the number of metrics, \(s_j\) is metric \(j\)'s score, and \(w_j>0\) is its weight. All \(m\) weights must add up to one:

\[
\sum_{j=1}^{m}w_j=1.
\]

### Use arithmetic averaging for fixed exchanges

Use a weighted arithmetic mean when a fixed gain in one component offsets a fixed decline in another. Calculate the combined score \(S\):

\[
S=\sum_{j=1}^{m}w_js_j.
\]

If a 0.02 gain in the first component and a 0.01 decline in the second leave results equally useful, \(0.02w_1=0.01w_2\), giving weights one third and two thirds.

### Use geometric or harmonic averaging for other tradeoffs

Both means require each score \(s_j\) to be greater than zero, with larger values indicating better results. Use the weights defined above.

| Accepted tradeoff | Operation |
| --- | --- |
| Equal proportional improvements have equal value at equal weights. | Geometric mean: \(\prod_{j=1}^{m}s_j^{w_j}\). |
| Improvements in a low component need still greater emphasis. | Harmonic mean: \(\frac{1}{\sum_{j=1}^{m}\frac{w_j}{s_j}}\). With equal weights, its local emphasis on a low component is stronger than the geometric mean's. |

Solve for weights that tie results the task considers equally useful. Fixed arithmetic exchanges do not carry over.

Extend either mean to zero as zero. Undefined components need a separate rule; adding an offset changes the tradeoff. [Geometric mean][geometric], [Harmonic mean][harmonic]

### Combine multiple numerical outputs

To normalize each output's error before combination, choose a scale \(a_j>0\): output \(j\)'s allowed error or a fixed baseline's error, in the metric's units. Keep this scale unchanged across models. Divide the measured error \(m_j\) by \(a_j\). These ratios remain lower-is-better; preserve that direction when applying the chosen combination rule. Unit effects cancel only when both errors scale by the same factor, as absolute errors do. For [logarithmic errors](numeric-errors.md#evaluate-logarithmic-errors), preserve the specified units and offsets. Retain original-unit errors.

## Check which predictions the metric rewards

### Numerical quantities

When choosing or changing a numerical penalty, check which prediction minimizes its expected score over possible outcomes. Squared error favors a mean, absolute error a median, and pinball scoring a specified quantile. [Scoring-function selection][selection]

Outcome-dependent weights can change this target. For outcome \(Y\), inputs \(x\), and nonnegative weight \(w(Y,x)\), weighted squared error favors the prediction

\[
a=\frac{\mathbb E[w(Y,x)Y\mid x]}{\mathbb E[w(Y,x)\mid x]},
\]

where \(\mathbb E[\cdot\mid x]\) averages possible outcomes for those inputs. This requires finite weighted second moments and a positive finite denominator. Weights depending only on inputs preserve the conditional mean; outcome weights generally do not. [Gneiting, 2011][point]

Transformation order also matters. Taking the square root after averaging squared errors preserves model order on the same data. Taking it before averaging produces absolute error and can change the preferred model.

### Probability estimates

If probability accuracy matters, use a **proper scoring rule**: true probabilities minimize its expected error score. Let \(P\) be the true distribution, \(Q\) a reported distribution, and \(S(Q,Y)\) its lower-is-better score for outcome \(Y\). The requirement is

\[
\mathbb E_{Y\sim P}[S(P,Y)]\leq\mathbb E_{Y\sim P}[S(Q,Y)]
\]

for every \(Q\). Strict propriety requires equality only when \(Q=P\). Log loss and Brier scoring satisfy this condition. [Gneiting and Raftery, 2007][proper]

Class-dependent multipliers can make a score favor probabilities for a reweighted population. Outcome-dependent normalization can also remove propriety. Check the revised rule rather than assuming the property survives. Positive constant scaling preserves it.

An action score cannot fully assess probabilities when different probabilities trigger the same action. If both probability accuracy and action consequences matter, evaluate both. Keep the probability target distinct from unequal action costs.

## Verify the rule before selecting models

Score the earlier prediction pairs; verify preferences, ties, and limits. Irrelevant reordering must preserve scores; each independently useful correction must improve them.

Check saved predictions against observed consequences or independent judgments. Include close comparisons and required conditions; investigate disagreements hidden by overall correlation. [Sai et al., 2021](https://arxiv.org/pdf/2109.05771), [Kocmi et al., 2021](https://aclanthology.org/2021.wmt-1.57.pdf)

Vary scales and weights within justified preferences. If model order changes, resolve the remaining tradeoff or retain separate results.

Confirm the final rule using predictions and judgments not used to design it. [Selection bias](https://jmlr.org/papers/v11/cawley10a.html)

[point]: https://arxiv.org/pdf/0912.0902
[selection]: https://scikit-learn.org/stable/modules/model_evaluation.html#which-scoring-function-should-i-use
[composites]: https://doi.org/10.1787/9789264043466-en
[geometric]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gmean.html
[harmonic]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.hmean.html
[proper]: https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf
