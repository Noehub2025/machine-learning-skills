# Score Ranked Lists

Use this guidance when each query or input receives an ordered list of candidate items. Set the evaluated list length from the number of results actually used. Let relevance mean that an item is an acceptable result for that input.

For one query, rank 1 is the first returned item. Let \(r_j\) be one if the item at rank \(j\) is relevant, zero otherwise; \(R\) counts all relevant items in the candidate set, including those not returned. The positive integer \(k\) is the number of positions evaluated. Precision through rank \(j\) is \(P@j=\frac{\sum_{h=1}^{j}r_h}{j}\): count relevant items in the first \(j\) positions and divide by \(j\). The following scores are higher-is-better.

| Required result | Starting metric and meaning |
| --- | --- |
| Most returned items should be relevant. | Precision: \(P@k=\frac{\sum_{j=1}^{k}r_j}{k}\). |
| Find as many relevant items as possible. | Recall: \(\mathrm{Recall}@k=\frac{\sum_{j=1}^{k}r_j}{R}\). |
| The first useful answer should appear early. | Reciprocal rank at cutoff \(k\) (RR@k) uses the position of the first relevant result, as defined below. |
| Several relevant items should appear early. | Average precision (AP@k) rewards relevant items appearing at positions with high precision. Select its normalization and calculate it as described below. Mean average precision averages query scores. |
| Items have graded relevance, and highly relevant items should appear early. | Normalized discounted cumulative gain (NDCG) compares the returned ranking with the best possible ranking for that query. Use NDCG@k as described below. |

Precision and recall at a cutoff ignore order within the returned set. Reciprocal rank ignores relevant items after the first. Select the score whose treatment matches use. [Ranked evaluation][ranked], [Reciprocal-rank evaluator][mrr]

Use the displayed or processed result count for \(k\), not the value that gives the best score. If several result counts matter, report each and identify the primary one before model comparison. Keep ties and duplicate handling fixed. For short lists, preserve whether missing positions count as nonrelevant; silently reducing \(k\) can reward returning fewer items.

For RR@k, find the first relevant result among the first \(k\) positions. If one exists, let \(j^*\) be its position, counting from 1:

\[
\mathrm{RR}@k=
\begin{cases}
\frac{1}{j^*}, & \text{if a relevant result occurs within the first }k\text{ positions},\\
0, & \text{otherwise}.
\end{cases}
\]

Mean reciprocal rank at cutoff \(k\) (MRR@k) averages these scores across evaluated queries, including zeros for queries with no relevant result in the first \(k\) positions. [Reciprocal-rank evaluator][mrr]

For AP@k, add precision at every relevant position among the first \(k\) results, then divide by the normalization count \(D\):

\[
\mathrm{AP}@k=\frac{\sum_{j=1}^{k}r_j\cdot(P@j)}{D}.
\]

The dot means multiplication: a relevant item contributes \(P@j\); a nonrelevant item contributes zero. Here \(R\) counts all relevant items in the candidate set, including those not returned. Preserve a specified evaluator's denominator. Otherwise, choose between these two conventions from the required coverage:

- Use \(D=R\) when missing any relevant item should reduce the score, including items beyond the first \(k\). If \(R>k\), even a completely relevant top-\(k\) list cannot score one. [All-relevant-item normalization][ranked]
- Use \(D=\min(k,R)\) when evaluating how well the model fills the available \(k\) positions. If \(R>k\), a list whose first \(k\) items are all relevant scores one; if \(R\le k\), this denominator equals \(R\). [Top-k normalization][hm]

Keep the convention fixed across candidates. Do not divide by the number of relevant items actually returned: that would remove missing relevant items from the denominator.

For NDCG, first define relevance grades from how well an item satisfies the query. These are evaluation labels, not model scores. Preserve established definitions of these grades. Otherwise, a starting scheme is 0 for unusable, 1 for partly useful, and 2 for fully useful. Define those distinctions for the task before assigning grades. Use binary labels if finer distinctions cannot be made reliably.

Let \(v_j\) be the grade of the item returned at rank \(j\). The function \(g\) converts each grade into a nonnegative gain, expressing its value. Use \(g(v)=v\) when each grade step adds equal value. Consider \(g(v)=2^v-1\) when top-grade items deserve disproportionately more credit: grades 0, 1, and 2 then receive gains 0, 1, and 3. Preserve a specified gain function; otherwise decide which treatment matches the task before comparing models. [Graded ranking definitions][ranked], [Linear-gain evaluator][ndcg]

Calculate NDCG for each query in three steps:

1. Calculate **discounted cumulative gain (DCG)** for the model's returned order:

   \[
   \mathrm{DCG}@k=\sum_{j=1}^{k}\frac{g(v_j)}{\log_2(j+1)}.
   \]

   Here \(\log_2\) is the base-2 logarithm. The denominator reduces the contribution of later positions. Keep this position discount fixed when using this definition.
2. Sort the same candidate set by its labeled gain, highest first. Apply the same formula and cutoff to this ideal order to obtain **ideal discounted cumulative gain (IDCG)**. Include relevant candidates that the model did not return. IDCG is a reference value, not a model score to optimize.
3. Divide the actual score by the ideal score:

   \[
   \mathrm{NDCG}@k=\frac{\mathrm{DCG}@k}{\mathrm{IDCG}@k}.
   \]

Use NDCG for comparison relative to each query's ideal ranking; one means the ideal score was reached. Raw DCG can be useful for inspecting one query, but its attainable score depends on the number and grades of that query's relevant candidates. Use raw DCG as the selection metric only when that unnormalized total gain is explicitly required. [NDCG calculation][ndcg]

Calculate scores per input before aggregation. Preserve the candidate set and define zero-denominator cases: \(R=0\), \(D=0\), or \(\mathrm{IDCG}=0\). Recall needs all relevant candidates, including unretrieved ones. With incomplete relevance labels, preserve the evaluator's treatment of unjudged items. If it counts them as nonrelevant, describe that as a scoring convention, not verified irrelevance. Use the same relevance labels across models; [establish what can be evaluated](define-and-verify-evaluation.md#establish-what-can-be-evaluated) before interpreting the score as performance across the full candidate pool.

[ranked]: https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html
[mrr]: https://github.com/microsoft/MSMARCO-Passage-Ranking/blob/master/ms_marco_eval.py
[hm]: https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations
[ndcg]: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html
