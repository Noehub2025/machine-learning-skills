# 2. Set quality criteria for the intended use

Content that supports human screening may still be inadequate for direct action. Describe what the recipient must do next, then establish the minimum usable quality. If an error could lead someone to act on a false premise, identify who bears the consequences, whether anyone can detect the error before the action takes effect, and which losses would be irreversible. The authorized party decides which confirmed errors preclude delivery and which permit restricted use, review, or rework. When translating an abstract quality requirement into observable criteria, explain what the observations leave out. [12]

## 2.1 Distinguish individual forecast errors from properties of a set of forecasts

Confirm the forecast origin, target period, population or object, and version of the outcome used as feedback. For forecasts that update over time, specify which version the user may rely on at each decision point. Even when updates are allowed, retain the forecast available for the decision. Substituting whichever version came closest to the observed value would use hindsight. Where an action can change the outcome, identify the course of action that produced the feedback. Its outcome generally cannot also verify the forecast for a different action.

| What the recipient relies on | What can be checked for one forecast | What to check across forecasts |
|---|---|---|
| A usable point forecast | Units, feasible range, precision, and the magnitude and direction of error once the outcome is known. | Permitted error, frequency of exceeding it, and different consequences of overestimation and underestimation. Specify the unit of aggregation. |
| A probability with an agreed meaning | Event definition, horizon, range, whether probabilities for mutually exclusive and exhaustive classes sum to one before rounding, with the agreed numerical tolerance ([Chapter III §1.3](../delivery/meaning.md#13-decide-when-to-require-probabilities-intervals-or-a-joint-distribution)), and what occurred. | Do predicted probabilities agree with observed frequencies in the relevant populations and probability ranges? If the user also needs to distinguish levels of risk, check discrimination separately. |
| An interval that supports planning | Endpoints, whether each is included, width, whether the outcome fell inside, and the side and extent of any miss. | Requirements for coverage and width, limits on misses to either side and on severe misses, and any groups or times that must qualify separately. |
| Outputs that work together | Order, totals, compatibility, and a common applicable version. | Must the outputs meet criteria separately or together? Assess a joint requirement on the full set of outputs for the same object. |

**What quantity does the score reward?** When mean loss determines the choice of point forecast, check whether reporting the required quantity minimizes expected loss. With the relevant moments finite and no constraints on the forecast, squared error favors a conditional mean and absolute error a conditional median. For a level $\alpha\in(0,1)$, a piecewise linear loss charging $\alpha$ per unit of underestimation and $1-\alpha$ per unit of overestimation favors a conditional $\alpha$ quantile. Several values may qualify as quantiles. [13]

If the aim is to maximize the proportion of forecasts within a given error tolerance, choose a point whose tolerance band contains as much probability mass as possible. Even a symmetric tolerance band need not center on a mean or median. A tolerance hit rate and a mean error measure answer different questions.

**A single event that fails to occur cannot refute a probability forecast strictly between zero and one.** Once a binary outcome is known, its Brier score in loss form is $(p-y)^2$, where $p$ is the reported event probability and $y$ is the observed outcome, zero or one. For given information and an action rule, suppose changing the report leaves the true conditional event probability $q$ unchanged. The conditional expected loss is $(p-q)^2+q(1-q)$. The second term is independent of the report, and the first vanishes only at $p=q$. This is how a strictly proper scoring rule rewards truthful probabilities.

The average score still reflects both uncertainty in the event and forecast performance. It cannot establish calibration across the particular probability ranges that users act on. [14, 15] If different reports prompt actions that change the outcome, first identify the course of action to which the probability refers under [Chapter IV §3.3](../actions/evidence.md#33-does-the-original-reference-still-apply-once-people-use-the-prediction).

**Assess interval coverage alongside usable width.** Widening every interval for the same cases cannot reduce the number of hits, yet it may remove all value for planning. If both narrow and wide intervals can be costly, one option is to set a minimum coverage rate and then prefer narrower intervals. Another is to agree on a trade-off between width and the cost of misses when evidence supports that trade-off. The interval score for a central prediction interval uses one particular trade-off. Check its suitability if misses above and below the interval have different consequences. [14, 16]

Overall coverage does not ensure the same coverage for each designated group or input condition. Distinguish coverage at each time point from coverage of an entire sequence. If one miss invalidates the plan, count a sequence as covered only when every point falls inside its interval. A probabilistic guarantee for future observations requires a separate check of the data assumptions and the scope of the guarantee. [17]

## 2.2 Assess lists and combinations at the level of use

Identify which result reaches the user. An item can appear among the candidates yet disappear from the final list. Even when every listed item qualifies individually, the user may be unable to use the combination.

| What the user needs to do | Where to apply the criterion | What can be missed |
|---|---|---|
| Find a usable item among the first $k$ items the user can inspect | Take the first $k$ in display order and check whether at least one qualifies. | When the user must decide on the first item, a later hit cannot remedy a wrong first result. |
| Limit the effort spent reviewing unusable items | Measure the fraction of usable items near the top or count the unusable items that require inspection. | If fewer than $k$ arrive, does the denominator count allotted slots or delivered items? Do vacancies carry a separate penalty? |
| Find as many required items as possible | Assess coverage against all items due within the agreed scope. | Items excluded upstream still count toward the final obligation. Relevance may be unknown for unjudged items. |
| Show higher-value items first | Define relevance grades, position weights, cutoff, and treatment of ties. | Weights must reflect the order of use. Check requirements such as a mandatory qualifying first item separately. |
| Supply a combination the user can adopt as a whole | Check count, distinct identities, required categories, exclusions, dependencies, and use of shared resources. | Individually feasible items can jointly exceed capacity. Recheck affected constraints after a substitution. |

At least one hit, precision, recall, and discounted cumulative gain answer different questions. [18–20] If repetition adds no value, agree in advance on how to remove duplicates and how to count the positions they occupy. For ties crossing the cutoff, assess the actual list after tie-breaking if the user sees only that finite list. When the official score averages over tied orders, retain it and assess the displayed result separately. [21]

**Establish whether any items were due, then trace each omission.** If none qualify in scope, recall has a zero denominator. Apply the delivery terms for an empty result. If a required item never entered the candidate set, reordering those candidates cannot recover it. For an item that did enter, check whether it ranked below the cutoff, fell out during deduplication or enforcement of combination constraints, or was selected but never displayed. Several causes can affect one request. Partial judgments may leave the gap unknown. An unjudged item may be relevant. Follow official scoring rules for such items while limiting conclusions about actual coverage to what the judgments support. [22]

## 2.3 Set defensible criteria for generation, revision, and discovery

**Identify the material that supports each judgment.** List the source text, evidence, and permitted changes for checking factual claims, original intent, and qualifications that must remain intact. For completeness, identify indispensable information and where an explicit statement of uncertainty suffices. For usability, describe the recipient’s work and any further processing the terms allow. If the commitment covers a draft for review, check the necessary properties of the draft and whether the reviewer can trace its contents. A commitment to deliver a finished product cannot leave essential corrections to a recipient with no duty to review it.

Before review, specify whether each criterion concerns an individual claim, the whole document, or completion of the task. Define the visible differences between rating levels and the errors that disqualify the entire result. Aggregate local preferences as agreed. High ratings elsewhere cannot compensate for missing required content. When reviewers report only a preference between two results, even the winner may fall below the minimum usable standard. [23]

**Consider whether disagreement is informative.** For verifiable facts, return to the same version and evidence. For competing interpretations of a rule, clarify it and revisit the affected judgments. When users have consistently different preferences, retain the distribution for each relevant group before deciding whether to aggregate as agreed. A majority vote directly answers the question only when the target is that group’s majority judgment. Automated judgments can vary with candidate order, length, and the model acting as judge. Before substituting automated judgments for human review, specify the eligible content, evaluator version, tolerable disagreement, and who adjudicates conflicts. [24, 25]

**When there are no reference labels, look for evidence in the work that follows.** If reviewers use groups of records to investigate recurring problems, specify what the records in one group should have in common and what would establish that two groups reflect the same problem. Can reviewers use the original records to explain the common feature, identify unrelated members, find overlooked connections across groups, and complete the investigation? A claim of less duplicated work also requires evidence that repeated checks and total effort declined at the same investigative scope and quality. Compact groups, stable results across runs, or good model fit alone cannot establish that the grouping served its purpose. [26, 27] If the task changes to assignment against a fixed list, check category definitions, unmatched items, and multiple membership. Retain the exploratory review for its original purpose and verify the assignments separately.

## Sources

[12] Jacobs AZ, Wallach H (2021). [Measurement and Fairness](https://doi.org/10.1145/3442188.3445901). *FAccT ’21*, 375–385, §§3 and 4.

[13] Gneiting T (2011). [Making and Evaluating Point Forecasts](https://doi.org/10.1198/jasa.2011.r10138). *Journal of the American Statistical Association*, 106(494), 746–762, §§3.1 and 3.3.

[14] Gneiting T, Raftery AE (2007). [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437). *Journal of the American Statistical Association*, 102(477), 359–378, §§3.1 and 6.2.

[15] Gneiting T, Balabdaoui F, Raftery AE (2007). [Probabilistic forecasts, calibration and sharpness](https://doi.org/10.1111/j.1467-9868.2007.00587.x). *Journal of the Royal Statistical Society: Series B*, 69(2), 243–268.

[16] Counathe P, Thik J, Cheung W, et al. (2026). [How DoorDash uses uncertainty to build better ETA windows](https://careersatdoordash.com/blog/how-doordash-uses-uncertainty-to-build-better-eta-windows/). *DoorDash Engineering*, Interval width, on-time rates, and severe delays.

[17] Barber RF, Candès EJ, Ramdas A, Tibshirani RJ (2021). [The limits of distribution-free conditional predictive inference](https://doi.org/10.1093/imaiai/iaaa017). *Information and Inference: A Journal of the IMA*, 10(2), 455–482, §1.

[18] Manning CD, Raghavan P, Schütze H (2008). [Evaluation in information retrieval](https://www.cambridge.org/highereducation/books/introduction-to-information-retrieval/669D108D20F556C5C30957D63B5AB65C/evaluation-in-information-retrieval/1DE7AC4EC9996792D8590212D735AF15). *Introduction to Information Retrieval*, Cambridge University Press, §§8.3 and 8.4.

[19] TensorFlow Ranking. [tfr.keras.metrics.HitsMetric](https://www.tensorflow.org/ranking/api_docs/python/tfr/keras/metrics/HitsMetric). Cutoff and binary relevance conventions.

[20] Järvelin K, Kekäläinen J (2002). [Cumulated Gain-Based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418). *ACM Transactions on Information Systems*, 20(4), 422–446, §2.

[21] scikit-learn developers. [ndcg_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html). *scikit-learn*, Cutoff and treatment of tied scores.

[22] Buckley C, Voorhees EM (2004). [Retrieval Evaluation with Incomplete Information](https://www.nist.gov/publications/retrieval-evaluation-incomplete-information). *SIGIR ’04*, 25–32.

[23] Howcroft DM, Belz A, Clinciu MA, et al. (2020). [Twenty Years of Confusion in Human Evaluation: NLG Needs Evaluation Sheets and Standardised Definitions](https://aclanthology.org/2020.inlg-1.23/). *Proceedings of the 13th International Conference on Natural Language Generation*, 169–182, §§3.2, 4.2, and 5.

[24] Mostafazadeh Davani A, Díaz M, Prabhakaran V (2022). [Dealing with Disagreements: Looking Beyond the Majority Vote in Subjective Annotations](https://aclanthology.org/2022.tacl-1.6/). *Transactions of the Association for Computational Linguistics*, 10, 92–110, §§2.3, 4.3, and 4.4.

[25] Zheng L, Chiang WL, Sheng Y, et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html). *Advances in Neural Information Processing Systems*, 36, 46595–46623, §§3.3, 3.4, and 4.

[26] von Luxburg U, Williamson RC, Guyon I (2012). [Clustering: Science or Art?](https://proceedings.mlr.press/v27/luxburg12a.html). PMLR 27, 65–79, §§2 and 3.

[27] Chang J, Gerrish S, Wang C, et al. (2009). [Reading Tea Leaves: How Humans Interpret Topic Models](https://papers.nips.cc/paper_files/paper/2009/hash/f92586a25bb3145facd64ab20fd554ff-Abstract.html). *Advances in Neural Information Processing Systems*, 22, 288–296, §§3 and 5.
