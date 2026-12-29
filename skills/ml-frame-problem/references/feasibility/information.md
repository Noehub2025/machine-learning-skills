# 2. Which distinction is still missing when the decision is due?

## 2.1 Work backward from the decision to the information available

When two situations require different responses, identify the fact that distinguishes them and ask who can obtain it by when. The forecast origin, event, recording, authorized access, completion of processing, and availability to the recipient can all occur at different times. Reconstruct what was accessible then under the age and version limits in [Chapter V §1.2](../conditions/information.md#12-reconstruct-the-version-available-at-the-time). A retrospective join on event time may return a value that had yet to arrive at decision time or that a later correction has since replaced. Point-in-time joins, comparisons of training and serving inputs, and authorized records of actual inputs can help expose these differences. [10–12]

Working backward from the last step usually locates the gap in one of four places.

| Finding | Supported conclusion | Next check |
|---|---|---|
| The interface hides a necessary distinction the processor can still see in the original values. | The current form of delivery is inadequate. | Can the result retain the precision required by [Chapter III §1.2](../delivery/meaning.md#12-choose-the-quantity-and-precision-the-next-step-requires) or deliver a decision made from the original values? |
| A distinction present at serving time disappears after transformation, merging, or caching. | The current representation limits the answer. | Can the distinction be preserved with the available time and permissions? Recheck the affected users. |
| The fact arises or becomes knowable only after the decision. | It cannot be looked up directly at the original time. | Does the task call for forecasting a future outcome or confirming an existing fact? Could other valid evidence arrive earlier? |
| Only another role holds the necessary information. | The current decision maker cannot use it independently. | Can the other party decide directly, supply sufficient evidence, or formally take over in time? Would the handoff change responsibility? |

**Which uses does the gap rule out?** Apply [Chapter VI §1.1](../success/closure.md#11-start-with-the-version-the-recipient-actually-received) to the rule that release is authorized if and only if $x\ge\theta$. If the display admits both outcomes, check whether a trusted decision based on the original value is available for the same object, version and threshold. That can settle release while leaving an independent recalculation or a new threshold unsupported.

## 2.2 What rules out a guarantee for every case?

A rule permitting an action only when a prerequisite holds cannot take that action after an observable history consistent with both the presence and the absence of that prerequisite. [13] To establish that the obligation is impossible, also check whether inaction, waiting, or another action would violate it.

Let $h$ denote the full history available and permitted when the decision is due, including external information received, available internal state, and replies from authorized participants. Let $\Omega(h)$ contain all scenarios within scope compatible with that history. For each scenario $\omega$, let $A_\omega$ be the set of all acceptable final answers. If every answer must be correct and an immediate response is mandatory, the only answers guaranteed to qualify at this history belong to

$$
\bigcap_{\omega\in\Omega(h)} A_\omega .
$$

**An empty intersection rules out a guaranteed acceptable answer at this point.** Each choice fails in at least one compatible scenario. Random selection cannot make every possible draw satisfy a guarantee without exceptions. When several answers qualify, different preferred answers in two scenarios do not suffice to prove a conflict. Even if each pair of sets shares an answer, the full intersection can be empty. Conversely, a common answer still needs to be identifiable, possible to generate, authorized for delivery, and available on time.

Three checks are easy to miss.

1. **Are the scenarios truly indistinguishable?** Identical input vectors to the current model may conceal differences visible to another authorized party, in the original records, or through a different permitted route. An argument that omits available information applies only to the restricted implementation.
2. **May the system defer a final judgment?** Include abstention among the answers if it discharges the obligation. If someone must still decide, examine that person's information, time, and capacity. If further questions or waiting are allowed, check the remaining options under [§3.4](joint.md#34-can-the-right-choice-be-made-in-time-if-every-scenario-has-a-plan-in-hindsight).
3. **Is this situation unavoidable?** If earlier action could have preserved the original distinction or obtained evidence in advance, the conflict applies only after the information is lost. To rule out the entire guarantee, show that every permitted plan can be forced into a situation where it fails.

The same reasoning applies to generation, extraction, and tool execution. No unique wording need be established. Look for a result that meets factual, authorization, and delivery requirements in all compatible scenarios. If the only possible response is “pending verification,” the delivery terms determine whether it discharges the obligation.

## 2.3 How much accuracy does local ambiguity rule out?

For population performance, the key questions are how often ambiguity arises and how likely each outcome is given the same information. Here the prediction cannot change the outcome, label meanings are fixed, each case must receive one class, cases have equal weight, and all errors have equal cost. If abstention is allowed, losses differ, or decisions affect outcomes, use the relevant coverage, loss, or intervention criteria. [14, 15]

**A fully verified batch.** Suppose one fixed rule must assign the same class whenever the full available inputs are identical. Of $N>0$ eligible units in this batch, let $n_x$ have input $x$ and let $n_{xy}$ of those have true class $y$. At most $\max_y n_{xy}$ units in that group can be classified correctly. The error rate for the batch is therefore at least

$$
\frac{1}{N}\sum_x\left(n_x-\max_y n_{xy}\right).
$$

This bound allows the most favorable answer for each group in hindsight. If it still exceeds the permitted error rate, that limit and the same-answer requirement cannot both hold for this batch. If random answers drawn from the same distribution for identical inputs are permitted and the draws are independent of the true class conditional on the input, the bound applies to the expected error rate over the draws. Individual draws can yield different rates.

Check label reliability, whether the grouping omitted available context, and whether different versions may apply at different times. Pooling similar inputs can artificially erase useful distinctions. If every continuous input in the batch differs, the formula yields zero. This establishes only that this check found no conflict.

**A future population.** For a specified joint distribution, all permitted information $X$, finitely many classes, and zero-one loss, the Bayes error rate is

$$
R^*=\mathbb E\!\left[1-\max_y\Pr(Y=y\mid X)\right].
$$

Choosing the class with the largest conditional probability minimizes the error probability at each input. Taking the expectation gives this expression. Even with unlimited computation, every rule $f$ using only this information has population error $R(f)$ satisfying $R^*\le R(f)$. **The true error rate of one model gives an upper bound on the best achievable error rate.** To rule out error at most $\varepsilon$, establish a credible lower bound strictly above $\varepsilon$. More failed models cannot reverse the inequality. Sample errors are also subject to sampling and selection effects.

For general distributions, estimation of the Bayes error rate has no uniform distribution-free rate of convergence. Fitted conditional probabilities, disagreement between neighboring labels, and grouping results on a single batch do not automatically yield population lower bounds. [16] Suppose a group accounts for at least a fraction $w$ of the target population and the minimum conditional error in that group using all permitted information is at least $e$. Then population error is at least $we$. Both lower bounds must hold simultaneously for the same population. Group class proportions alone cannot establish $e$ if other available information distinguishes outcomes within the group.

Similarly, achieving population coverage for prediction intervals does not establish coverage at each input. Distribution-free conditional coverage at every point faces stringent limits. Distinguish requirements for the whole population, prespecified groups, and individual inputs before applying such limits. Restrictions on pointwise guarantees need not extend to a finite set of groups. [17]

## 2.4 Separate the prospects for learning, evaluation, and identifying an action's effect

A lack of direct training labels leaves open other ways to learn. Multiple imperfect sources of supervision can be combined under suitable structural and identifiability assumptions. Check which sources rely on the same evidence, whether their errors can be distinguished, and what independent information can verify the target's meaning. If several rules copy one judgment, more records of agreement will not reveal their shared error. [18]

If only cases selected under the historical process receive feedback, identify the missing outcome under [Chapter IV §3](../actions/evidence.md#3-determine-which-questions-the-records-can-answer). To determine a preexisting attribute of excluded cases, look for independent observations. To assess the outcome under another action, also verify the action's meaning, comparability, and historical coverage. If the original action changed the outcome, the resulting record cannot serve as common ground truth for all alternatives. [19, 20]

**What proves that the available evidence cannot settle the choice?** Fix the observation process and justified assumptions. If two compatible explanations give exactly the same joint distribution for all observable records but only one meets the requirement, more observations of the same kind cannot identify the conclusion. Equal fit to a finite sample is insufficient. Conversely, when all compatible explanations favor the same choice and sampling uncertainty cannot reverse it, the decision can proceed without an exact value. When the historical policy does not cover certain actions in some circumstances, additional assumptions such as smoothness can sometimes narrow the range. Justify them and check whether removing them changes the recommendation. [21]

The next step may be to verify the original records, obtain another source of supervision, or ask validation to design an observation that could distinguish the explanations. If evidence requires broader permissions, a different population, or a change in the requested result, refer that specific proposal to [Chapter VIII §2](../alternatives/options.md#2-develop-alternatives-from-the-work-the-recipient-still-has-to-do). A gap in evidence confers no authority to make the change.

## Sources

[10] Microsoft (2026). [Offline feature retrieval using a point-in-time join](https://learn.microsoft.com/en-us/azure/machine-learning/offline-retrieval-point-in-time-join-concepts?view=azureml-api-2). *Azure Machine Learning*, join parameters and source delay.

[11] Breck E, Polyzotis N, Roy S, et al. (2019). [Data Validation for Machine Learning](https://proceedings.mlsys.org/paper_files/paper/2019/file/928f1160e52192e3e0017fb63ab65391-Paper.pdf). *Proceedings of Machine Learning and Systems*, 1, §4, “Training-Serving Skew.”

[12] Zinkevich M (2025). [Rules of Machine Learning: Best Practices for ML Engineering](https://developers.google.com/machine-learning/guides/rules-of-ml/). *Google for Developers*, Rules 29 and 31.

[13] Moses Y (2016). [Relating Knowledge and Coordinated Action: The Knowledge of Preconditions Principle](https://doi.org/10.4204/EPTCS.215.17). *Electronic Proceedings in Theoretical Computer Science*, 215, 231–245.

[14] Theisen R, Wang H, Varshney LR, et al. (2021). [Evaluating State-of-the-Art Classification Models Against Bayes Optimality](https://proceedings.neurips.cc/paper_files/paper/2021/hash/4e0ccd2b894f717df5ebc12f4282ee70-Abstract.html). *NeurIPS*, 34, Equations (1)–(2).

[15] Franc V, Prusa D, Voracek V (2023). [Optimal Strategies for Reject Option Classifiers](https://www.jmlr.org/papers/v24/21-0048.html). *Journal of Machine Learning Research*, 24(11), 1–49.

[16] Antos A, Devroye L, Györfi L (1999). [Lower Bounds for Bayes Error Estimation](https://doi.org/10.1109/34.777375). *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 21(7), 643–645.

[17] Barber RF, Candès EJ, Ramdas A, Tibshirani RJ (2021). [The limits of distribution-free conditional predictive inference](https://doi.org/10.1093/imaiai/iaaa017). *Information and Inference: A Journal of the IMA*, 10(2), 455–482.

[18] Bach SH, He B, Ratner A, et al. (2017). [Learning the Structure of Generative Models without Labeled Data](https://proceedings.mlr.press/v70/bach17a.html). *ICML*, PMLR 70, 273–282.

[19] Lakkaraju H, Kleinberg J, Leskovec J, et al. (2017). [The Selective Labels Problem: Evaluating Algorithmic Predictions in the Presence of Unobservables](https://doi.org/10.1145/3097983.3098066). *KDD*, 275–284.

[20] van Geloven N, Swanson SA, Ramspek CL, et al. (2020). [Prediction meets causal inference: the role of treatment in clinical prediction models](https://doi.org/10.1007/s10654-020-00636-1). *European Journal of Epidemiology*, 35(7), 619–630, Table 1.

[21] Khan S, Saveski M, Ugander J (2024). [Off-policy Evaluation Beyond Overlap: Sharp Partial Identification Under Smoothness](https://proceedings.mlr.press/v235/khan24b.html). *ICML*, PMLR 235, 23734–23757.
