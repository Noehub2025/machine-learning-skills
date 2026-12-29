# 3. Assess practical value

Work back from the last time at which the outcome can still change. Identify the minimum quality, coverage and time the recipient needs to use the result. Use the strongest available project evidence for the claim under review. A local decision may need only one of the following checks.

| Evidence already available | Judgment it supports | What could change that judgment? |
|---|---|---|
| The intended user describes a benefit. | State a hypothesis. Name what the recipient would do differently, or which part of the work the result would complete. | Check an actual request against the current procedure. Could the recipient use the answer in time and with the necessary authority? |
| Records show delays, repeated work or costly failures. | Locate the step that limits the outcome. Estimate how often a better answer could still matter there. | Examine requests where the right information already arrived in time. If the same failure persists, investigate execution, workload or permissions first. |
| Evidence bounds the loss that could be avoided or the work that could be saved. | Compare the most favorable credible gain after unavoidable costs with the minimum in [§4.2](comparison.md#42-establish-the-minimum-worthwhile-improvement). Use [Chapter IX §5.1](../feasibility/investment.md#51-which-upper-bound-can-rule-out-the-expected-benefit) if this could rule out further investment. | If the bound permits a worthwhile gain, identify the uncertain premise most likely to bring the gain below the minimum. |
| The project has compared actual use under feasible alternatives. | Reuse the findings of `ml-design-validation` for the population, workload and use studied. | Check whether the recipient, reference process or conditions of use have changed enough to affect the conclusion. |

## What could absorb the gain?

| Condition | Minimum requirement to establish | Evidence against the expected benefit |
|---|---|---|
| Discrimination and error | Which distinctions change the action? What happens when each is missed? | Most correctable errors leave the action unchanged, or the remaining errors concentrate in the most costly cases. |
| Timeliness | How much time must remain for waiting, interpretation, verification and action? | The response meets the service deadline but leaves too little time to act. |
| Completeness and coverage | Which requests and groups must benefit? What happens to difficult requests? | Gains come from answering easier requests while unresolved work accumulates. |
| Ability to use the result | Whose presence, authority, attention, independent evidence and capacity are essential? | Recipients cannot detect harmful advice, or the additional work displaces more valuable activities. |

**Account for the entire time to use the result.** Let $t_r$ be the time the result becomes usable, $d$ the remaining duration of the required work on the critical path and $T$ the deadline for completing the beneficial action. If completion at the deadline is allowed, a necessary condition is $t_r+d\leq T$. For completion strictly before the deadline, require $t_r+d<T$. Allow for dependencies and parallel work when estimating $d$. Examine the joint completion times under the relevant load. Separate mean delivery and review times cannot establish the proportion of requests completed in time. If utility decays gradually, determine how much benefit remains at plausible completion times. [2, 14]

**Trace the consequences of incomplete service.** Follow all eligible requests through direct completion, review, delay or noncompletion. The error rate among answered requests describes a selected population. Referral consumes capacity and can still leave the recipient without a usable result. Compare review work due by each deadline with capacity remaining after existing commitments. A sustainable average load can mask missed deadlines at peak demand. [15, 22, 28]

## When can assistance reverse a correct judgment?

For the same set of requests, each with a known correct answer and a completed response under both conditions, let $H$ be the unaided human answer and $D$ the final answer with assistance. The change in accuracy is exactly

$$
\Pr(H\text{ incorrect},D\text{ correct})-\Pr(H\text{ correct},D\text{ incorrect}).
$$

Count both corrections and newly introduced errors. If the final choice is restricted to the original independent answer $H$ and a fixed machine recommendation $M$, the fraction of all requests on which assistance corrects an error cannot exceed $\Pr(H\text{ incorrect},M\text{ correct})$. This bound assumes that anticipating assistance leaves the initial judgment unchanged. It need not hold when collaboration can produce a new answer. In practice, a given request may reveal only one of the two human responses. Unpaired aggregate accuracies cannot identify the two terms separately. [11, 12]

Determine how a reviewer could detect an error before acting. Verification difficulty, access to independent evidence and time pressure affect both duration and reliance on advice. Check whether recipients actually verify the advice when given explanations. Examine differences across experience levels and working conditions. If mistakes have unequal costs, account for each transition, including a change from one wrong answer to another. [12–14, 17]

## Sources

[2] Google PAIR. [User Needs + Defining Success](https://pair.withgoogle.com/chapter/user-needs/). *People + AI Guidebook*.

[11] Guo Z, Wu Y, Hartline J, Hullman J (2024). [A Decision Theoretic Framework for Measuring AI Reliance](https://doi.org/10.1145/3630106.3658901). *FAccT ’24*.

[12] Bansal G et al. (2021). [Does the Whole Exceed its Parts? The Effect of AI Explanations on Complementary Team Performance](https://doi.org/10.1145/3411764.3445717). *CHI ’21*.

[13] Vasconcelos H et al. (2023). [Explanations Can Reduce Overreliance on AI Systems During Decision-Making](https://doi.org/10.1145/3579605). *Proceedings of the ACM on Human-Computer Interaction 7(CSCW1)*.

[14] Swaroop S, Buçinca Z, Gajos KZ, Doshi-Velez F (2024). [Accuracy-Time Tradeoffs in AI-Assisted Decision Making under Time Pressure](https://doi.org/10.1145/3640543.3645206). *IUI ’24*.

[15] El-Yaniv R, Wiener Y (2010). [On the Foundations of Noise-free Selective Classification](https://jmlr.org/papers/v11/el-yaniv10a.html). *Journal of Machine Learning Research 11, 1605–1641*.

[17] Brynjolfsson E, Li D, Raymond L (2025). [Generative AI at Work](https://doi.org/10.1093/qje/qjae044). *Quarterly Journal of Economics 140(2), 889–942*.

[22] National Institute of Standards and Technology (2023). [Artificial Intelligence Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1). *NIST AI 100-1*.

[28] Alves JV, Leitão D, Jesus S, et al. (2024). [Cost-Sensitive Learning to Defer to Multiple Experts with Workload Constraints](https://openreview.net/forum?id=TAvGZm2Rqb). *Transactions on Machine Learning Research*.
