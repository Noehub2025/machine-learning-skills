# 4. From predicting outcomes to choosing actions

## 4.1 When is a prediction sufficient for a decision?

Check which quantity the approved rule requires. A rule may prioritize checks by risk under current practice or allocate interventions by avoidable loss. Both might call for a ranked list, but each requires a different score. If the rule requires a risk ranking alone, supply it. A claim that this allocation maximizes improvement needs separate support.

A prediction can directly guide a choice when the state to classify is already fixed or the choice cannot change it. Suppose each case can be decided independently, the goal is to minimize expected loss, correct classifications incur zero loss, and both error costs are known. Let $p$ be the probability of a positive case given the information at decision time. Let $C_{\mathrm{FP}}>0$ and $C_{\mathrm{FN}}>0$ be the losses for a false positive and a false negative, respectively. Comparing expected losses gives a probability threshold. [27, 28] A positive classification incurs no greater expected loss than a negative one when

$$
(1-p)C_{\mathrm{FP}}\leq pC_{\mathrm{FN}}
\quad\Longleftrightarrow\quad
p\geq\frac{C_{\mathrm{FP}}}{C_{\mathrm{FP}}+C_{\mathrm{FN}}}.
$$

At equality, apply the agreed tie rule. If losses vary by case, the threshold may also vary. A score that conveys only order cannot be compared directly with a probability threshold. If the decision affects whether the state becomes observable, revisit the evidence for $p$ under [§3](evidence.md#3-determine-which-questions-the-records-can-answer).

The derivation assumes **the loss for either choice is known for the same underlying state**. For an action intended to prevent a future event, a probability under the original process leaves open how much the action can change the event risk and what other consequences it may introduce. The classification threshold cannot settle that comparison. [1, 29]

## 4.2 When can risk determine who receives an action?

Start with the incremental value of one action. Given the information $x_i$ at decision time for case $i$, let $r_{0i}=r_0(x_i)$ and $r_{1i}=r_1(x_i)$ denote the adverse event risks under the reference and candidate courses of action. Assume an event incurs the same loss $L_i>0$ under either course. Let $K_i$ represent all other expected incremental expenses and harms under the candidate relative to the reference, with savings negative. If they share an additive scale, expected net benefit is

$$
v_i=L_i(r_{0i}-r_{1i})-K_i.
$$

Check the absolute risk reduction, value of avoiding one event, and other incremental costs separately. If the action can change severity, compare expected losses under the two courses directly. For a cost incurred only upon success, adoption, or execution, weight it by the probability of incurring it under each course before taking the difference. Count each component of the event loss only once. [29, 30]

**Can any options be ruled out before the risk after action is known?** For known $K_i$, the fact that $r_{1i}\geq 0$ gives an upper bound of $L_i r_{0i}-K_i$, even if the action eliminates the event. A nonpositive bound rules out a positive net gain. If the sole objective is to increase net benefit case by case and the reference remains independently available, retain it for that case. A positive upper bound alone leaves the sign of the gain unresolved. Check whether the risk reduction actually exceeds $K_i/L_i$.

Using reference risk to rank cases by net benefit requires evidence that the rankings agree across the available choices. One sufficient set of conditions is easy to check.

- For every case, $r_{1i}=\rho r_{0i}$ with the same constant $0\leq\rho<1$.
- The event loss is a common $L>0$ and other expected incremental costs are a common $K$.

Then $v_i=L(1-\rho)r_{0i}-K$ increases strictly with reference risk. Even the highest-ranked case can still have negative net benefit. If the only objective is to minimize the total number of equally weighted events, compare absolute risk reductions directly. If those worst off should receive priority, state that as an allocation objective or constraint and explain the implications for total benefit. [29, 31]

**When is the case for ranking by risk weak?** First check that the risk describes the intended reference. Risk under the current policy cannot simply stand for risk after support is withdrawn. Next examine differences in relative effects, losses, and costs near the cutoff for a slot. Differences there can change who receives one. A population risk ratio cannot establish a common ratio in every stratum. Field studies and research on prioritization show why risk and intervention benefit can rank cases differently. If agreement is doubtful, compare the consequences of alternative allocation rules under the same capacity and constraints. Predictive accuracy alone cannot settle the choice. [2, 32, 33]

## 4.3 How do shared resources and outcome constraints change the choice?

Identify who shares the slots and budget, the accounting period, and whether unused capacity can move across groups or periods. Industrial allocation systems distinguish expected value, resource consumption, group budgets, and allocation cycles. For framing, the key is to specify **which actions are feasible together**. [34] Establish whether the count is a ceiling or a duty to fill places. Unequal costs or effects on other cases can invalidate a simple ranking. Count displaced work even if only selected cases receive advice.

### When individual ranking could be sufficient

**Can a complete batch be ranked by net benefit?** Use the slot definition in [Chapter III §2.2](../delivery/lists.md#22-specify-scope-deduplication-and-quantity). Suppose unselected cases retain the reference and the goal is to maximize total expected net benefit across the batch. A simple exchange argument applies when each selection adds a fixed $v_i$ independent of other selections, each uses one slot, and the slot count is the sole constraint. If the policy instead constrains a population proportion, determine how to allocate among cases tied at the boundary. [35]

- **Select at most $k$ cases.** Take the $k$ largest positive values, or all positive values if fewer than $k$ exist. With spare slots, adding a zero-value case leaves the total unchanged. Apply the approved tie rule at the boundary.
- **Fill all available places up to $k$.** With $n$ eligible cases and the same assumptions, take exactly $\min(n,k)$ cases. Even a negative value can occupy a required place. If $n<k$, establish that the eligible pool is complete.
- **Select exactly $k$ cases.** Verify that enough feasible cases exist, then take the $k$ largest values. This may force the inclusion of cases with negative net benefit. Explain the cost to the person responsible for the rule. Only an authorized change can turn a required count into a maximum.

Swapping a selected case for an unselected one with a higher value improves the total without using more slots. When fewer selections are allowed, dropping a negative value improves the total, as does filling an empty slot with an available positive value. **The argument fails if a swap can violate another constraint or if future options remain unknown when a decision is due.**

### When cases compete or interact

Start with the feasible actions, the alternative each would replace and their effects across the full population.

| Change | Shared conditions to specify | Consequence for the choice |
|---|---|---|
| Actions use different amounts of a resource. | If unselected cases consume none, require $\sum_{i\in S}w_i\leq W$ for selected set $S$ and batch capacity $W$. Give the units of $w_i$ and retain any slot limit. | With indivisible actions, selecting by net benefit or benefit per unit of resource can miss a better feasible combination. An early choice may leave unusable capacity. |
| One case has several mutually exclusive actions. | State whether a case may receive none, how many actions it may receive, and the value and consumption of each against a common reference. | If several top options concern the same case, the choice among them depends on the options for other cases. |
| Groups have separate budgets or consumption is uncertain. | Distinguish a limit for each group and batch from one on overall expected expenditure. Assign responsibility for reserves, stopping, or reassignment if spending could overrun. | Meeting the budget on average cannot ensure feasibility in each batch. One group's surplus may be unavailable to cover another's overrun. |
| Requests arrive one at a time and share capacity for a period. | Give each decision's waiting limit, whether it can be reversed, and how outstanding commitments count against capacity. | Using the last slot now excludes later opportunities. A ranking available only at the end can serve as a retrospective comparison. [36] |
| A group or outcome must meet a binding requirement. | Give the group, denominator, period, bounds, and basis for assessment. List minimum coverage and maximum false positive rates separately for each relevant group. | Even an exchange that uses no extra slots may leave a group below its coverage requirement. Gains elsewhere cannot offset a breach. [37, 38] |

**Can another action use the capacity saved?** When the reference also uses resources, account for each resource pool and period separately. If use under both choices is comparable and additive, subtract the full batch's reference consumption from total capacity. Check the sum of proposed changes in consumption against the remainder. A negative change releases capacity. Credit it against other demands only if someone with authority can transfer it to an eligible use when needed. Keep separate limits for resources that shifts, location, or skill requirements prevent people from sharing.

The same expenditure can reduce net benefit and restrict feasible choices. Count it only once in net benefit. For a budget expressed as expected spending, specify the sources of randomness and the population and period over which the expectation applies. A population rule allowing fractional allocations does not by itself specify an executable set of indivisible actions for each batch. [34, 35, 39]

**How many slots should remain available for later requests?** First check whether deadlines allow nearby requests to be batched. For immediate, irreversible decisions, specify when to reserve slots, adjust the threshold, or release a reserve in light of remaining capacity and time, expected arrivals, and the distribution of benefits among later requests. Excessive reserves can leave slots unused. Exhausting them early can displace more valuable actions. See §4.4 for choices across periods. [36]

In practice, a team can update the next period's available budget from spending to date and expected spending on outstanding commitments. [34] If the limit must hold at all times, reserve enough to cover those commitments. Deducting their expected cost alone cannot guarantee compliance. Define the permitted alternatives and who takes over when the remaining capacity cannot cover the next action.

**When can compliance be confirmed?** With known group membership and fixed counts of eligible cases, check each group's selection rate as soon as the list is final. If the denominator changes with arrivals or a false positive rate requires later outcomes, specify what can be verified at decision time, when to reassess, and how to handle insufficient evidence. A zero denominator leaves a rate undefined and requires a prior agreement on how to proceed. Distinguish an upper bound on a population probability, a rate measured per period, and a limit that must hold in every batch. Meeting a sample constraint cannot establish compliance in every future batch. If no combination is feasible or the required guarantee is unavailable, refer the conflict to the person responsible for the rule. Expected gains cannot authorize a relaxation. [37, 38]

**What does the sum of estimated net benefits for selected cases establish?** The expected net benefit $v_i$ in §4.2 must be estimated. When the top $k$ are selected by $\hat{v}_i$, overestimation can push a case above the cutoff. Even when the total for every fixed feasible set has an unbiased estimate, using the same estimates to choose the largest total and report it can overstate the selected set's expected benefit. If the estimates are already the correct conditional expectations given all information used for selection, selection alone introduces no such bias on average. [40]

Label the sum as a model estimate. To assess realized gains, fix the allocation rule and ask validation to compare it with the reference under the same resources and deadlines using evidence independent of selection. In sequential decisions, use only information available at each decision. Independent evaluation still requires the comparability and feedback conditions in [§3](evidence.md#3-determine-which-questions-the-records-can-answer). [33, 36]

## 4.4 Which consequences require comparisons across cases or time?

**If a case receives the same action, could a change in other cases' actions still affect its outcome?** Other cases may simply occupy the slots needed to act. That is a feasibility constraint. **Causal interference** arises when, even with this case's action held fixed, others' actions can change its outcome through waiting, competition, or contact. Specify who can affect whom, how each policy allocates actions across the group, and who is affected without receiving the action directly. Adding individual gains under one allocation will generally fail to predict the outcome under another. [41]

**Would today's choice still be worthwhile under a different follow-up rule?** The current decision can change information, eligibility, remaining resources, and available actions at the next decision. For long-term outcomes, specify which history guides each new choice, when decisions end, how consequences accumulate, and what happens to obligations outstanding at the end. Hold the follow-up rule fixed to compare first steps. To compare a sustained change in policy, describe both complete policies. Maximizing immediate gain at each step may sacrifice a more valuable opportunity later. [5, 42]

While these dependencies remain unresolved, retain supported predictions for individual cases and withhold any claim that the ranking is an allocation ready to execute. Solution design selects methods for estimating outcomes and making constrained decisions.

## Sources

[1] Kleinberg J, Ludwig J, Mullainathan S, Obermeyer Z (2015). [Prediction Policy Problems](https://doi.org/10.1257/aer.p20151023). *American Economic Review*, 105(5), 491–495.

[2] van Geloven N, Keogh RH, van Amsterdam W, et al. (2025). [The Risks of Risk Assessment: Causal Blind Spots When Using Prediction Models for Treatment Decisions](https://doi.org/10.7326/ANNALS-24-00279). *Annals of Internal Medicine*, 178(9), 1326–1333.

[5] Luijken K, Morzywołek P, van Amsterdam W, et al. (2024). [Risk-Based Decision Making: Estimands for Sequential Prediction Under Interventions](https://doi.org/10.1002/bimj.70011). *Biometrical Journal*, 66(8), e70011, §2.

[27] Elkan C (2001). [The Foundations of Cost-Sensitive Learning](https://cseweb.ucsd.edu/~elkan/rescale.pdf). *International Joint Conference on Artificial Intelligence 2001*, loss matrix and binary classification threshold.

[28] scikit-learn developers. [Tuning the decision threshold for class prediction](https://scikit-learn.org/stable/modules/classification_threshold.html). *User Guide*, §3.3.

[29] Kent DM, van Klaveren D, Paulus JK, et al. (2020). [The Predictive Approaches to Treatment effect Heterogeneity (PATH) Statement: Explanation and Elaboration](https://doi.org/10.7326/M18-3668). *Annals of Internal Medicine*, 172(1), W1–W25, Figure 1 and Recommendation 10.

[30] Haupt J, Lessmann S (2022). [Targeting customers under response-dependent costs](https://doi.org/10.1016/j.ejor.2021.05.045). *European Journal of Operational Research*, 297(1), 369–379.

[31] Athey S, Wager S (2021). [Policy Learning With Observational Data](https://doi.org/10.3982/ECTA15732). *Econometrica*, 89(1), 133–161, feasible policies and constraints.

[32] Ascarza E (2018). [Retention Futility: Targeting High-Risk Customers Might Be Ineffective](https://doi.org/10.1509/jmr.16.0163). *Journal of Marketing Research*, 55(1), 80–98.

[33] Yadlowsky S, Fleming S, Shah N, et al. (2025). [Evaluating Treatment Prioritization Rules via Rank-Weighted Average Treatment Effects](https://doi.org/10.1080/01621459.2024.2393466). *Journal of the American Statistical Association*, 120(549), 38–51, §1 and evaluation conditions after Definition 1 in §2.

[34] Tulasyan R, Aggarwal B (2026). [Beyond Prediction: Solving the Multiple Knapsack Problem at Scale: How Uber Optimizes Incentives](https://www.uber.com/us/en/blog/solving-multiple-knapsack/). *Uber Engineering*, group budgets, costs, and budget pacing.

[35] Luedtke AR, van der Laan MJ (2016). [Optimal Individualized Treatments in Resource-Limited Settings](https://doi.org/10.1515/ijb-2015-0007). *The International Journal of Biostatistics*, 12(1), 283–303, §2.

[36] Balseiro S, Lu H, Mirrokni V (2020). [Dual Mirror Descent for Online Allocation Problems](https://proceedings.mlr.press/v119/balseiro20a.html). *ICML*, PMLR 119, 613–628, §2, Equations 2 and 3 and Algorithm 1.

[37] Agarwal A, Beygelzimer A, Dudík M, et al. (2018). [A Reductions Approach to Fair Classification](https://proceedings.mlr.press/v80/agarwal18a.html). *ICML*, PMLR 80, 60–69, §2, constraints conditional on group and true class.

[38] Cotter A, Gupta M, Jiang H, et al. (2019). [Training Well-Generalizing Classifiers for Fairness Metrics and Other Data-Dependent Constraints](https://proceedings.mlr.press/v97/cotter19b.html). *ICML*, PMLR 97, 1397–1405, §1, sample constraints and generalization.

[39] Sverdrup E, Wu H, Athey S, Wager S (2025). [Qini Curves for Multi-Armed Treatment Rules](https://doi.org/10.1080/10618600.2024.2418820). *Journal of Computational and Graphical Statistics*, 34(3), 948–960, §2.

[40] Smith JE, Winkler RL (2006). [The Optimizer’s Curse: Skepticism and Postdecision Surprise in Decision Analysis](https://doi.org/10.1287/mnsc.1050.0451). *Management Science*, 52(3), 311–322, §2.3, Proposition 1, and §3, Proposition 2.

[41] Hudgens MG, Halloran ME (2008). [Toward Causal Inference With Interference](https://doi.org/10.1198/016214508000000292). *Journal of the American Statistical Association*, 103(482), 832–842, §§2–3.

[42] Murphy SA (2003). [Optimal Dynamic Treatment Regimes](https://doi.org/10.1111/1467-9868.00389). *Journal of the Royal Statistical Society: Series B*, 65(2), 331–355.
