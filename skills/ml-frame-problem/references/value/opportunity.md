# 2. Assess potential value

## 2.1 Hold conditions of use fixed and examine what a perfect answer could change

Suppose the recipient receives an exact answer to the proposed question at the intended time. Keep authority, available actions, staffing, other information and subsequent obligations fixed. Trace the effect of the answer on the limiting step. If capacity or authority also increases, separate the benefit of that change from the benefit of information.

For a choice of action, identify two possible answers that give the recipient reason to choose materially different feasible actions. Explain how the difference could improve the outcome. With shared capacity, treat the entire allocation as one action. A gain in one place can displace a larger gain elsewhere. When an action affects the outcome, establish which consequences must be compared before using a prediction under current practice to guide the choice. [6, 10, 18] See [Chapter IV §4](../actions/allocation.md#4-from-predicting-outcomes-to-choosing-actions).

A newly available action could be preferable in every case. Credit that gain to the expanded choice set. For given prior information, the decision benefit in §2.2 is strictly positive if every action chosen in advance has a positive probability of being strictly worse in expected utility than another feasible action once the answer is known. Switching between equally valuable actions adds no benefit.

**Would the same action remain optimal whatever the answer?** Compare choices across answers with the same prior information. Even if each answer leaves only one permissible action, different answers may require different actions. If a single action is optimal for all relevant answers, check the other uses below before stopping.

- **Do the same work with less effort.** Identify a step that can safely be shortened or omitted while meeting the delivery requirements. If verification repeats the entire original task, specify what savings remain.
- **Investigation and discovery.** State what the recipient could distinguish, examine or rule out and what progress would be observable. Even without reference labels, a grouping could help reviewers distinguish cases consistently or reduce the effort needed to confirm a finding. Within-group similarity alone does not establish either benefit. [5]
- **Direct delivery.** If the information or artifact has value in its own right, identify the obligation it fulfills. No further action need be assumed.

When several answers would be acceptable, consider the best possible fulfillment of the intended use under the agreed conditions. If even that would leave every relevant limitation intact, stop pursuing this contribution. If a change in content, timing or authority could serve the same purpose, compare formulations in [Chapter VIII §2](../alternatives/options.md#2-develop-alternatives-from-the-work-the-recipient-still-has-to-do).

## 2.2 Interpret the ideal comparison

When the consequences of actions can be specified, a decision analysis can separate the value of information from other gains. Let $I$ denote the information already available to the decision maker, $Z$ the exact answer, $A$ a fixed, finite, nonempty set of feasible actions and $U(a,\theta)$ the integrable utility of action $a$ in state $\theta$. Before deducting the cost of acquiring and using the answer, define

$$
V_0=\max_{a\in A}\mathbb E[U(a,\theta)\mid I],
\qquad
V_Z=\mathbb E\!\left[\max_{a\in A}\mathbb E[U(a,\theta)\mid I,Z]\mid I\right].
$$

The gross expected decision benefit of observing $Z$ is $V_Z-V_0$. It is nonnegative because an optimal decision maker can ignore the answer. It is zero if a currently optimal action remains optimal for almost every answer. Perfect knowledge of $Z$ can still leave other uncertainty about the decision. [7, 8]

For finite signals, the following condition makes this benefit an upper bound on the gross expected gain from a candidate signal. Given $I$ and $Z$, a randomized transformation must be able to reproduce the candidate signal's conditional distribution in each state without access to the state itself. Both comparisons must use the same actions and conditions of use. Average accuracy alone cannot establish this ordering. A change to delivery time or authority requires a new comparison. [8]

Let $B=\mathbb E[U(a_{\mathrm{cur}},\theta)\mid I]$ denote expected utility under current practice. Suppose the current action $a_{\mathrm{cur}}$ uses only $I$ and random variation independent of the state conditional on $I$. With the same constraints and accounting conventions,

$$
V_Z-B=(V_Z-V_0)+(V_0-B).
$$

The second term measures the scope for better use of existing information. Crediting the entire gap to prediction can obscure a more effective change in procedure. Include the recipient's own knowledge in $I$. If that knowledge is unclear, use the decomposition to guide the inquiry and defer quantitative attribution. [9, 11]

## Sources

[5] Hennig C (2015). [What are the true clusters?](https://doi.org/10.1016/j.patrec.2015.04.009). *Pattern Recognition Letters 64, 53–62*.

[6] Kleinberg J, Ludwig J, Mullainathan S, Obermeyer Z (2015). [Prediction Policy Problems](https://doi.org/10.1257/aer.p20151023). *American Economic Review 105(5), 491–495*.

[7] Rothery C, Strong M, Koffijberg H, et al. (2020). [Value of Information Analytical Methods: Report 2 of the ISPOR Value of Information Analysis Emerging Good Practices Task Force](https://doi.org/10.1016/j.jval.2020.01.004). *Value in Health 23(3), 277–286*.

[8] Rauh J, Banerjee PK, Olbrich E, et al. (2017). [Coarse-Graining and the Blackwell Order](https://doi.org/10.3390/e19100527). *Entropy 19(10), 527*.

[9] Fenwick E, Claxton K, Sculpher M (2008). [The Value of Implementation and the Value of Information: Combined and Uneven Development](https://doi.org/10.1177/0272989X07308751). *Medical Decision Making 28(1), 21–32*.

[10] Elmachtoub AN, Grigas P (2022). [Smart “Predict, then Optimize”](https://doi.org/10.1287/mnsc.2020.3922). *Management Science 68(1), 9–26*.

[11] Guo Z, Wu Y, Hartline J, Hullman J (2024). [A Decision Theoretic Framework for Measuring AI Reliance](https://doi.org/10.1145/3630106.3658901). *FAccT ’24*.

[18] Perdomo JC (2024). [The Relative Value of Prediction in Algorithmic Decision Making](https://proceedings.mlr.press/v235/perdomo24a.html). *ICML, PMLR 235, 40439–40460*.
