# 1. State the course of action the prediction assumes

**Does the recipient need to know what will happen, what a change in practice could achieve, or which action to take? How much of that work may the system do?**

A list ranked by risk under current practice identifies the cases most likely to suffer an adverse outcome if practice continues. To prevent as many such outcomes as possible with a limited number of slots, the recipient also needs to know who stands to gain most from a slot. A high-risk case may face the same risk after the intervention. A low-risk case may owe its low risk to the very measure under consideration for withdrawal. [1, 2]

First check **whether an approved decision rule already exists**. Identify the information it requires and whether the system supplies that information, applies the rule, or executes an approved decision. Revisit the available actions and who may weigh their consequences only if the rule needs to be chosen or revised. People and systems can divide responsibility for analysis, choice, and execution in different ways. [3]

Reuse any applicable benefit hypothesis in [Chapter I §5](../value/hypothesis.md#5-state-a-testable-hypothesis-about-the-benefit) and the use specification in [Chapter II §5.1](../use/terms.md#51-specify-six-conditions-for-each-use). Fix the cases in scope, the decision time, and the target period. If a delivery specification already exists under [Chapter III §6.1](../delivery/terms.md#61-add-only-conditions-that-affect-use), revisit only the terms that the assumed actions or the limits of authority could change. Each row below stands on its own.

| Recipient's question | Conditions to specify | What would answer the question? |
|---|---|---|
| What will happen under current practice? | How the current rule selects cases, actions, and timing | Predict the outcome under that rule, including the actions it would trigger. |
| What would happen under a specified action? | Who would receive which action, when it could take effect, and what would happen next | Predict the outcome for the target population under that course of action. Explain the basis for the prediction even if only one action is of interest. |
| How much would a change in practice achieve? | Both courses of action, a common starting point, the consequences, and how to express the difference | State the change relative to the reference and identify the population it applies to. |
| Which action should we choose? | Feasible actions, benefits, harms, costs, interactions, and constraints | Recommend a choice under the agreed trade-offs or identify the specific preference or evidence still needed. |

If the delivery obligation is limited to providing content or supporting an investigation and both use and authority are clear, apply the terms in [Chapter III §3](../delivery/content.md#3-specify-how-to-use-content-and-verify-findings). Define a comparison separately for any claim that the process improves outcomes. **Assessing whether to adopt a process and requiring the system to return an intervention effect for every request are distinct tasks.**

## 1.1 Which actions will still occur under current practice?

A **policy** is a rule that maps available information to actions. It may prescribe the same action for everyone or let a person decide whether to act, when to start, and when to stop. Describe the current policy in enough detail for another reader to answer these questions.

- Which cases and periods does the rule cover? If several versions coexist, which version applies to each case?
- What can the decision maker see at the time? Which cases require review, allow exceptions, or have to wait for a slot?
- After the initial decision, what new information triggers a delayed action, a change, or a reversal? Where does practice differ from the written rule?

A forecast of routine operations should include the exceptions, delays, and failures to act that occur under present conditions. A forecast assuming full compliance needs to state that assumption. Removing later actions from the input fields leaves their effects on historical outcomes intact. [4, 5]

**Give “no action” a time frame.** Even for the same cases and target period, these questions can have different answers. [4, 5]

| Assumed practice or event to count | Treatment of later actions |
|---|---|
| Continue the current policy | Retain the selection rule, including any action it might trigger now. |
| Defer action now, then resume usual practice | Change only this decision. Specify when the next review occurs and which information will guide it. |
| Withhold the specified action through the end of the target period | Exclude that action from now through the end of the period. List the alternatives and remedial actions still available. |
| Count events that precede the first action under the current policy | Allow action as usual. Count an event only if it occurs within the window and before the first action. Specify how to order simultaneous records. |

The last row changes the definition of the event. Even an exact count of events before the first action cannot establish what would happen if everyone went without that action throughout. Use the risk in the first row to answer the third only if the current policy would never trigger that action and all other arrangements match, or if separate evidence establishes that the two policies yield the same quantity of interest.

## 1.2 Whose outcome does a prediction under a specified action describe?

Let $X$ denote information available about a case at the forecast origin that the courses of action under comparison have not affected. Let $x$ be one set of values of $X$. Write $Y=1$ if an adverse event occurs in the target period. Let $A_{\mathrm{obs}}$ denote the action actually taken, $a$ a specified action, and $\pi$ a policy that selects actions according to circumstances. The **potential outcome** $Y^a$ is the outcome that would occur under $a$. For now, consider a single decision in one target population, with subsequent actions specified and no effect of other cases' actions on this case.

| Quantity | Question |
|---|---|
| $\Pr(Y=1\mid X=x,A_{\mathrm{obs}}=a)$ | Among cases with $X=x$ that actually received $a$ in the past, what was the risk of the event? |
| $r_a(x)=\Pr(Y^a=1\mid X=x)$ | What would the risk be if all cases with $X=x$ in the target population received $a$? |
| $r_{\pi}(x)=\Pr(Y^{\pi}=1\mid X=x)$ | What would the risk be if policy $\pi$ determined the action for each of those cases? |

The first row restricts the population by a choice already made. Even at the same $X$, earlier decision makers may have selected cases using information outside $X$. If that information also predicts the outcome, the cases selected may face a different risk from the full population even if everyone receives the same action. Moving from historical selection to the second row requires causal inference even when only one risk is requested. [6, 7] Directly calculating the first row also requires adequate outcome records, as [§3](evidence.md#3-determine-which-questions-the-records-can-answer) explains.

If $\pi$ is the current policy, compare the historical and intended settings in terms of case mix, how actions occur, external conditions, and outcome observation. With sufficiently similar conditions, outcomes for **all eligible cases** can support the forecast. Predicting routine operations rarely requires identifying each action's effect separately. Recheck the evidence if the same written rule will operate in a different population or with different resources. Waiting times and access to the action may change. [4, 8]

## 1.3 Specify the action in enough detail to distinguish its consequences

Start with one sentence defining the intervention, the change in practice under consideration.

> At [decision time], for [eligible cases], [actor] will carry out [action, intensity, and duration]. The action could first affect the outcome at [time]. Follow [rules for observation, adjustment, stopping, and substitution] thereafter.

**Which differences matter?** If versions of the same named action could have different consequences, specify the version or how cases receive different versions. If the existing mix is acceptable, record whom it covers and how it arises. A change in that mix can make the old average outcome inapplicable. [9]

**How far ahead should the specification extend?** Maintaining the initial decision and adapting it to later conditions are different policies even if the first action is identical. To compare only the first step, one can apply the same subsequent rule on both sides. If the first step changes the state on which the rule acts, the resulting sequences may still differ. Before prescribing identical later actions, check that both resulting states allow them. [5]

## Sources

[1] Kleinberg J, Ludwig J, Mullainathan S, Obermeyer Z (2015). [Prediction Policy Problems](https://doi.org/10.1257/aer.p20151023). *American Economic Review*, 105(5), 491–495.

[2] van Geloven N, Keogh RH, van Amsterdam W, et al. (2025). [The Risks of Risk Assessment: Causal Blind Spots When Using Prediction Models for Treatment Decisions](https://doi.org/10.7326/ANNALS-24-00279). *Annals of Internal Medicine*, 178(9), 1326–1333.

[3] Parasuraman R, Sheridan TB, Wickens CD (2000). [A Model for Types and Levels of Human Interaction with Automation](https://doi.org/10.1109/3468.844354). *IEEE Transactions on Systems, Man, and Cybernetics – Part A: Systems and Humans*, 30(3), 286–297, Figure 2 and Table 1.

[4] van Geloven N, Swanson SA, Ramspek CL, et al. (2020). [Prediction meets causal inference: the role of treatment in clinical prediction models](https://doi.org/10.1007/s10654-020-00636-1). *European Journal of Epidemiology*, 35(7), 619–630, Table 1.

[5] Luijken K, Morzywołek P, van Amsterdam W, et al. (2024). [Risk-Based Decision Making: Estimands for Sequential Prediction Under Interventions](https://doi.org/10.1002/bimj.70011). *Biometrical Journal*, 66(8), e70011, §2.

[6] Dickerman BA, Hernán MA (2020). [Counterfactual prediction is not only for causal inference](https://doi.org/10.1007/s10654-020-00659-8). *European Journal of Epidemiology*, 35(7), 615–617.

[7] Hernán MA, Robins JM (2006). [Estimating causal effects from epidemiological data](https://doi.org/10.1136/jech.2004.029496). *Journal of Epidemiology and Community Health*, 60(7), 578–586, discussion of standardization and identifiability and the appendix.

[8] Dahabreh IJ, Robertson SE, Tchetgen EJT, et al. (2019). [Generalizing causal inferences from individuals in randomized trials to all trial-eligible individuals](https://doi.org/10.1111/biom.13009). *Biometrics*, 75(2), 685–694, conditions for identifying mean potential outcomes.

[9] VanderWeele TJ, Hernán MA (2013). [Causal Inference Under Multiple Versions of Treatment](https://doi.org/10.1515/jci-2012-0002). *Journal of Causal Inference*, 1(1), 1–20, §§2–3.
