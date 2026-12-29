# 2. Develop alternatives from the work the recipient still has to do

## 2.1 Start with one change that could remove the limitation

Start with the intended outcome and the strongest improvement available under the current terms. Trace where the recipient loses an opportunity, incurs avoidable work or cannot meet an obligation. Ask which change would remove that limitation and what else must change for the recipient to benefit. An earlier estimate has little value if the recipient still lacks permission to act. Consider a change even when the current process meets every requirement. [1, 13]

| Current limitation | Possible alternative | What could be lost and how to judge the trade-off |
|---|---|---|
| Separate decisions depend on a single aggregate result. | Deliver by object, subgroup, or decision interval. Conversely, if only a total changes the plan, consider delivering that total directly. | Evidence may be too sparse for finer units. Aggregation can conceal losses to particular objects. Identify the decision that finer results would change. |
| Results for a fixed period arrive too late. | Locate the delay. If evidence arrives late, consider an earlier observation, a different information requirement, or a later decision. For slow processing or review, consider staged delivery or a change in who verifies the result. | A shorter target period alone gives no extra time to act. Consider predicting the remainder or issuing rolling updates only if they enable useful work sooner or redirect the decision to consequences still open to change. Identify excluded events and retain any obligation to assess the full period ([Chapter II §§3.2–3.3](../use/timing.md#32-distinguish-fixed-and-rolling-targets)). |
| A point estimate cannot distinguish cases needing different responses. | Return an interval, a probability of crossing a specified threshold, a candidate set, or an explanation with supporting evidence. | Can the recipient act on it under an existing rule? If the rule accepts only one input form, who converts and verifies it? |
| Several uses require similar content. | Share one verifiable result while preserving necessary separate notices, approvals, and supplementary deliveries. | Check each recipient's precision needs, permissions, validity period, and interpretation effort. Which uses would fail together? |
| A few cases lack essential information, and making everyone wait delays other requests. | Use conditions recognizable at the time to decide whether to ask, deliver early, abstain, or refer. | Who bears the wait? What happens if the information never arrives? Leave the choice open until there is evidence the conditions can be recognized. |
| The material exists, but the recipient cannot inspect it directly. | Compare verification by an authorized party returning only the permitted judgment, a request for broader access, and the existing manual check. | Check the basis for verification and disclosure separately, along with timing, retention, and responsibility for corrections. Existing restrictions apply until new rights are approved. |
| High-risk cases may gain little from available actions. | For allocating interventions, ask how outcomes would differ across feasible actions. | Apply [Chapter IV §4.2](../actions/allocation.md#42-when-can-risk-determine-who-receives-an-action). Ranking by benefit requires evidence about different actions. Risk records under current practice alone are insufficient. |
| Full automation would remove essential contextual checks. | Retain human decision authority and have the system collect evidence, flag discrepancies, or produce a verifiable draft. | Check reading and verification time, missed issues, and misplaced trust. Determine whether the time saved covers the new work. |

**Which alternatives deserve comparison?** For each proposed change, identify the cases it could help. Use evidence from the current process where available. If the service is new, start from the recipient’s required actions, constraints and time limits. Label any expected improvement as a hypothesis. Look for otherwise comparable cases where the proposed condition already holds. Did the recipient have time and authority to act? Was the limiting step still present? Such contrasts can weaken a proposed explanation even when they cannot establish the effect of a change. If a requirement creates a verified conflict, first examine changes that remove it while preserving the original use. Include any accompanying changes essential to make the proposal work.

Make each alternative specific enough to test. The following wording can be adapted.

> To preserve [intended outcome] for [affected party] under [conditions of use], change [current term] to [proposed term]. [Recipient] would carry out [revised work] using [evidence available and permitted at that time]. We expect [observable change] to improve [final outcome]. If [critical premise fails], retain [original arrangement or another alternative].

**Identify any change in the decision objective separately.** Moving from prioritizing investigations by risk to assigning intervention slots by benefit changes who gains, what action is taken, and how success is judged. Ask the responsible party whether to preserve investigation coverage, reduce adverse outcomes, or require both. If their priority is unsettled, state the cost of each objective. The model designer has no authority to replace them all with a quantity that is easy to estimate.

## 2.2 Can one result replace several deliveries?

List the answers each original recipient needs under [Chapter III §6.1](../delivery/terms.md#61-add-only-conditions-that-affect-use). For each answer, check whether the proposed result and the other information **available and permitted at the time of use** allow that recipient to recover the required judgment. Apply the precision and tolerance of the actual use. If only the decision must be preserved, full recovery of every original value may be unnecessary.

**Look for two admissible cases the new result would merge.** Suppose both cases yield exactly the same new result, the recipient has the same other information in each case, and the original requirements demand incompatible answers. Those inputs cannot guarantee a replacement. One verifiable counterexample rules out the guarantee. If none is found, still explain how and when the recipient can recover the answer and whether the material needed for conversion will remain available.

- Probabilities can yield a ranking once direction, ties, and precision are specified. Two sets of probabilities with identical ranks may put a case on opposite sides of a fixed threshold. If only threshold crossing matters, a flag computed from the agreed original values may suffice. If the recipient sets the threshold at the time of use, a single fixed flag will often be inadequate.
- Before replacing individual explanations with one summary, check whether the recipient must still locate a particular object, correct an individual result, or notify people separately. Two batches with the same total can require remedies for entirely different people.
- A generation task might replace a finished product ready for use with a draft, supporting evidence, and points to verify. Marking uncertainty may aid error detection and transfer part of the work of completion to the reader. Count the time to find omissions, verify flags, restore incorrectly changed content, and integrate a final version. Research on assisted editing examines editing behavior and final quality separately. The accuracy of individual suggestions cannot establish how well the entire task was performed. [14]

Recoverability establishes only that the information is sufficient. If the supplier previously guaranteed correctness and the recipient must now perform a conversion and bear the cost of errors, responsibility has shifted. If shared material would disclose something a recipient may not see, compare ways of supplying only what each recipient needs and may receive. Decide separately whether to share computation, delivery, and closure of the obligations.

## 2.3 When would a shortlist improve on a single recommendation?

Determine whether the obstacle is **finding a suitable candidate** or **choosing among available candidates**. For the first, inspect sources and omissions. For the second, the recipient's additional information may improve selection. Specify whether the recipient may inspect the evidence, request more information, decline to choose, or select an answer off the list.

Studies of shortlists have tested different changes. Experiments comparing single predictions with sets found that a set could help but become impractical if too large. A separate randomized experiment compared adaptive sets with fixed-length sets under the same coverage guarantee. Other research found that the effect of presenting a set, compared with a single prediction or a fixed number of top predictions, varied with task difficulty and set size. Restricting a person to the set also changes the actions available. These studies establish no universally appropriate list length. [15–18] If the recipient must choose from the list and the aim is one timely, acceptable choice, use the coverage bound below to rule out lengths that cannot improve on a single recommendation. Among the remaining lengths, try a short list first when review time is scarce. Test longer lists if the additional options could change the decision in time.

**What does coverage establish?** Apply the reasoning in [Chapter VII §5.3](../tasks/impacts.md#53-reassess-values-decisions-and-the-basis-for-evaluation-separately) one step later. There the question was whether the retrieved pool could produce a successful list. Here the question is whether the delivered list lets the recipient make a successful choice. Suppose each case has a defined set of acceptable answers, possibly more than one. The recipient must select one item from the list by the deadline. Neither a wrong choice nor a failure to choose counts as success. For the same eligible population, let $C$ denote the event that the delivered list contains at least one acceptable answer and $H$ the event that the final choice is acceptable and timely. If $\Pr(C)>0$, then

$$
\Pr(H)=\Pr(C)\Pr(H\mid C).
$$

The first factor measures the opportunity to choose correctly. The second also depends on recognition, adoption, and time. If $\Pr(C)=0$, success is impossible under this restriction and the conditional rate need not be defined. If answers outside the list are allowed, compute success as $\Pr(H\cap C)+\Pr(H\cap C^{\mathrm c})$, which also holds at zero coverage. In that case, coverage no longer bounds final success from above.

Let $p_{\mathrm{one}}$ be the final success rate of a single recommendation under the same standard. If selection is restricted to a shortlist with coverage $q>0$, **strictly improving this success rate** requires the probability of a timely correct choice given coverage to exceed $p_{\mathrm{one}}/q$. If $q\le p_{\mathrm{one}}$, even perfect, timely selection whenever the list provides an acceptable option cannot strictly improve success. Recalculate coverage after changing candidate sources or list length. If $q>p_{\mathrm{one}}$, next investigate how often people choose correctly and how long they take. Account for uncertainty on both sides of the threshold. A slight advantage in point estimates alone cannot establish improvement.

This check covers a single outcome. If errors have very different consequences, abstention can help, choices must jointly meet constraints, or several choices determine the outcome, compare the relevant losses and the complete result. If the recipient can inspect only the first item, check whether any permitted alternative channel can use the others. When only the first is usable, extra coverage on paper creates no extra opportunity for this choice.

## 2.4 What happens to human work when assistance gives way to automatic execution?

Separate information acquisition, analysis, choice, and execution. Greater automation at one step confers no authority over the next. Research on human collaboration with automated systems distinguishes improvement over a person working alone from improvement over the better of the two working alone. Actual choices also depend on cost and authority. A party forbidden to act independently cannot serve as a directly adoptable alternative. [19, 20]

| Work previously done by a person | Evidence needed before removing individual review |
|---|---|
| Supply context absent from records and detect stale or inapplicable material. | Which information previously changed decisions? Who can obtain and verify it before action? Which requests still need review when it is unavailable? |
| Exclude prohibited actions and verify exceptions and remaining allowances. | Who authorized each action type? How will eligibility be confirmed for this case? Who takes over if evidence is missing? |
| Detect duplicate processing or conflicting decisions for one object. | Can the automated executor see existing commitments, work in progress, and limits across requests? |
| Confirm after approval that the action took effect. | Which evidence distinguishes execution, acceptance alone, definite failure, and an unverified effect? Who investigates an uncertain status? |
| Handle objections, corrections, and remedies. | Which operations can be reversed, which allow only compensation, and which external effects will persist? Identify who must investigate and the latest opportunity to intervene. |

Verify three assumptions separately. Does the person have additional information? Is there time to use it? Can the person combine it correctly with the system's advice? Experiments varying access to context and predictions separately, along with studies imposing time pressure, give reasons to observe what people actually do. Combining only the correct parts of each party's independent judgments gives no defensible forecast of joint performance. [21, 22]

If automatic execution at the original threshold simply replaces individual approval, retain the prediction and threshold for now. Investigate actions previously rejected, modified, or delayed. Changes in action affect the scope of historical outcome and feedback records. If the proposal also calls for predicting outcomes under a specified action, define that quantity separately in [Chapter IV §1](../actions/reference.md#1-state-the-course-of-action-the-prediction-assumes).

Retrospective spot checks may detect problems but cannot prevent external effects that have already occurred. Compensation may fail, and concurrent work may limit which state can be restored. If approval must precede any effect, later review alone cannot meet the requirement. [23]

## Sources

[1] Keeney RL (1996). [Value-focused thinking: Identifying decision opportunities and creating alternatives](https://doi.org/10.1016/0377-2217%2896%2900004-5). *European Journal of Operational Research*, 92(3), 537–549.

[13] Google PAIR. [User Needs + Defining Success](https://pair.withgoogle.com/guidebook-v2/chapter/user-needs/). *People + AI Guidebook*, “Map existing workflows” and “Assess automation vs. augmentation.”

[14] Sarti G, Zouhar V, Chrupała G, et al. (2025). [QE4PE: Word-level Quality Estimation for Human Post-Editing](https://aclanthology.org/2025.tacl-1.64/). *Transactions of the Association for Computational Linguistics*, 13, 1410–1435.

[15] Babbar V, Bhatt U, Weller A (2022). [On the Utility of Prediction Sets in Human-AI Teams](https://www.ijcai.org/proceedings/2022/341). *IJCAI*, 2457–2463.

[16] Cresswell JC, Sui Y, Kumar B, et al. (2024). [Conformal Prediction Sets Improve Human Decision Making](https://proceedings.mlr.press/v235/cresswell24a.html). *ICML*, PMLR 235, 9439–9457.

[17] Zhang D, Chatzimparmpas A, Kamali N, et al. (2024). [Evaluating the Utility of Conformal Prediction Sets for AI-Advised Image Labeling](https://doi.org/10.1145/3613904.3642446). *CHI ’24*, human decisions by difficulty and set size.

[18] Straitouri E, Gomez Rodriguez M (2024). [Designing Decision Support Systems using Counterfactual Prediction Sets](https://proceedings.mlr.press/v235/straitouri24a.html). *ICML*, PMLR 235, 46722–46744.

[19] Parasuraman R, Sheridan TB, Wickens CD (2000). [A Model for Types and Levels of Human Interaction with Automation](https://doi.org/10.1109/3468.844354). *IEEE Transactions on Systems, Man, and Cybernetics – Part A: Systems and Humans*, 30(3), 286–297.

[20] Vaccaro M, Almaatouq A, Malone T (2024). [When combinations of humans and AI are useful: A systematic review and meta-analysis](https://doi.org/10.1038/s41562-024-02024-1). *Nature Human Behaviour*, 8(12), 2293–2303.

[21] Agarwal N, Moehring A, Rajpurkar P, et al. (2023). [Combining Human Expertise with Artificial Intelligence: Experimental Evidence from Radiology](https://doi.org/10.3386/w31422). NBER Working Paper 31422, revised August 2026.

[22] Swaroop S, Buçinca Z, Gajos KZ, Doshi-Velez F (2024). [Accuracy-Time Tradeoffs in AI-Assisted Decision Making under Time Pressure](https://doi.org/10.1145/3640543.3645206). *IUI ’24*.

[23] Microsoft (2026). [Compensating Transaction Pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/compensating-transaction). *Azure Architecture Center*, concurrent modifications, compensation failures, and human intervention.
