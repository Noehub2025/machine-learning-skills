# 4. Compare choices using the information available at the time and the opportunities that remain

## 4.1 Which decision could change if the recipient waited longer?

Earlier and later delivery differ both in the evidence available and in what the recipient may still do with it. Research on early classification considers the costs of errors and delay together. In an actual process, first identify which opportunities would disappear and which results would become irreversible. Then ask whether waiting could yield information sufficient to change the choice. [32]

For each formulation, start timing at the request trigger $t_s$ as in [Chapter V §3.3](../conditions/deadlines.md#33-determine-what-the-timing-evidence-supports). Following [Chapter II §3.3](../use/timing.md#33-check-whether-the-decision-can-change-and-the-action-can-finish-in-time), distinguish when the result is usable ($t_r$), when the recipient can first use it ($t_u$), the last opportunity to revise the decision ($t_d$), and the action completion deadline ($T$). For staged delivery, specify which step can use each portion.

**Check both deadlines for each option that could change the decision.** Under [Chapter V §3.2](../conditions/deadlines.md#32-check-both-the-revision-deadline-and-the-action-deadline), allow time from $t_u$ for verification and approval so the revision can take effect by $t_d$. Check that execution can also finish by $T$. Apply the agreed rule for equality at each deadline. With overlapping work, count only the remaining work on each path. If the early result permits preparation alone, apply both checks to the later decision, crediting only preparation that can be reused.

If the only new permission is to preview a result, check the snapshot's observation time, time of use, and maximum age under [Chapter V §1.2](../conditions/information.md#12-reconstruct-the-version-available-at-the-time). Permission to prepare from a snapshot older than the usual limit does not qualify it for a formal decision. The original obligation to provide the missing material remains in force.

| Condition | Deliver the usable part immediately | Wait for complete material and deliver the full result |
|---|---|---|
| What can the recipient do now? | Which preparation will remain useful? Will the recipient commit resources, change action, or publish externally? | During the wait, is there a default action, another route, or work that must continue? |
| What can later material change? | Once it arrives, can the parties identify and notify those affected, withdraw a result, or revise a decision? | How likely is the material to arrive by then? What happens if it is still missing? |
| When does the opportunity close? | Which decisions can still change in time for execution? Do early commitments displace later opportunities? | After waiting, which decisions can still change in time for execution? How much of the originally preventable harm remains avoidable? |
| What counts in the comparison? | Credit only work actually completed early that remains useful. Add updates, checks, and rework. | Include losses during the wait, missed deadlines, and requests that never receive a result. Retain cases with incomplete material. |

**The intended use limits how long it is worth waiting.** More complete information alone cannot justify delay if every relevant decision is final by the time it arrives and it serves no later obligation, explanation, or review. If an early result supports preparation only, compare the time saved later with the work that has to be redone. Give no credit for earlier action that has yet to occur.

A proposed change from “confirm by the deadline that the action has taken effect” to “report by the deadline that the effect remains unverified” needs further terms. List the work the recipient must suspend, the risk of duplicate processing, who must continue investigating, and the final confirmation deadline. If an independent, authorized, timely verification route becomes available, first reconsider keeping the original commitment.

An immediate decision may use only history visible at the time, permitted forecasts, and the remaining allowance. If an alternative permits deferral, verify what information will arrive during the wait. Where early action itself changes later observations, evidence produced on the original path might never arise on the waiting path.

## 4.2 Which requests gain enough from human review?

When the required output stays the same but the requests requiring review change, ask how much loss a person could prevent for the same type of request. People may also struggle with cases the machine gets wrong. Conversely, some members of a group with good overall model performance may benefit from information only the reviewer has.

Given information $x$ available now, let $R_{\mathrm{direct}}(x)$ and $R_{\mathrm{review}}(x)$ be conditional expected losses under two permitted routes, direct handling and handling after review. Use final consequences for both. Let $c_{\mathrm{review}}(x)$ be the incremental review cost in the same units, excluding costs already in those losses. Suppose consequences add across requests, there is no shared resource limit or other interaction, and both routes meet mandatory conditions. The expected net improvement from review is

$$
G(x)=R_{\mathrm{direct}}(x)-R_{\mathrm{review}}(x)-c_{\mathrm{review}}(x).
$$

If the sole objective is to reduce total loss on this common scale, $G(x)>0$ favors review for this type of request. At $G(x)=0$, the two routes tie on this objective. Keep time, cost, and consequences separate if they cannot be converted defensibly. Even large expected savings cannot justify bypassing mandatory individual approval.

Research on algorithmic triage uses the difference in machine and human loss to assess the value of referral under conditions such as a fixed predictor and a limit on the expected referral rate. With several reviewers of different abilities and workload limits, the choice of reviewer matters too. Here $R_{\mathrm{review}}$ must reflect the advice reviewers actually see, waiting, revised decisions, and subsequent handling. Accuracy measured for people working alone may differ from performance after seeing advice. [33, 34]

**Outcomes among referred cases alone are insufficient.** Directly handled and referred requests often differ from the outset. A difference in their observed means cannot simply stand in for the difference in losses at the same $x$. When review load affects waiting and judgment quality, expanding referral may make even past review outcomes inapplicable. Compare the entire process under each division of work.

**With limited review capacity, identify the work that referral would displace.** If $G(x)>0$, this review is worth considering in isolation. If the added workload would deprive others of review, compare $G(x)$ with the best alternative benefit forgone by using that capacity. Do not deduct the same loss again if it already enters the review cost.

Suppose staff time comes from a single interchangeable pool and the marginal opportunity cost per hour is approximately constant over the hours needed. Write it as $\lambda\ge 0$. If the review needs $w(x)>0$ additional hours and this opportunity cost has yet to be deducted from $G(x)$, use $G(x)>\lambda w(x)$ as an initial check. Equivalently, net improvement per hour must satisfy $G(x)/w(x)>\lambda$. Equality indicates a tie under this approximation. For indivisible reviews, different deadlines, or different skills, ranking by either total gain or gain per hour can miss the best combination. Compare feasible combinations under [Chapter IV §4.3](../actions/allocation.md#43-how-do-shared-resources-and-outcome-constraints-change-the-choice), then consider sequential arrivals and later opportunities in §4.3 below.

## 4.3 Compare the full allocation period when requests share slots

An additional check for one request can cost another its opportunity. If the current formulation requires an immediate commitment and the alternative permits waiting for the whole batch, establish whether waiting and withdrawal are allowed and how the wait affects early arrivals. Research on online resource allocation distinguishes information visible at successive decisions from a benchmark computed after the whole sequence is known. The best list in hindsight can measure opportunities forgone. It was unavailable as an alternative at the time. [35]

For each alternative, follow [Chapter IV §4.4](../actions/allocation.md#44-which-consequences-require-comparisons-across-cases-or-time) and [Chapter V §4.3](../conditions/capacity.md#43-how-much-can-be-committed-as-requests-arrive) through three parts of the period.

1. **Opening state.** Identify available pools, amounts committed but unsettled, separate reserves, and release times. Compare a switch from the same actual state. For sustained operation, differences in backlog carried from earlier periods are themselves outcomes.
2. **Decisions during the period.** Who gets an opportunity first? Who waits, loses a place, changes routes, or receives no service because the allowance is exhausted? Track resources occupied, whether they can be returned, and whether another case can use them within the period.
3. **Closing consequences.** Include unselected cases, those displaced who would have received service, remaining slots, and open work. If effects persist into the next period, extend observation or identify unassessed consequences at period end. Moving a burden into the next period creates no saving.

If outcomes for the whole population already include losses to displaced cases, avoid deducting the same opportunity cost twice. If the calculation covers only selected cases, investigate unselected cases and alternative uses. Where they cannot be assessed, describe the gain as limited to those selected.

Separate direct changes for one person from effects of that person's treatment on others. Processes running side by side can interfere through shared staff, equipment, or a common pool of candidates. Alternating processes over time can leave backlogs or delayed feedback. Research on interference and on experiments that switch conditions by time period explains why both the reach and duration of these effects matter. [36–38]

Introducing a new formulation for a few requests, operating both versions within one resource pool, and adopting it for everyone over the long term answer three different questions. Give validation the proportion switched, shared resources, permitted waits, and plausible duration of effects. Scaling a pilot gain in proportion to the population alone cannot establish the benefit of full adoption.

## 4.4 How far does the original evidence carry over?

Identify the conclusion each source originally supported and the first point of divergence between processes. Earlier records are generally reusable when source, permission, version, and timing requirements still match. For later evidence, check whether the conditions that generated it still hold.

| First change | What can be retained initially | Evidence needed for a new conclusion |
|---|---|---|
| Feedback expands beyond those who received action or review. | Facts actually observed for those people under the original process | Outcomes for newly included and untreated cases, completeness of the reasons for original selection, and whether outcomes under another action can be identified [39] |
| The number of candidates, display position, or default choice changes. | Original lists, positions shown, and recorded behavior | Who had an opportunity to see the items? Were unselected items unsuitable or unseen? How do recipients choose in the new layout? [40] |
| An action never used under certain conditions becomes permissible there. | Records for conditions and actions covered by the old process | Evidence about the new action's consequences. Reweighting by historical selection probabilities cannot produce outcomes for actions never taken. [41] |
| The same feedback arrives at a different time. | Original events and outcomes eventually verified | Can feedback inform a change to the current decision, the next update, and the acceptance decision? If updating earlier, check whether later choices change. [42] |
| A score, recommendation, or rule changes behavior once used. | Scope, measurement relationships, and outcomes before the change | Does the new behavior change events, information sources, request mix, or future training records? [43] |

**Distinguish three kinds of evidence.** Replaying old records under a new rule establishes what the program would return for known inputs. Generating results in parallel without letting them affect real decisions can establish outputs, timing, and resource needs, but leaves the full consequences of people acting on those results unobserved. To assess whether the new formulation improves outcomes, obtain comparable evidence of actual handling, behavior, and outcomes, or state the assumptions required to infer them.

When actions or opportunities for feedback change, revisit the historical reference in [Chapter IV §3.3](../actions/evidence.md#33-does-the-original-reference-still-apply-once-people-use-the-prediction). Then use [Chapter IV §2.1](../actions/change.md#21-which-step-changes-between-offering-advice-and-acting-on-it) to distinguish the effect of offering an arrangement from the effect of following it. If the commitment is to offer assistance to every eligible recipient, retain cases where advice was declined or never acted upon. When several interdependent terms change, comparing complete arrangements can support adopting one of them. Attributing improvement to a single term requires evidence that distinguishes its effect from the others.

**Will pilot performance persist?** Examine how the same staff change between first use and proficiency. Separately compare staff with different experience under similar loads in the same calendar period. Record each person's cumulative case count, request difficulty, and when training and extra supervision start and end. Unfamiliarity can add time early on. Exceptional care or assistance during a pilot may temporarily reduce omissions. Online experiments show that effects can grow or decline with exposure. Before-and-after means alone cannot separate familiarity from concurrent changes. [44]

If system prompts replace some independent verification, check whether people still detect errors the system fails to flag. In an automated monitoring experiment, participants with other duties detected faults less well under constant automation reliability than under reliability that varied over time. The researchers did not observe the same difference when monitoring was the participants' only task. [45] Check verification quality under ordinary and peak loads separately. Faster sign-off alone establishes neither proficiency nor superficial review. If the pilot has yet to cover operation after extra supervision ends, limit conclusions to the stages observed.

## Sources

[32] Dachraoui A, Bondu A, Cornuéjols A (2015). [Early Classification of Time Series as a Non Myopic Sequential Decision Making Problem](https://doi.org/10.1007/978-3-319-23528-8_27). *ECML PKDD*, LNCS 9284, 433–447.

[33] Okati N, De A, Gomez-Rodriguez M (2021). [Differentiable Learning Under Triage](https://proceedings.neurips.cc/paper/2021/hash/4c4c937b67cc8d785cea1e42ccea185c-Abstract.html). *NeurIPS*, 34, §3, theorem 3.

[34] Alves JV, Leitão D, Jesus S, et al. (2024). [Cost-Sensitive Learning to Defer to Multiple Experts with Workload Constraints](https://openreview.net/forum?id=TAvGZm2Rqb). *Transactions on Machine Learning Research*, workload constraints for multiple experts.

[35] Balseiro S, Lu H, Mirrokni V (2020). [Dual Mirror Descent for Online Allocation Problems](https://proceedings.mlr.press/v119/balseiro20a.html). *ICML*, PMLR 119, 613–628, §2, equations 2 and 3 and algorithm 1.

[36] Hudgens MG, Halloran ME (2008). [Toward Causal Inference With Interference](https://doi.org/10.1198/016214508000000292). *Journal of the American Statistical Association*, 103(482), 832–842, §§2 and 3.

[37] Kastelman D, Ramesh R (2018). [Switchback Tests and Randomized Experimentation Under Network Effects at DoorDash](https://careersatdoordash.com/blog/switchback-tests-and-randomized-experimentation-under-network-effects-at-doordash/). *DoorDash Engineering*, interference through shared resources.

[38] Bojinov I, Simchi-Levi D, Zhao J (2023). [Design and Analysis of Switchback Experiments](https://doi.org/10.1287/mnsc.2022.4583). *Management Science*, 69(7), 3759–3777.

[39] Lakkaraju H, Kleinberg J, Leskovec J, et al. (2017). [The Selective Labels Problem: Evaluating Algorithmic Predictions in the Presence of Unobservables](https://doi.org/10.1145/3097983.3098066). *KDD*, 275–284.

[40] Joachims T, Swaminathan A, Schnabel T (2017). [Unbiased Learning-to-Rank with Biased Feedback](https://doi.org/10.1145/3018661.3018699). *WSDM*, 781–789.

[41] Sachdeva N, Su Y, Joachims T (2020). [Off-policy Bandits with Deficient Support](https://kdd.org/kdd2020/accepted-papers/view/off-policy-bandits-with-deficient-support.html). *KDD*, actions outside the support of historical policies.

[42] Joulani P, György A, Szepesvári C (2013). [Online Learning under Delayed Feedback](https://proceedings.mlr.press/v28/joulani13.html). *ICML*, PMLR 28(3), 1453–1461.

[43] Perdomo JC, Zrnic T, Mendler-Dünner C, Hardt M (2020). [Performative Prediction](https://proceedings.mlr.press/v119/perdomo20a.html). *ICML*, PMLR 119, 7599–7609, §§1 and 2.

[44] Sadeghi S, Gupta S, Gramatovici S, et al. (2022). [Novelty and Primacy: A Long-Term Estimator for Online Experiments](https://doi.org/10.1080/00401706.2022.2124309). *Technometrics*, 64(4), 524–534.

[45] Parasuraman R, Molloy R, Singh IL (1993). [Performance Consequences of Automation-Induced “Complacency”](https://doi.org/10.1207/s15327108ijap0301_1). *The International Journal of Aviation Psychology*, 3(1), 1–23, experiments 1 and 2.
