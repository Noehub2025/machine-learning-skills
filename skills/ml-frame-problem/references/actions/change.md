# 2. Define the change to compare

## 2.1 Which step changes between offering advice and acting on it?

Fix eligibility for the comparison. Trace both processes from the same starting point and mark **the first step at which they could differ**. Advice can change attention, waiting time, or another decision before anyone formally acts on it. When assessing collaboration between a person and a system, identify the reference process. It might involve a person working alone, the system working alone, or another feasible arrangement. An improvement over one does not establish an improvement over another. [10, 11]

| Claim | What to specify on each side | How to interpret departures from the plan |
|---|---|---|
| Offering advice improves the current process | Compare assignment to a process that offers advice with assignment to the existing process. Specify who can see the advice and what discretion they retain. | To assess the effect of assignment, keep cases in their assigned group even if advice failed to arrive, went unread, was declined, or never led to action. Check where each departure occurred. |
| Following advice improves outcomes | Specify the rule to follow, when to act, which exceptions count as adherence, and the comparison rule. | The target is the outcome under adherence to each rule. Restricting the analysis to those who actually adhered can reintroduce selection bias. |
| Carrying out a specific action improves outcomes | Specify the action and its alternative for the same target population. State whether communication, waiting, and subsequent handling also change. | If those steps differ too, the comparison reflects all the changes together. Attributing the effect to execution alone requires additional evidence. |

In randomized trials, the **intention-to-treat effect** compares assignment to different strategies, allowing departures from the plan. The **per-protocol effect** compares outcomes under adherence to each strategy. The same distinction applies to assignment and adherence in a work process. Regrouping by actual action after randomization can destroy comparability. Keeping the original groups still leaves any missing outcomes unresolved. [12, 13]

**Can we divide the overall improvement by the adoption rate to infer the effect of execution?** Usually no. The same action may occur in the reference process. Advice that people decline may still affect outcomes through other decisions.

With random assignment to two groups and a binary action, assignment may serve as an **instrumental variable**, a source of variation in whether the action occurs. Check that assignment changes the probability of action and affects the outcome only through that action. Define the versions of the action, rule out interference between cases, and justify **monotonicity**. Under monotonicity, assignment can leave some cases unchanged, but all cases whose action changes must change in the same direction. [14]

- If assignment can only encourage action, any case that would receive the action under the reference process must still receive it under the new process.
- If assignment can only discourage action, any case that would go without the action under the reference process must still go without it under the new process.

The ordering of the two action rates cannot rule out changes in both directions. Under the conditions above, with complete records of outcomes and actions, compute the difference in mean outcomes and the difference in action rates, each as new process minus reference process. The ratio of these two **population differences** is the **local average treatment effect (LATE)**. It measures the mean causal effect of taking the action versus withholding it among cases whose action would change with assignment. It generally does not describe all cases that actually received the action or all eligible cases. [14]

If the new process reduces action, keep the negative sign of the denominator. To report the effect of withdrawing the action versus continuing it, reverse the sign of the resulting ratio.

## 2.2 Align the start of the comparison, the onset of effects, and the target period

Following [Chapter II §3.2](../use/timing.md#32-distinguish-fixed-and-rolling-targets), let $t_0$ be the forecast origin and $[t_0+\tau,\ t_0+\tau+h)$ the target period, with $\tau\ge 0$ and $h>0$. Distinguish the period the forecast covers, the first point at which the two processes can diverge, and the period in which action can affect the outcome.

- **When does the comparison begin?** Align eligibility, available choices, and the start of outcome observation at the same decision opportunity. When prediction precedes decision, specify which question still covers cases that leave or experience the event in between. If execution can occur within a window, say how to count outcomes while waiting. Assigning cases to groups at the start according to later completion can cause **immortal time bias**. If the event precludes execution, every case classified as having completed the action must have remained free of the event until execution. [15]
- **Which steps can happen in time?** Following [Chapter II §3.3](../use/timing.md#33-check-whether-the-decision-can-change-and-the-action-can-finish-in-time), check when the result becomes available ($t_r$), when the recipient can start using it ($t_u$), the last opportunity to revise the decision ($t_d$), and the deadline for completing the action ($T$). Time to revise a decision may still leave too little time to act. Effects may take longer still.
- **Which consequences can still change?** If effects begin partway through the period and the question concerns the whole period, assess both courses of action over that same full period. When updating a forecast within the period, separate what has happened from what remains to predict, as in [Chapter III §1.1](../delivery/meaning.md#11-identify-the-object-and-the-time-the-result-describes). Attribute gains only to consequences the action can still change. An action may reduce the severity of an event that has occurred. Treat severity as a separate outcome and withdraw any claim of preventing that occurrence.

If no difference between the two processes can affect the specified outcome before the period ends, withdraw the claim of improvement for this period. Move the starting point and redefine the population only for an explicit new question about subsequent outcomes among cases still eligible when the action takes effect. If earlier practice affected who remained eligible, check comparability again. [5, 15]

## 2.3 State the direction, scale, and population of the difference

Use the same target population and period. Label the reference course of action $0$ and the candidate $1$. Either can be a complete policy. **The label $0$ need not mean inaction.** For conditions $x$, write the corresponding risks as $r_0(x)$ and $r_1(x)$. Let positive reductions indicate improvement. [16]

- **Absolute risk reduction** is $b(x)=r_0(x)-r_1(x)$. When risks are percentages, express the difference in percentage points.
- **Relative risk reduction** is $1-r_1(x)/r_0(x)$ for $r_0(x)>0$. At zero reference risk, the absolute difference remains defined. At very low reference risk, report both risks and the absolute difference alongside the relative reduction.
- **Population change** requires the same cases and weights on both sides, as in [Chapter II §2.2](../use/units.md#22-decide-whether-requests-or-objects-should-carry-equal-weight). For mutually exclusive groups covering the population, average the signed risk reductions using the group weights. For relative risk reduction, aggregate the two risks separately using the same weights. If the overall reference risk is positive, subtract the ratio of candidate risk to reference risk from one. Averaging group relative reductions with those same weights generally gives a different answer. When the policy changes the number of later requests, weighting each side by the requests it subsequently generates can change the population being compared.

**Does a risk reduction tell us the proportion of cases that benefit?** For a binary event at fixed $x$, cases with identical potential outcomes under both policies cancel, giving

$$
b(x)=
\Pr(Y^0=1,Y^1=0\mid X=x)
-\Pr(Y^0=0,Y^1=1\mid X=x).
$$

The first term is the fraction who would avoid the event because of the change. The second is the fraction who would experience it because of the change. Even exact marginal risks generally identify only the difference. [17] Decide which claim the recipient needs.

- **Mean benefit.** If the event has the same loss under either action, use the risk difference and incremental costs under [§4.2](allocation.md#42-when-can-risk-determine-who-receives-an-action). This comparison can support an investment decision even when the two fractions are unknown. If severity changes, compare expected losses directly.
- **Fraction benefiting.** If preventing the event defines improvement, write $p_+(x)$ for the first term and $p_-(x)$ for the second. Only when the change causes no new events does $p_+(x)=b(x)$. Without that assumption, use the following bounds from the two marginal risks. [47]

$$
\max\{0,r_0(x)-r_1(x)\}\le p_+(x)\le \min\{r_0(x),1-r_1(x)\},
\qquad p_-(x)=p_+(x)-b(x).
$$

The lower bound follows from the nonnegativity of both fractions. A case that benefits must experience the event under the reference and avoid it under the candidate, which gives the upper bound. Average the bounds over the same eligible population with the agreed weights to bound $p_+$ in [Chapter I §4.2](../value/comparison.md#42-establish-the-minimum-worthwhile-improvement). With only population risks, apply the bounds to those risks directly. If the risks are estimates, account for their uncertainty before comparing a bound with a requirement.

**Which cases benefit?** Even an exact fraction does not identify the individuals in general. For prioritization, use evidence on how expected benefits, costs, and constraints vary across cases ([§§4.2–4.3](allocation.md#42-when-can-risk-determine-who-receives-an-action)). State separately whether the task requires identifying actual individual effects.

For time, quality, or other continuous outcomes with finite expectations, compare means and state which direction is desirable. If the concern is the burden in the tail of a distribution, distinguish a difference between two outcome quantiles from a quantile of the within-case differences in potential outcomes. The latter depends on how outcomes pair within cases and generally cannot be recovered by subtracting two quantiles. [18] Keep quality losses and time savings separate when there is no defensible common unit, and specify which losses are unacceptable.

## Sources

[5] Luijken K, Morzywołek P, van Amsterdam W, et al. (2024). [Risk-Based Decision Making: Estimands for Sequential Prediction Under Interventions](https://doi.org/10.1002/bimj.70011). *Biometrical Journal*, 66(8), e70011, §2.

[10] Ben-Michael E, Greiner DJ, Huang M, et al. (2025). [Does AI help humans make better decisions? A statistical evaluation framework for experimental and observational studies](https://doi.org/10.1073/pnas.2505106122). *Proceedings of the National Academy of Sciences*, 122(38), e2505106122.

[11] Vaccaro M, Almaatouq A, Malone T (2024). [When combinations of humans and AI are useful: A systematic review and meta-analysis](https://doi.org/10.1038/s41562-024-02024-1). *Nature Human Behaviour*, 8(12), 2293–2303.

[12] Higgins JP, Savović J, Page MJ, et al. (2024). [Chapter 8: Assessing risk of bias in a randomized trial](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-08). *Cochrane Handbook for Systematic Reviews of Interventions*, version 6.5, §8.2.2.

[13] European Medicines Agency (2020). [ICH E9 (R1) addendum on estimands and sensitivity analysis in clinical trials to the guideline on statistical principles for clinical trials](https://www.ema.europa.eu/en/documents/scientific-guideline/ich-e9-r1-addendum-estimands-and-sensitivity-analysis-clinical-trials-guideline-statistical-principles-clinical-trials-step-5_en.pdf). EMA/CHMP/ICH/436221/2017, Appendix A.3.1–A.3.3.

[14] Angrist JD, Imbens GW, Rubin DB (1996). [Identification of Causal Effects Using Instrumental Variables](https://doi.org/10.1080/01621459.1996.10476902). *Journal of the American Statistical Association*, 91(434), 444–455, Assumptions 1–5 and Proposition 1.

[15] Hernán MA, Sauer BC, Hernández-Díaz S, et al. (2016). [Specifying a target trial prevents immortal time bias and other self-inflicted injuries in observational analyses](https://pmc.ncbi.nlm.nih.gov/articles/PMC5124536/). *Journal of Clinical Epidemiology*, 79, 70–75, §§2–4.

[16] Higgins JP, Li T, Deeks JJ (eds., 2024). [Chapter 6: Choosing effect measures and computing estimates of effect](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-06). *Cochrane Handbook for Systematic Reviews of Interventions*, version 6.5, §6.4.1.

[17] Gadbury GL, Iyer HK, Albert JM (2004). [Individual treatment effects in randomized trials with binary outcomes](https://doi.org/10.1016/S0378-3758(03)00115-0). *Journal of Statistical Planning and Inference*, 121(2), 163–174.

[18] Bitler MP, Gelbach JB, Hoynes HW (2008). [Distributional impacts of the Self-Sufficiency Project](https://doi.org/10.1016/j.jpubeco.2007.07.001). *Journal of Public Economics*, 92, 748–765, interpretation of quantile effects.

[47] Mueller S, Li A, Pearl J (2022). [Causes of Effects: Learning individual responses from population data](https://ftp.cs.ucla.edu/pub/stat_ser/r505.pdf). University of California, Los Angeles, Technical Report R-505, §2, equations (3)–(5).
