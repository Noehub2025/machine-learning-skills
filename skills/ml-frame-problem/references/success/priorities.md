# 5. Decide which losses cannot be offset and what constitutes improvement

## 5.1 State binding constraints before acceptable trade-offs

For each constraint, ask **when could the first violation occur, and how soon could anyone establish compliance?** These times may be far apart.

| Scope of commitment | When must it hold? | What evidence answers the question? |
|---|---|---|
| Advance guarantee | Before committing or starting work, the guarantee must cover every permitted case in scope. | Check premises, limits, and evidence covering all permitted cases. A possible case that would violate the requirement and cannot be ruled out defeats a claim of full assurance. |
| Continuous limit | Every constrained instant or actual operation must comply. | Check permissions, concurrent use, outstanding commitments, and limits then in force. A restored closing balance cannot establish compliance throughout. |
| Separate target for each batch | Assess each batch against its agreed denominator and threshold. | Keep batch results separate. A surplus in another batch cannot offset a failure. |
| Observed rate for a specified period | Assess actual outcomes for applicable units in that period. | Retain period counts and unresolved cases. Use [§4.3](rates.md#43-determine-what-incomplete-outcomes-or-denominators-already-establish) for an early decision where possible. |
| Required success probability in a target population | The claim applies under the specified use conditions, population distribution, and mode of operation. | Validation assesses the support for the claim given the observations, dependencies, and uncertainty. Revisit applicability if future conditions change. |

**How will the system prevent prohibited harm?** Full observation establishes the failure rate in a batch. Even zero observed failures cannot establish zero probability of future failure. [42] Preserve a prohibition that applies to every case unless an authorized party expressly allows a nonzero failure rate.

For rare but serious events such as unauthorized execution or disclosure to an unauthorized recipient, require controls before actions take effect or information leaves the system. Check that the acting party has only the necessary permissions. Verify that authorization checks or isolation cover each route by which an action can take effect and that the system can block action when authorization evidence is missing. Targeted boundary and adversarial tests can examine whether the controls hold under unusual conditions. [43, 44] Record separately the routes covered by the controls, the conditions actually tested, and the risks that remain. When advance assurance is mandatory, an incident-free trial cannot justify release if the evidence leaves critical routes unaccounted for.

**What governs release, continued operation, and rollback?** Release approval admits a version to a particular scope of use. Actual service records determine ongoing compliance. Suspension, reduced service, or rollback may become necessary before the accounting period ends. [3, 45] Define the terms for each decision.

- **Release.** Specify who approves which scope of use, for which version, against which reference process, population, observation window, and evidence standard. A limited approval confers no broader permission.
- **Continued operation.** Distinguish requirements assessed across all applicable requests in operation from those that apply individually or within groups. State which findings remain provisional when feedback is late and when to revisit them.
- **Suspension and recovery.** Define how to respond to one prohibited event, accumulated breaches in a window, and loss of critical monitoring. Identify who can suspend service, transfer work to people, or roll back. Confirm that the fallback process still has authority and capacity. Specify evidence for resuming service. Reverting to an earlier version leaves prior external effects to be checked under [§1.3](closure.md#13-identify-what-delegated-execution-must-establish).

The same measure can inform all three decisions with different windows, thresholds, and decision makers. If a short-lived anomaly triggers suspension, act under those terms even when the long-run mean remains within limits. Retain the original window and denominator for the final compliance decision.

**Resolve trade-offs in order.**

1. **Check each condition that admits no compensation.** Identify what a single failure disqualifies. Existing rules or an authorized party determine whether it invalidates one delivery, a whole batch, or eligibility for a particular use. An improved overall average cannot offset a breach of a mandatory group minimum.
2. **Specify how the remaining conditions combine.** Distinguish meeting all targets, improving at least one outcome while keeping the rest within limits, and comparing outcomes in priority order. If all are mandatory, one confirmed failure suffices to reject. With no counterexample and some necessary facts unknown, leave the decision open. If any of several alternatives suffices, confirming one settles that requirement.
3. **Weigh only the changes that may offset each other.** If quality comes first, specify the level or range of acceptable differences at which cost becomes relevant. If weights are necessary, state the initial and final value of each change, who considers the changes equivalent, the basis for conversion, and the range where it applies. Recheck weights when measurement units or score ranges change. Without an accepted conversion, show the gains and losses separately for the authorized party to decide.

Guidance on decisions with multiple criteria distinguishes minimum requirements from performance differences that may offset each other. Industrial experiments can also use distinct criteria for primary outcomes, mandatory limits, and the validity of the experiment. [46, 47] If evidence establishes that another feasible alternative is at least as good in every relevant respect and better in at least one, exclude the dominated option even before priorities are settled. Failure to establish superiority alone cannot establish equivalence. When an authorized change makes a mandatory limit a preference, confirm the acceptable loss and priority again. The loss may still matter.

## 5.2 Preserve the official score and check whether it represents the intended outcome

Preserve the official rule. Identify the consequence the score may omit and whether the required delivery would still serve its purpose if fulfilled. If it would, retain the task and ask validation about the broader claim. Compare [alternative definitions](../alternatives/opportunity.md#13-locate-the-discrepancy-when-a-metric-improves-but-the-outcome-worsens) only if the obligation itself may need to change.

Record the version of the official rule, eligible population, result scored, weights, treatment of missing and invalid deliveries, aggregation order, preferred direction, threshold, and stage at which rounding occurs. If only the official score matters, apply the specified procedure. A claim that outcomes improved also needs evidence linking that score to actual use.

### Check which comparison the evidence supports

| Scope of comparison | What can it establish? | What to check before generalizing |
|---|---|---|
| Units covered by official scoring | Do results in scope meet the official rule? | How does the score treat missing deliveries, unlabeled cases, and other routes? |
| Units available for paired comparison | When two results can be assessed on the same request and evidence, which are better, equal, or worse? | Which requests lack a pair? Do the processes affect eligibility for pairing? Can both claimed consequences be observed? |
| Full population for assessing benefit | What net change does offering the candidate process to the original population produce relative to the agreed reference? | Which consequences are observable and which require estimation? Check for omitted abstentions, cancellations, referrals, unselected cases, and effects in later periods. |

Before inferring benefit from a higher official score, ask what could raise it while the intended outcome stays the same or worsens. Ask this even if the outcome is still pending. Use [Chapter VIII §1.3](../alternatives/opportunity.md#13-locate-the-discrepancy-when-a-metric-improves-but-the-outcome-worsens) to check records, the property measured and the delivery itself, in that order. Check whether difficult requests left the scoring population, generated content catered to the evaluator, or short-term activity displaced a longer-term benefit. A signal positively associated with the goal under current practice can move in the opposite direction after a process change. Research on surrogate measures and long-term recommendations illustrates this risk. [48, 49]

- **The measure omits an important consequence.** If the required content and its use remain appropriate, preserve the official score and identify the missing populations, periods, or aspects of quality. Ask validation to establish how far the evidence supports a claim of benefit.
- **Fully compliant delivery still fails the purpose.** If even a perfect delivery leaves the recipient unable to do the work, identify the missing information, authority, or usable time. Use [Chapter VIII §2](../alternatives/options.md#2-develop-alternatives-from-the-work-the-recipient-still-has-to-do) to examine the costs of changing the result, recipient, or completion conditions.
- **The evidence cannot distinguish these explanations.** Link the original delivery, actual use, and final consequences for the same requests. If the link is missing, retain the explanations that the available evidence cannot distinguish. They can coexist. The official rule remains in force until an authorized change.

## 5.3 Whose outcomes count when a process or allocation rule changes?

**Offering advice.** To assess the effect of offering advice to eligible users, start both groups at the agreed point of assignment to the process that offers advice or to the reference process. Keep requests with the process originally assigned, including cases where users ignored the advice, declined it, reversed a decision after adopting it, or needed rework. Restricting the comparison to adopters mixes the effect of advice with differences in when people choose to adopt it. Separate scores for a person and a tool cannot establish their joint performance. [50, 51] Retaining all requests helps prevent omissions. If the original assignments provide no comparable groups, validation still needs to assess whether attribution is possible.

**Saving time.** Fix the scope of work, degree of completion, and minimum final quality. Compare total effort over the same start and end conditions. Include preparation, reading, verification, revision, rework, handover, and the work of those taking over. Sum each person’s hours, even for simultaneous work. For elapsed time, count an overlapping interval once. A claim of cost reduction also requires checking whether the released time is reusable and expenses actually changed under [Chapter V §4.4](../conditions/capacity.md#44-can-time-saved-become-usable-capacity-or-lower-expenditure). Faster drafting, perceived time savings, or less work for one role alone cannot establish total hours saved. [52] If the candidate process leaves more work abandoned, assess the consequences of incomplete delivery before attributing fewer hours to efficiency.

**Allocating scarce resources.** Fix the rule version, available capacity, arrival process, priorities, and treatment of requests after capacity runs out. Against a common reference, establish who receives service, who waits longer or loses a later opportunity, and who finishes by another route. When selecting one person changes others’ opportunities, assess total consequences over the population and period sharing the allocation. Selected participants may benefit while others lose out. [53]

**Keep estimates used for selection separate from observed gains.** When estimated net benefits determine a list, overestimation can increase the chance of selection. Even if individual estimates are unbiased before selection, their sum among selected cases may overstate the realized benefit. [54] If the same results also informed the choice of threshold or rule, reported performance on those results is itself subject to selection. [55] Fix the rule and reference to assess, then ask validation to compare them on evidence that played no part in the relevant choice. If the evaluation covers the entire procedure for repeatedly selecting rules from data, report the result for that procedure. It supplies no independent measurement of the rule fitted on the final occasion. [56]

**What must improve?** Compare delivered versions directly when both are available for the same unit under the agreed terms. When only one action can occur, distinguish an improvement in the population mean, a minimum fraction who must benefit, a limit on the fraction harmed, and a requirement to identify individual beneficiaries. A difference in binary success rates under the two actions gives only the fraction improving minus the fraction worsening in the same population. [57] Use [Chapter IV §2.3](../actions/change.md#23-state-the-direction-scale-and-population-of-the-difference) for the bounds on those fractions. Apply any separate harm limit even when the mean gain meets the target. If [Chapter I §4.2](../value/comparison.md#42-establish-the-minimum-worthwhile-improvement) requires the mean gain $g$ among those who improve or the mean loss $\ell$ among those who worsen, justify each separately.

## 5.4 Specify how to decide whether performance improved

Agree on the acceptance rule and the minimum worthwhile gain before examining the results used for adoption. Preliminary observations can help define the gain. If they do, treat them as exploratory and ask validation how to obtain independent evidence.

| Quantity | Basis | Role in a decision |
|---|---|---|
| Acceptance threshold | Official requirements or the responsible party’s confirmed minimum performance, prohibited outcomes, and maximum loss relative to the reference. | Determines whether a specified delivery or process meets the terms. |
| Minimum net improvement per unit $m$ | Value, incremental cost, and conditions for investment agreed in [Chapter I §4.2](../value/comparison.md#42-establish-the-minimum-worthwhile-improvement). | Determines whether an improvement warrants investment even after acceptance. With $m=0$, a negative net change per unit fails this criterion and zero is the break-even point. Any limits on individual losses apply separately. |
| Minimum detectable effect | Sample size, variation, dependence, and other conditions for a given comparison design, significance level, and statistical power. | Determines whether the validation design can detect the change of interest with the agreed power. It cannot set either of the preceding thresholds. [58] |

### When a claim of improvement also requires excluding a loss

**Specify what must not deteriorate.** Compute differences as candidate minus reference. Let $D_Q$ be the difference in quality scores and $D_E$ the difference in mean error counts. Higher scores and lower error counts are preferable. Let $\delta_Q,\delta_E\ge 0$ denote the maximum permissible losses in the respective units. Set the relevant margin to zero if no deterioration is allowed.

**Acceptance of a fully observed batch.** If equality at the margin is acceptable, apply the criteria to observed batch differences. Require $D_Q\ge-\delta_Q$ for the score and $D_E\le\delta_E$ for errors. With a zero margin, an observed difference of exactly zero qualifies. This conclusion covers only the batch under comparison. Attributing differences to a change of process also requires the comparison conditions in §5.3.

**Inference about a population from a sample.** Here $D_Q,D_E$ denote population differences. For a conventional one-sided noninferiority test, state in advance the null hypothesis to exclude and the significance level $\alpha_{\mathrm{test}}$. The following rules use one-sided confidence intervals compatible with that test at confidence level $1-\alpha_{\mathrm{test}}$, each including its finite endpoint. Acceptance requires the interval to exclude every value in the null hypothesis. [59, 60]

| Measure | Null hypothesis to exclude | Acceptance using the corresponding one-sided confidence bound |
|---|---|---|
| Quality score, higher is better | $D_Q\le -\delta_Q$ | The lower confidence bound on the score difference is strictly greater than $-\delta_Q$. |
| Mean error count, lower is better | $D_E\ge \delta_E$ | The upper confidence bound on the error difference is strictly less than $\delta_E$. |

**A zero margin changes the evidence required.** For error counts, setting $\delta_E=0$ requires excluding $D_E\ge 0$ in favor of $D_E<0$. This is the one-sided superiority test for a strict decrease. If the true difference is exactly zero, the null holds and passing constitutes a Type I error. By definition of the test level, its probability is at most $\alpha_{\mathrm{test}}$. Increasing the sample size cannot give a truly equal process a high probability of passing this rule. The argument reverses direction for the score.

**What if the upper confidence bound is exactly zero?** With a zero margin, the table requires excluding zero. An interval containing zero fails that criterion. A different official rule might require that the upper confidence bound for the error difference be **no greater than** zero. Equality then qualifies. The preceding probability bound cannot be carried over automatically. With discrete data, the confidence bound can land exactly on the margin with positive probability. Use the prespecified test, the endpoint convention, and unrounded values. Failure to establish noninferiority leaves open whether performance actually deteriorated.

**Decide before comparison whether a small loss is acceptable.** If the responsible party wants a high probability of acceptance under true equality, first determine the largest tolerable loss from its practical consequences. Only explicit acceptance of some deterioration justifies setting a positive noninferiority margin in advance. Validation can then assess sample size and power. This choice changes the original commitment to prevent deterioration. If any deterioration is unacceptable, retain the zero margin, explain the evidence limits under equality, and agree on what to do when evidence is insufficient. Never relax the margin after inspecting results.

When several mandatory limits apply together, specify the direction, reference, and boundary for each and apply the agreed joint rule. Validation designs the comparison, handles missingness and dependence, quantifies uncertainty, interprets the evidence, and advises on adoption.

## Sources

[3] National Institute of Standards and Technology (2023). [Artificial Intelligence Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1). NIST AI 100-1, MEASURE 2.1, 2.3, and 2.4 and MANAGE 2.4 and 4.1.

[42] Hanley JA, Lippman-Hand A (1983). [If Nothing Goes Wrong, Is Everything All Right? Interpreting Zero Numerators](https://jhanley.biostat.mcgill.ca/c607/ch08/zero_numerator.pdf). *JAMA*, 249(13), 1743–1745, “Making Inferences: The Rule of Three,” equations (1)–(2).

[43] Joint Task Force (2020). [Security and Privacy Controls for Information Systems and Organizations](https://doi.org/10.6028/NIST.SP.800-53r5). NIST SP 800-53 Rev. 5, AC-3 and AC-6.

[44] National Institute of Standards and Technology (2024). [Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile](https://doi.org/10.6028/NIST.AI.600-1). NIST AI 600-1, MP-5.1-005 and MS-2.7-007.

[45] Warner A, Davidovič Š, Hidalgo A, et al. (2018). [Canarying Releases](https://sre.google/workbook/canarying-releases/). *The Site Reliability Workbook*, Chapter 16, Figure 16-4, assessment by version, and rollback.

[46] HM Treasury (2024). [Use of Multi-Criteria Decision Analysis in options appraisal of economic cases](https://www.gov.uk/government/publications/green-book-supplementary-guidance-multi-criteria-decision-analysis/use-of-multi-criteria-decision-analysis-in-options-appraisal-of-economic-cases). *Green Book Supplementary Guidance*, Minimum requirements and §§4.4 and 4.5.

[47] Schultzberg M, Ankargren S, Frånberg M (2024). [Risk-Aware Product Decisions in A/B Tests with Multiple Metrics](https://engineering.atspotify.com/2024/03/risk-aware-product-decisions-in-a-b-tests-with-multiple-metrics). *Spotify Engineering*, “Aspects that should go into a decision rule.”

[48] VanderWeele TJ (2013). [Surrogate Measures and Consistent Surrogates](https://doi.org/10.1111/biom.12071). *Biometrics*, 69(3), 561–565, §§5 and 6.

[49] Pan J, Tang G, Wang H, Basilico J (2024). [Recommending for Long-Term Member Satisfaction at Netflix](https://netflixtechblog.com/recommending-for-long-term-member-satisfaction-at-netflix-ac15cada49ef). *Netflix TechBlog*, “Proxy Rewards” and “Challenge: Online-Offline Metric Disparity.”

[50] Goh E, Gallo R, Hom J, et al. (2024). [Large Language Model Influence on Diagnostic Reasoning: A Randomized Clinical Trial](https://doi.org/10.1001/jamanetworkopen.2024.40969). *JAMA Network Open*, 7(10), e2440969, Tables 2 and 3 and “LLM Alone.”

[51] Hopewell S, Chan AW, Collins GS, et al. (2025). [CONSORT 2025 explanation and elaboration: updated guideline for reporting randomised trials](https://www.bmj.com/content/389/bmj-2024-081124). *BMJ*, 389, e081124, Item 21b.

[52] Becker J, Rush N, Barnes B, Rein D (2025). [Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity](https://metr.org/Early_2025_AI_Experienced_OS_Devs_Study-paper.pdf). *METR*, Research report, §§2.2, 2.3, and 3 and Appendix C.2.6.

[53] Crépon B, Duflo E, Gurgand M, et al. (2013). [Do Labor Market Policies have Displacement Effects? Evidence from a Clustered Randomized Experiment](https://doi.org/10.1093/qje/qjt001). *The Quarterly Journal of Economics*, 128(2), 531–580, §§IV.A, VI, and VIII.

[54] Smith JE, Winkler RL (2006). [The Optimizer’s Curse: Skepticism and Postdecision Surprise in Decision Analysis](https://doi.org/10.1287/mnsc.1050.0451). *Management Science*, 52(3), 311–322, §2.3, Proposition 1.

[55] Cawley GC, Talbot NLC (2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html). *Journal of Machine Learning Research*, 11(70), 2079–2107, §5.3 and Table 8.

[56] Imai K, Li ML (2023). [Experimental Evaluation of Individualized Treatment Rules](https://doi.org/10.1080/01621459.2021.1923511). *Journal of the American Statistical Association*, 118(541), 242–256, §§2.1, 2.2, 3, 4.1, and 4.2 and Algorithm 1.

[57] Gadbury GL, Iyer HK, Albert JM (2004). [Individual treatment effects in randomized trials with binary outcomes](https://doi.org/10.1016/S0378-3758(03)00115-0). *Journal of Statistical Planning and Inference*, 121(2), 163–174.

[58] Deke J, Wei T, Kautz T (2021). [Asymdystopia: The Threat of Small Biases in Evaluations of Education Interventions That Need to Be Powered to Detect Small Impacts](https://doi.org/10.1080/19345747.2020.1849480). *Journal of Research on Educational Effectiveness*, 14(1), 207–240, Page 210, footnote 2, and the caption to Figure 3.

[59] U.S. Food and Drug Administration (2016). [Non-Inferiority Clinical Trials to Establish Effectiveness](https://www.fda.gov/media/78504/download). *Guidance for Industry*, §III.A, Figure 3 in §III.C, and §IV.D.

[60] Fay MP, Hunsberger SA (2021). [Practical Valid Inferences for the Two-Sample Binomial Problem](https://doi.org/10.1214/21-SS131). *Statistics Surveys*, 15, 72–110, §§2.2–2.4.
