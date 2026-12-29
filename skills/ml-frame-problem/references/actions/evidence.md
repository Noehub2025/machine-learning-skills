# 3. Determine which questions the records can answer

## 3.1 What justifies generalizing from those who received an action to the target population?

If records exist only for selected cases, keep the observation limit explicit. A recorded action can support a forecast of that action under the same practice. It cannot by itself establish the underlying condition or the effect of acting. Reuse the audit for field meaning and selection. For observation alone see §3.2.

### Check these assumptions for an effect claim

Check **who received the action** and **whose outcome is available** separately. Even a complete record of actions and outcomes describes only the path each case took. The outcome under an unchosen action remains unobserved. [19] If some actual outcomes are missing, even the observed risk among those who received the action can be biased.

Consider a single decision among discrete actions, no interference between cases, complete outcomes, and records from the target population. The following conditions together suffice to use historical groups to assess a specified action. Other study designs may justify the comparison on different grounds. [7, 9, 20]

| Check | Fact or assumption needed | Limit the claim when uncertain |
|---|---|---|
| Consistency | When the actual action matches the specified course of action, the observed outcome equals the potential outcome under that course. Check version, timing, and follow-up. | Describe only the practices that can be distinguished. A mixture of versions with unknown assignment cannot by itself establish the outcome for one version. |
| Conditional exchangeability | Within strata defined by suitable pre-action information, those who received the action and those who did not would have the same outcome distribution if all received it. | Investigate factors related to both selection and outcome, especially information known to people but absent from the record. Similar recorded fields alone cannot rule out residual confounding. |
| Positivity | Every stratum for which the target population requires an inference has a positive probability of receiving the action in question. | Distinguish a prohibition from absence by chance or sparse observations. A stratum in which the action is impossible offers no direct historical comparison within that stratum. |
| Population for aggregation | To return $r_a(x)$, average over the remaining stratification variables according to their distribution in the target population conditional on $X=x$. | Weighting by actual recipients alone may miss the target. Averaging over $X$ as well gives only a population risk. |

For a single action, positivity concerns that action alone. For a comparison, check support for both actions under the relevant conditions. If the evidence comes from another population, check whether the source includes the relevant conditions found in the target and whether the outcome relationships transfer given those conditions. Random assignment within the source population offers no such guarantee. [8]

**Historical evidence and inputs at delivery can differ.** Additional variables used to explain past choices may already have been averaged over as described above. The recipient need not supply them for every request. Conversely, avoid treating adoption, waiting, or reexamination after an action as routine pre-action conditions merely because they are recorded. Selecting on these facts can block a pathway through which the action works or introduce systematic differences between otherwise comparable groups. [12, 20] For later choices based on a state affected by earlier actions, define the sequence of decisions under [§4.4](allocation.md#44-which-consequences-require-comparisons-across-cases-or-time).

## 3.2 Separate changes in outcomes from changes in observation and delays in feedback

For each record, ask whether the outcome is defined, which step could change it, what makes it observable, and when it can be confirmed. More than one mechanism may apply.

| How the record arose | What the evidence supports | What remains unresolved |
|---|---|---|
| A score triggered an action that changed the outcome. | The record describes the process in operation. Reassess its relevance if the forecast now concerns that process. | Even complete feedback from the new process cannot directly verify risk under the original policy. [21, 22] |
| A fact is defined for every case but becomes visible only when someone selects a case for verification. | Describe verified outcomes within the scope of the evidence and state the selection conditions. | This is the **selective labels** problem. Unchecked cases cannot be counted as negative, and the verified fraction with the event need not represent the population. [23, 24] |
| The outcome has meaning only if a particular action occurs. | Record whether the action occurred and the subsequent outcome. For comparisons, find a consequence defined on both sides or specify how to value execution and its result jointly. | An outcome undefined under the alternative cannot simply be imputed as an omitted observation or assigned zero. [13] |
| The event may have occurred but the report has yet to arrive. | Record the period the event concerns, the reporting time, and what can be confirmed as of the cutoff. | While late reports remain possible, silence at the cutoff cannot establish that the period was event-free. [25] |

When only one action reveals an outcome, identify the fact missing on the other side and the comparison this prevents. Check feedback at three distinct times. The **current answer** can use only information already available and permitted. For the **next update**, identify batches still awaiting feedback. A **retrospective evaluation** may include outcomes reported by a later cutoff. Late reports can complete a record of actual experience. They cannot reveal what the same case would have experienced on the other path. [24, 25]

## 3.3 Does the original reference still apply once people use the prediction?

Suppose someone sees a high risk, acts promptly, and the event never occurs. This observation alone cannot establish a prediction error. Even with accurate probabilities and an ineffective action, a high-risk case may escape the event. The original forecast may also have overstated risk, or the action may have prevented the event. Even a systematic discrepancy across many records calls for checking changes in policy, case mix, and observation first. [21, 22]

Compare practice with the process assumed by the forecast. Trace whether advice arrived, whether anyone adopted it, what action followed, when it took effect, and how the outcome entered the record. If practice changed, decide which question to keep.

- **Retain the original policy as the target.** Identify cases that departed from it and the evidence still available for that reference. Selecting only those who happened to follow the old policy can introduce bias. [20]
- **Predict the outcome under the new process.** Specify the version of the predictor in use, how it triggers actions, and who is covered. If updating predictions would again change actions, reassess whether outcomes collected before the update still apply. [22]
- **Assess the benefit of switching processes.** Compare complete processes under [§2](change.md#2-define-the-change-to-compare). To focus on cases that could have been affected, eligibility must be recognizable consistently on both sides. Industrial experimentation platforms can log which control requests would have triggered the candidate rule and check for effects among requests that did not trigger it. These records help define scope but supply no outcome under the alternative process. If the new process itself changes eligibility to trigger, retain the comparison across the original eligible population first. [26]

These checks identify gaps in the evidence. Data audit verifies past rules, reasons for selection, and feedback coverage. Validation assesses the conclusions that the comparisons support. The two inquiries can proceed in parallel. If the records support only a description of past events, report that description and its scope. Leave the outcome under the specified action open.

## Sources

[7] Hernán MA, Robins JM (2006). [Estimating causal effects from epidemiological data](https://doi.org/10.1136/jech.2004.029496). *Journal of Epidemiology and Community Health*, 60(7), 578–586, discussion of standardization and identifiability and the appendix.

[8] Dahabreh IJ, Robertson SE, Tchetgen EJT, et al. (2019). [Generalizing causal inferences from individuals in randomized trials to all trial-eligible individuals](https://doi.org/10.1111/biom.13009). *Biometrics*, 75(2), 685–694, conditions for identifying mean potential outcomes.

[9] VanderWeele TJ, Hernán MA (2013). [Causal Inference Under Multiple Versions of Treatment](https://doi.org/10.1515/jci-2012-0002). *Journal of Causal Inference*, 1(1), 1–20, §§2–3.

[12] Higgins JP, Savović J, Page MJ, et al. (2024). [Chapter 8: Assessing risk of bias in a randomized trial](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-08). *Cochrane Handbook for Systematic Reviews of Interventions*, version 6.5, §8.2.2.

[13] European Medicines Agency (2020). [ICH E9 (R1) addendum on estimands and sensitivity analysis in clinical trials to the guideline on statistical principles for clinical trials](https://www.ema.europa.eu/en/documents/scientific-guideline/ich-e9-r1-addendum-estimands-and-sensitivity-analysis-clinical-trials-guideline-statistical-principles-clinical-trials-step-5_en.pdf). EMA/CHMP/ICH/436221/2017, Appendix A.3.1–A.3.3.

[19] Dudík M, Langford J, Li L (2011). [Doubly Robust Policy Evaluation and Learning](https://icml.cc/2011/papers/554_icmlpaper.pdf). *International Conference on Machine Learning (ICML) 2011*, §2.

[20] Keogh RH, van Geloven N (2024). [Prediction Under Interventions: Evaluation of Counterfactual Performance Using Longitudinal Observational Data](https://pmc.ncbi.nlm.nih.gov/articles/PMC11332371/). *Epidemiology*, 35(3), 329–339, introduction and variable definitions around Equation 1.

[21] Perdomo JC, Zrnic T, Mendler-Dünner C, Hardt M (2020). [Performative Prediction](https://proceedings.mlr.press/v119/perdomo20a.html). *ICML*, Proceedings of Machine Learning Research (PMLR) 119, 7599–7609, §§1–2.

[22] Liley J, Emerson SR, Mateen BA, et al. (2021). [Model updating after interventions paradoxically introduces bias](https://proceedings.mlr.press/v130/liley21a.html). *International Conference on Artificial Intelligence and Statistics*, PMLR 130, 3916–3924, §§2–3.

[23] Lakkaraju H, Kleinberg J, Leskovec J, et al. (2017). [The Selective Labels Problem: Evaluating Algorithmic Predictions in the Presence of Unobservables](https://doi.org/10.1145/3097983.3098066). *KDD ’17*, §1.

[24] Wei D (2021). [Decision-Making Under Selective Labels: Optimal Finite-Domain Policies and Beyond](https://proceedings.mlr.press/v139/wei21a.html). *ICML*, PMLR 139, 11035–11046, §§1–2.

[25] Vernade C, Carpentier A, Lattimore T, et al. (2020). [Linear Bandits with Stochastic Delayed Feedback](https://proceedings.mlr.press/v119/vernade20a.html). *ICML*, PMLR 119, 9712–9721, §3.

[26] Microsoft Research (2021). [Patterns of Trustworthy Experimentation: Post-Experiment Stage](https://www.microsoft.com/en-us/research/articles/patterns-of-trustworthy-experimentation-post-experiment-stage/). *Experimentation Platform*, analyses of triggered and untriggered populations and Figure 3.
