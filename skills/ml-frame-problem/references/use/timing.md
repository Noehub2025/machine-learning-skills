# 3. Specify the time the answer describes and when it can be used

## 3.1 Separate the obligation, the answer and the action

First determine when the recipient can still use the answer to complete the work. Then specify the time or period it must describe. Retain only distinct, relevant times for a single response. Add conditions for continuing predictions, periodic updates or delayed feedback where applicable. [4, 26]

| Question | Boundaries to specify |
|---|---|
| When does the obligation arise? | Trigger, time at which eligibility conditions must hold and accounting period |
| What time does the answer refer to? | Reference time and whether the result describes a state at an instant, events in a period or a cumulative quantity |
| When can the answer be used? | Arrival, readiness for use, actual use and remaining choices |
| When is a decision made and executed? | Decision time, last opportunity to change it and required start or completion of action |
| When do consequences occur and become observable? | Outcome period and when sufficient feedback becomes available |

**Find the last opportunity to change the decision.** An answer that arrives after the choice becomes irrevocable cannot improve that choice. If it can still support a correction, specify what can be corrected and when. For direct delivery, use the time the recipient actually needs the finished work. [27]

Use [Chapter IV §§1–2](../actions/reference.md#1-state-the-course-of-action-the-prediction-assumes) to specify which action the answer assumes and which consequences to compare. Use [Chapter IV §4](../actions/allocation.md#4-from-predicting-outcomes-to-choosing-actions) for choosing an action and [Chapter IV §5](../actions/authority.md#5-separate-authority-to-advise-decide-and-act) for authority to decide or act. See [Chapter V §3](../conditions/deadlines.md#3-work-backward-from-each-deadline-to-the-latest-time-the-result-must-be-ready) for response deadlines, [Chapter V §§4–5](../conditions/capacity.md#4-check-capacity-when-the-work-must-take-place) for available capacity and fallback options, and [Chapter VI §3](../success/deadlines.md#3-determine-which-deadlines-each-request-must-meet-together) for deciding which deadlines a request must meet.

## 3.2 Distinguish fixed and rolling targets

For a future interval, fix the forecast origin $t_0$, the gap $\tau\ge 0$ to the start of the target period and its duration $h>0$. [26, 28] With the left endpoint included and the right excluded, the period is

$$
[t_0+\tau,\ t_0+\tau+h).
$$

Specify the instant or boundaries directly for a state at a fixed time, a period already in progress or a retrospective total. For dates and shifts, establish time zone, day boundaries and handover rules. When a new record coincides with prediction, decide separately whether the record is available and whether an event at the boundary belongs to the target period.

| Update rule | As the origin advances | What to verify |
|---|---|---|
| Keep both endpoints fixed. | The period stays the same. Information and time remaining change. | Confirm object, period and outcome definition. If the period has begun, specify whether the answer includes the elapsed part. |
| Hold $\tau$ and $h$ fixed. | The period moves with the origin. | Mark each period separately even if they overlap. |
| Keep the end fixed and predict the remainder. | The start advances and the duration shrinks. | Does the recipient need the remainder, a total for the entire period or the occurrence of an event by its end? |

A change of target period and a new request are separate questions. A fixed target can require delivery at several times. A rolling internal update may create no external duty.

For repeated prediction, specify initiation, update triggers, stopping and reentry. For a first event, establish who remains at risk before each prediction. For recurrent events, define the end of one and the start of another. A single occurrence can satisfy several predictions with overlapping periods. Count it once when counting events. [4, 24, 29]

## 3.3 Check whether the decision can change and the action can finish in time

Even a long gap $\tau$ before the target period does not ensure enough time to act. Following [Chapter I §3](../value/practical.md#3-assess-practical-value), let $t_r$ be the time the result becomes usable and $T$ the deadline for completing the action that yields the benefit. Let $t_u$ be the earliest time the recipient can begin processing it. Queuing or waiting for other materials can make $t_u>t_r$. If work can start immediately, $t_u=t_r$.

| Question | Test |
|---|---|
| Can the original decision still change? | Let $t_d$ be the last time it can change. A negative margin $t_d-t_u$ rules this out. A nonnegative margin must still accommodate interpretation, verification and revision. |
| Can the action finish in time? | Let $d$ include all remaining work and waits on the critical path from $t_r$. Completion by $T$ requires $t_r+d\leq T$. Execution may miss its deadline even when revision is timely. |

Include waiting for the recipient where it occurs. If $d$ already runs from $t_r$ and includes that wait, do not add $t_u-t_r$ again. Use actual dependencies to account for preparation concurrent with waiting.

**The target period may begin before the action takes effect.** For $\tau=0$, generation or transmission can consume part of the period. More generally, if $t_u>t_0+\tau$, check when the action takes effect even if $t_d>t_u$. Only the part still open to change can benefit. Earlier events can contribute to the period total but cannot be attributed to that action. If the period has ended, no part remains open to change. [27, 28]

When checking a forecast, verify the assumed action as well as the target period. If the forecast assumes continuing current practice and a new action changes the outcome, the observed outcome after intervention cannot directly test that forecast. See [Chapter IV §3.3](../actions/evidence.md#33-does-the-original-reference-still-apply-once-people-use-the-prediction).

## 3.4 Distinguish occurrence, information availability and feedback arrival

**Interpret historical requests using what was available at the time.** An event, receipt of its record and authorization to use a particular version can occur at different times. Assign periods by the agreed event. Reconstruct knowledge from arrival, availability and the version visible then. A later correction can verify a fact without establishing that the corrected value was known earlier. [12, 30, 31]

**Define the outcome period before classifying missing observations.** Specify whether follow-up begins at the trigger, decision or completed action and how long it lasts. Starting at completion can omit requests on which action is still pending or never occurs. If they are in scope, retain nonexecution and its consequences. [5, 6]

Check whether the period has ended, whether the outcome could have been recorded and whether the record has arrived. A blank can indicate an ongoing period, late reporting or an action under which feedback is never generated. Infer absence of the event only when observation supports that conclusion. [6, 32]

Feedback too late for one action may arrive in time for the next update or later evaluation. Record its status at each use and preserve incomplete observations. [Chapter V §2.3](../conditions/feedback.md#23-assess-the-present-answer-the-next-update-and-later-evaluation-separately) covers permissions and update conditions. Validation determines what incomplete observations support.

## Sources

[4] Davis SE, Matheny ME, Balu S, Sendak MP (2024). [A framework for understanding label leakage in machine learning for health care](https://doi.org/10.1093/jamia/ocad178). *Journal of the American Medical Informatics Association*, 31(1), 274–280, Table 1.

[5] Hernán MA, Robins JM (2016). [Using Big Data to Emulate a Target Trial When a Randomized Trial Is Not Available](https://doi.org/10.1093/aje/kwv254). *American Journal of Epidemiology*, 183(8), 758–764, time zero and repeated eligibility.

[6] Wei D (2021). [Decision-Making Under Selective Labels: Optimal Finite-Domain Policies and Beyond](https://proceedings.mlr.press/v139/wei21a.html). *ICML*, PMLR 139, §2.

[12] Akidau T, Bradshaw R, Chambers C, et al. (2015). [The Dataflow Model: A Practical Approach to Balancing Correctness, Latency, and Cost in Massive-Scale, Unbounded, Out-of-Order Data Processing](https://www.vldb.org/pvldb/vol8/p1792-Akidau.pdf). *Proceedings of the VLDB Endowment*, 8(12), 1792–1803, §§1.3 and 2.3.

[24] Yèche H, Burger M, Veshchezerova D, Rätsch G (2024). [Dynamic Survival Analysis for Early Event Prediction](https://proceedings.mlr.press/v248/yeche24a.html). *CHIL*, PMLR 248, 540–557, §4.1.

[26] Hubverse. [Defining modeling tasks](https://docs.hubverse.io/en/latest/user-guide/tasks.html). Task identifiers, forecast origin, horizon and target date.

[27] Venkata ND, Bhattacharyya C (2022). [When to Intervene: Learning Optimal Intervention Policies for Critical Events](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c26a8494fe31695db965ae8b7244b7c1-Abstract-Conference.html). *NeurIPS*, 35, §1.

[28] Lauritsen SM, Thiesson B, Jørgensen MJ, et al. (2021). [The Framing of machine learning risk prediction models illustrated by evaluation of sepsis in general wards](https://doi.org/10.1038/s41746-021-00529-x). *npj Digital Medicine*, 4, 158, Figure 1.

[29] van Houwelingen HC (2007). [Dynamic Prediction by Landmarking in Event History Analysis](https://doi.org/10.1111/j.1467-9469.2006.00529.x). *Scandinavian Journal of Statistics*, 34(1), 70–85, risk set conditions in the abstract.

[30] Microsoft (2026). [Offline feature retrieval using a point-in-time join](https://learn.microsoft.com/en-us/azure/machine-learning/offline-retrieval-point-in-time-join-concepts?view=azureml-api-2). *Azure Machine Learning*, source delay.

[31] Federal Reserve Bank of St. Louis. [ALFRED](https://fred.stlouisfed.org/docs/api/fred/alfred.html). Observation periods, first releases and revisions.

[32] Vernade C, Carpentier A, Lattimore T, et al. (2020). [Linear Bandits with Stochastic Delayed Feedback](https://proceedings.mlr.press/v119/vernade20a.html). *ICML*, PMLR 119, 9712–9721, §3.
