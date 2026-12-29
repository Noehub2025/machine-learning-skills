# Partial, delayed and selective feedback

Chapter V · [§§1–7](supervision.md) · §§8–12 · [§§13–16](conflict.md)

## 8. Use partial annotations, candidate sets, and unlabeled records

**When a record confirms only part of the target, how should learning use that information? Which remaining parts should stay unresolved, be inferred or corrected, or receive further annotation?**

### 8.1 Supervise confirmed positions

In partially annotated multilabel data, distinguish confirmed positives, confirmed negatives, and unknown positions. A partial structure may establish only certain fields, nodes, relations, regions, or steps. Retaining the scope and correspondence lets the model learn from the known parts.

Compare supervising only confirmed positions, adding shared constraints, modeling selection for annotation, or obtaining a small fully labeled reference. [Cole et al. (2021)](https://openaccess.thecvf.com/content/CVPR2021/html/Cole_Multi-Label_Learning_From_Single_Positive_Labels_CVPR_2021_paper.html) study multilabel learning with one positive label per object, a form of sparse feedback with different implications from complete labels.

Masking unannotated positions avoids assigning unsupported values. Also establish which positions tend to receive labels and how this selection affects population coverage. Record the source and scope of any assumed label counts, class priors, or other statistics.

### 8.2 Preserve unresolved uncertainty in candidate label sets

In standard partial-label learning, a set of candidate classes is assumed to contain the object's single true class. Learn from the set, treat the true label as latent and progressively disambiguate it, narrow the set with other sources, or retain a coarser output if the task allows it. [Lv et al. (2020)](https://proceedings.mlr.press/v119/lv20a.html) use model predictions in progressive identification of the true label.

Check whether the set includes the truth, how large it is, whether distractors repeatedly co-occur with the true class, and whether inputs distinguish them. Classes that always occur in the same combinations may require full labels or evidence from a different mechanism.

If sets often omit the truth, improve candidate generation, allow noise in the candidate sets, or obtain trustworthy references. [Section 3.4](supervision.md#34-preserve-acceptance-criteria-when-several-answers-are-valid) addresses the distinct case in which several answers are genuinely acceptable.

### 8.3 Recover a target from positive and unlabeled records

Positive–unlabeled (PU) learning uses reliable positives alongside records with unknown positive or negative status. Establish how positives get labeled and whether the unlabeled sample represents the target population or the subset left after labeling.

Two designs require different treatment. In one, some positives in a single population are labeled and the rest of the population remains unlabeled. In the other, a sample conditional on the positive class and an unlabeled sample from the whole population are acquired separately. Sample proportions, selection mechanisms, and risk estimators have different interpretations in these designs.

Suppose only true positives can receive labels. With $S=1$ denoting a recorded positive label,

$$
P(S=1\mid X=x)=P(S=1\mid Y=1,X=x)\,P(Y=1\mid X=x).
$$

The observed labeling rate depends on both the probability of a positive outcome and the chance that a positive receives a label. Recovering the target probability requires information about selection, the class prior, references, or other identifying assumptions. [Elkan and Noto (2008)](https://cseweb.ucsd.edu/~elkan/posonly.pdf) study random selection among positives. The nonnegative PU risk estimator of [Kiryo et al. (2017)](https://papers.nips.cc/paper/2017/hash/7cce53cf90577442771720a370c3c723-Abstract.html) uses separate positive and unlabeled population samples with a known class prior.

If $c=P(S=1\mid Y=1,X=x)$ is constant in $x$ and positive, the identity gives $P(Y=1\mid x)=P(S=1\mid x)/c$. Elkan and Noto train a classifier to distinguish labeled from unlabeled records, estimate $c$ by averaging its predicted labeling probabilities on held-out labeled positives, and divide the classifier output by the estimate. The identity holds under constant selection, but the proposed average need not recover $c$ when positive and negative feature distributions overlap. Even with exact predicted probabilities, the average then estimates $c\,E[P(Y=1\mid X)\mid Y=1]$. If selection itself varies with $x$, the constant correction also fails and a conditional mechanism is needed.

Compare a PU risk estimator, a correction based on the selection mechanism, additional population statistics or a few confirmed labels, or a narrower scope. [Bekker et al. (2019)](https://arxiv.org/abs/1809.03207) examine a conditional labeling mechanism that relaxes completely random selection among positives.

This approach can use many unlabeled objects. Its value depends on the representativeness of positives, the prior, the selection mechanism, and estimation error. Mislabeled positives require evidence about label noise. A different target population requires a justified link between populations. Conditions with no chance of labeling require additional coverage.

### 8.4 Translate reliable exclusions into complementary labels or feasible sets

A complementary label establishes that an object does not belong to a particular class. Multiple exclusions narrow the feasible classes. Keep exclusion constraints, convert them to candidate sets, combine them with ordinary labels, or derive a learning method from the exclusion mechanism.

Specify the property excluded, the reliability of the exclusion, and how classes were queried or chosen for exclusion. Random questions, deliberately easy exclusions, and model-selected candidates yield different observation distributions. The main setting in [Ishida et al. (2019)](https://proceedings.mlr.press/v97/ishida19a.html) selects the complementary label uniformly from the incorrect classes.

An exclusion can cost less than a full label but may distinguish little. A false exclusion removes a valid answer. If the exclusion refers to the wrong property, fix its meaning. If selection is biased, record and account for that mechanism.

### 8.5 Preserve uncertainty in structures, relationships, and correspondence

Sparse annotations may establish only some nodes, edges, orderings, identities, or local states. For unresolved correspondence, retain candidate matches, a partial matching, or the set of complete structures compatible with observations. Compare latent-variable inference, global constraints, and additional references.

Same-class and different-class judgments, required and forbidden links, similarity judgments, and triplet comparisons can all supervise relations. Specify the objects, direction, conditions, and whether transitivity holds. Then decide whether the information supports classification, matching, clustering, retrieval, or structured prediction. To deliver named classes or identities, obtain evidence linking the relations to those meanings.

[Chapter III](../formulation/joint.md)'s structural properties can constrain outputs jointly. Decide here which parts receive direct supervision and which require inference. Handle missing, conflicting, or uncertain relations according to their source. [Chapter VII](pretext.md) covers representation learning that serves another primary task.

### 8.6 Choose whether to retain uncertainty, infer missing parts, or label more

Using confirmed parts alone is straightforward and requires few assumptions, but may leave critical distinctions unlearned. Set-based and latent-variable methods can use more records when input information and shared regularities resolve ambiguity. Explicit observation models can handle selection and noise if a mechanism or estimable parameters are available.

A small fully labeled reference can reveal candidate coverage, selection probabilities, label counts, and missingness patterns. If remaining uncertainty has little effect on the final decision and the task permits it, retain a range or partial output. If it repeatedly determines consequential errors, specify the observation or judgment needed.

[Chapter VI](allocation.md) selects which objects to supplement and how many labels to add. The decision here is how to represent the current evidence and which information is still needed.

## 9. Learn from intervals, hierarchies, bag labels, and aggregates

**When observations constrain a range or describe a group, what do they establish and how fine a prediction or decision can they support?**

### 9.1 Interpret numerical intervals and bounds through their origin

An interval may come from a known bound, instrument range, rounding, periodic inspection, measurement error, or estimation of a statistic. Identify whether it constrains an individual's true value, an event time, a population parameter, or the measurement itself.

Retain the feasible interval, model the observation probability or error, or use the bounds in downstream decisions. Treating the midpoint as a complete target requires additional evidence that it represents the desired quantity. [Turnbull (1976)](https://academic.oup.com/jrsssb/article/38/3/290/7027379) provides a classical statistical treatment of incomplete distributional observations arising from grouping, censoring, and truncation.

For a confidence interval, retain the estimand, sample size, and construction method. For a deterministic bound, retain the conditions that guarantee it. Derive the implications for learning and decisions from the corresponding interpretation.

### 9.2 Preserve the resolution of ordinal and hierarchical labels

An ordinal label establishes rank. A coarse class identifies a set of permissible subclasses. Learn at the observed level if that meets the downstream requirement. For finer outputs, use fine-grained references, input information, and shared structure.

The distances between grades may have a known scale, or only their order may be established. Numerical differences require evidence for a scale. Ranking requires only order. Retain the class taxonomy, parent–child relations, and version history.

Hierarchical labels and partial structures can supervise learning together. Weigh the value of finer output, the finest level supported by observations, and the cost of obtaining finer evidence.

### 9.3 Decide whether a bag label should supervise bags or instances

A bag label describes a collection of instances. Establish whether it means at least one instance qualifies, all qualify, a count or proportion meets a threshold, or the collection has a property of its own.

In standard existential multiple-instance learning, a positive bag contains at least one positive instance and a negative bag contains none. Learn the bag outcome directly or use the aggregation relationship to infer instance labels. [Ilse et al. (2018)](https://proceedings.mlr.press/v80/ilse18a.html) study an attention-based deep model that predicts bag outcomes from sets of instances.

If the system delivers only a group result, bag supervision directly addresses the target. For localization or instance labels, establish support at the instance level. Bag accuracy, internal attention weights, and true instance labels have different meanings. Local annotations, execution checks, or other references can support a finer use.

Retain membership, acquisition scope, bag size, and time boundaries. If sampling, missing members, or influences outside the bag affect the label, revise the construction to reflect the actual aggregation mechanism.

### 9.4 Constrain joint predictions with proportions, counts, and totals

Aggregate feedback can give class proportions, counts, totals, means, counts of distinct objects, or other statistics. Retain members, denominators, definitions of classes and quantities, observation windows, precision, and how the statistic was produced.

Require aggregated predictions to agree with the observed statistic, estimate individual assignments under that constraint, model how the aggregate was observed, or predict the group target directly. [Quadrianto et al. (2009)](https://jmlr.org/papers/v10/quadrianto09a.html) study learning individual classifications from group label proportions.

Choose the relationship appropriate to the statistic. Sums require compatible units, means also require denominators, distinct counts require identity correspondence, and quantiles require distributional information. Preserve shared members and dependencies in overlapping groups. Retain uncertainty and usable precision when a statistic is sampled, measured, or perturbed by noise.

### 9.5 Determine whether group constraints distinguish individuals

Many individual assignments can produce the same aggregate. If individual predictions are required, assess whether variation across groups, shared regularities, input information, structural assumptions, or a small individual reference set distinguishes explanations that would change the delivered result.

When group proportions and composition barely vary, additional similar aggregates may mostly improve precision for known statistics. Differently composed groups, reliable individual labels, or finer observations may resolve the ambiguity. If definitions are unclear, first recover membership, denominators, and their correspondence.

One approach recasts learning from label proportions as learning with label noise. Its theory imposes conditions on shared class-conditional distributions, varying priors, and the decomposition of proportions ([Zhang et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/ac56fb3fab015124b541f6299016a21c-Abstract-Conference.html)). For groups formed by time, location, or input features, state which relationships the selected approach requires them to share.

### 9.6 Combine coarse and fine evidence according to the deliverable

Broad bag or aggregate feedback can provide coverage. A few fine-grained outcomes can anchor label meanings, support calibration, or verify localization. Retain object correspondence, observation scope, and what each source confirms.

Use group supervision directly for a group target. If fine outputs are needed but unresolved, retain sets, bounds, or partial outputs where acceptable and compare the value of more references with changing the learning target. Return any proposed change in the user's deliverable to task definition.

Base adoption on quality at the relevant group and individual levels, remaining uncertainty, coverage of key settings, and acquisition and use costs. Validation must address the resolution at which the system delivers results.

## 10. Handle delayed, censored, truncated, and revised outcomes

**What is known while outcomes are still unfolding, unobserved, or unreported? How should learning use the current record and incorporate later information?**

### 10.1 Establish the maturity of each outcome

Fix the time origin, outcome window, and end rule. Record event time, last valid observation, reporting time, and database entry separately. An event within a window, time to event, final state, and cumulative count are different targets.

Distinguish a confirmed event, confirmed absence over a complete window, ongoing follow-up, loss to follow-up, and an event that might already have happened but remains unreported. Use the event time and window definition for events outside the target window.

Historical versions show what training could have used at the time. Mature versions show what can now be established. Reconstruct inputs as of prediction and construct supervision from outcome versions legitimately available at the applicable training cutoff. Validation design aligns comparisons with training and use dates.

### 10.2 Represent incomplete records by what they actually establish

| Observation status | Evidence available now | Additional information needed |
|---|---|---|
| Event time observed | Event, type, and time | Time origin, precision, and reporting process |
| Event had not occurred when observation ended | Event time exceeds that point, giving right censoring | How far observation actually extended and why it stopped |
| Event had already occurred at first observation | An upper bound on event time, giving left censoring | Any earlier lower bound and conditions for entry |
| Event occurred between checks | An interval containing the event time | Check times, detection rule, and recording precision |
| Only processes meeting an entry condition are sampled | Processes observable conditional on entry, under truncation or other selection | Excluded objects, entry criteria, and target population |
| Measurement reached instrument or display limit | A bound on the underlying value | Instrument or reporting rule and meaning of the capped value |
| Reporting follows the event with a delay | Reported outcomes and unresolved reporting status | Event and report times and the delay mechanism |
| Recording, device, or linkage failed | Confirmed parts and acquisition failure | Whether the failure implies a bound and how to recover the remainder |

Censoring preserves range information. Truncation determines which processes enter observation. For ordinary missingness, establish what remains usable under the known mechanism. Preserve these states during data preparation so the learning method can treat them appropriately.

If observation begins after the actual origin and objects must survive until entry to appear in the sample, retain both times and the survival condition. Model subsequent risk conditional on survival to entry, or define a prediction task whose clock starts at entry if delivery requires it. Specify the target and population for each choice.

### 10.3 Compare waiting, modeling delays, and time-to-event learning

**Wait for complete outcomes** when the delay is acceptable, the environment is reasonably stable, and mature records give adequate coverage. Interpretation is straightforward, but fewer recent records are usable and updates come later.

**Model the event and its delay** when recent records matter and feedback can be linked to events. Distinguish time from origin to event from time between event and reporting or entry. They may have different mechanisms. [Chapelle (2014)](https://doi.org/10.1145/2623330.2623634) models the probability that an event occurs and the delay until occurrence. If reporting adds another lag, retain its process and relation to the event process.

**Model survival, hazard, or an event-time distribution** when follow-up lengths differ and observations give event times or censoring bounds. This uses unfinished processes but requires appropriate assumptions about observation and time. DeepHit models event-time distributions with competing risks ([Lee et al., 2018](https://doi.org/10.1609/AAAI.V32I1.11842)).

These approaches can coexist. Mature data provide references, recent records retain incomplete status, and later reports update them. The desired horizon probability, event type, or full distribution follows the target chosen in [Chapter I](../formulation/targets.md).

### 10.4 Preserve competing events, repeated events, and changing inputs

When several event types can end a process, record type alongside time. To predict cumulative incidence of one type in the presence of others, represent the competition and the population still at risk. If learning a cause-specific hazard, specify how it contributes to the required probability in the presence of the other causes.

For recurring events, retain order, reset conditions, continued exposure, and prior history. First-event, recurrent-event, and cumulative-count constructions serve different targets.

For time-varying inputs, define the history available at each prediction time. A complete retrospective process can establish the outcome. Deployment inputs must reflect information available at the specified time. Carry forward dependencies among repeated records and shared processes from [Chapter III](../formulation/joint.md).

### 10.5 Account for why observation ends

When estimating full outcomes from unfinished processes, specify how the end of observation relates to the outcome. Common methods require that censoring can be ignored conditional on the information used or that a suitable model accounts for it. If unrecorded states affect observation, obtain information or references that help explain the mechanism.

Compare adjustment by observation probability, joint modeling of outcomes and observation, adding relevant history and state, reporting only identifiable quantities or bounds, and additional follow-up. [Rubin (1976)](https://doi.org/10.1093/biomet/63.3.581) sets out conditions under which a missing-data mechanism can be ignored for inference.

An administrative cutoff, voluntary withdrawal, device interruption, and outcome-related termination can mean different things within the same source. Retain reasons and scope before pooling records, analyzing them separately, or seeking a different way to observe outcomes.

### 10.6 Incorporate late records and corrections in the same construction

As an outcome matures, preserve the original status, additions, and revision times. The same object can progress from unknown, bounded, or partial evidence to a fuller outcome. Data preparation enforces identity and version rules so that successive records do not count the same outcome twice.

Choose updates by balancing freshness, completeness, source changes, and maintenance costs. If provisional and mature outcomes diverge systematically, inspect delays, target definitions, feedback coverage, and changes in the environment before deciding whether to revise the model, wait, backfill, or add a source.

## 11. Compare actions using logged behavior and selective feedback

**Which action comparisons can historical behavior and actual feedback support? What must records retain about selection, observation, and coverage?**

### 11.1 Define the comparison that feedback must support

Distinguish prediction of an actual outcome, imitation of reference behavior, and comparison of what would happen under different actions. The same log can serve these purposes, but the required evidence differs.

If a reliable mechanism lets one outcome evaluate several actions, [Section 3.5](supervision.md#35-identify-which-outputs-or-actions-one-outcome-can-evaluate) gives a common task loss. If only the consequence of the executed action is observed, the record directly supplies feedback for that action under its observed conditions. Comparing alternatives additionally requires an identification argument that explains why the observations recover the comparison of interest.

A total reward for a joint action, separate feedback for each selected component, and an indirect signal distinct from the incurred loss permit different constructions. Choose a method according to the intended comparison and the feedback mechanism.

### 11.2 Record selection, execution, and feedback visibility

Reuse [Chapter IV](observations.md)'s pre-action inputs and history, feasible action set at the time, actual action, outcome, and timing. As the comparison requires, add the policy version, original recommendation, randomized assignment, human or system overrides, and details of execution and observation.

| Mechanism | What it describes | Supervision affected |
|---|---|---|
| Action selection | How the actual action was chosen given the history and feasible set | Comparison between target and logging policies, selection adjustment, and coverage |
| Exposure or examination | Whether a candidate had a real opportunity to be observed and receive a response | Interpretation of implicit behavior as relevance, preference, or response |
| Outcome recording | Why a post-action outcome is visible, delayed, missing, or filtered | Missing outcomes, censoring, selective labels, and maturity |

For a recorded probability, specify whether it applies to a full action, slate, component, or individual stage. Logged randomization probabilities, estimated propensities, and model scores have different meanings. If filters, overrides, or retries alter execution, recover the mechanism for the actual action being compared.

### 11.3 Establish identification and support for alternative actions

Randomized assignment, credible adjustment for pre-action observations, suitable natural experiments or instrumental variables, reliable mechanisms, or new controlled feedback can justify different action comparisons. [Athey and Wager (2021)](https://doi.org/10.3982/ECTA15732) connect identification strategies to learning a policy from observational data.

For adjustment using pre-action variables, generally establish that the action definition matches execution, the conditioning information accounts for common causes of selection and outcome, each target action had a chance of selection in the relevant contexts, and outcome observation supports the comparison. For other identification strategies, specify their own assumptions and the population and effects they cover.

**Assess support under the target policy.** The actions it takes, histories it encounters, and outcome horizons it uses require data or an external mechanism. Rare actions make estimation difficult. Actions with zero support require additional structure or new observations.

For spillovers across objects, reuse [Chapter III](../formulation/joint.md)'s joint unit of analysis. For changing environments and task relationships, reuse [Chapter IV](observations.md)'s assessment of transfer across sources. Identify assumptions used to extrapolate beyond logged coverage separately from direct observational support.

### 11.4 Compare ways to use feedback under these conditions

| Approach | When to consider it | Benefit and principal cost |
|---|---|---|
| Action-conditional outcome model | Outcome predictions will be reused and relevant contexts share defensible regularities | Estimates for more candidates. Error and extrapolation depend on the model and its support. |
| Propensity or importance weighting | Selection probabilities are known or reliably estimable and cover the target | Adjusts observed feedback toward the target policy and population. Small probabilities can cause high variance. |
| Doubly robust estimation | Both an outcome model and information about selection are available | Corrects model estimates with observed feedback. Requires identification, overlap, and suitable nuisance-model and data-use conditions. |
| Variance-sensitive or restricted policy learning | A few extreme observations strongly influence candidate improvements | Concentrates improvement where evidence is stronger, trading off policy scope and stability. |

Under its identification and support assumptions, a doubly robust estimator can retain validity when either the outcome model or the selection model is correct. Estimated models still require attention to estimation errors, variance, and actual coverage ([Dudík et al., 2011](https://icml.cc/2011/papers/554_icmlpaper.pdf)). [Swaminathan and Joachims (2015)](https://proceedings.mlr.press/v37/swaminathan15.html) incorporate the variance of propensity adjustments into offline learning.

Weight clipping, self-normalization, and restrictions on the target population or policy change bias and variance or the scope of the estimand. Modeling methods implement estimation, optimization, and training. Specify what to estimate, the fields and assumptions that support it, and the findings that would change its scope.

### 11.5 Construct targets from exposure, response, and nonresponse

For a behavioral prediction, construct the outcome using the behavior definition, opportunity to respond, and time window. To infer relevance, preference, satisfaction, or long-term quality from behavior, explain how the target interacts with exposure, position, and available alternatives to generate observations.

Compare direct behavioral prediction, outcomes conditional on exposure, adjustment for examination, preferences within comparable candidate sets, or combination with human judgments and actual outcomes. [Joachims et al. (2017)](https://doi.org/10.1145/3018661.3018699) use position-dependent examination propensities to learn rankings. If an item at position $k$ is examined with probability $p_k$, weight an observed click by $1/p_k$ under the assumed click and examination model. This gives seldom-examined relevant items greater weight when clicked. Estimating $p_k$ requires identifying information, such as randomized swaps. The raw click rate at a position confounds examination and relevance.

Distinguish items outside the candidate pool, items never displayed, unknown examination, nonresponse after a complete opportunity, immature outcomes, and failed recording. A confirmed behavioral negative in a defined window can supervise that behavior. A claim about another quality requires a proxy or observation mechanism.

Sampling negatives changes the comparison set and training distribution. Specify why an item can be labeled negative or treated only as a contrast candidate, and preserve sampling conditions. For calibrated probabilities or population risk, account for the relation between the sample and its target population. [Chapter VI](allocation.md) addresses quotas and difficulty.

### 11.6 Preserve the structure of slate, component, and indirect feedback

**A total outcome for a joint action or slate** can supervise the joint result directly. Assigning component values requires assumptions about decomposition or interactions. [Swaminathan et al. (2017)](https://proceedings.neurips.cc/paper/2017/hash/5352696a9ca3397beb79f116f3a33991-Abstract.html) exploit reward structure to address the size of the slate space. Applicability depends on that structure.

**Separate outcomes for selected components** give *semi-bandit feedback*. It provides more local information. Preserve position, joint selection, unselected components, and their relation to the overall objective. Use the probability of a full slate or the marginal probability of an item according to the quantity being estimated.

**Partial monitoring** covers settings where the observed signal and incurred loss have different mappings from actions and outcomes. Specify which loss differences can be distinguished from the signals. [Bartók et al. (2014)](https://doi.org/10.1287/moor.2014.0663) show how observability affects learning difficulty for finite actions and outcomes.

When existing feedback establishes only some properties, learn those properties first, retain a feasible range, use a defensible mechanism, or collect a signal that distinguishes the consequential losses. Choose according to the differences the final decision requires.

### 11.7 Turn selective labels and gaps in support into specific changes

If past decisions made outcomes visible for only some objects, the labels initially support that observed scope. [Lakkaraju et al. (2017)](https://doi.org/10.1145/3097983.3098066) study selective labels produced by decisions and outcome visibility together. Broader use requires justified observation adjustments, additional structure, or new outcomes.

Where support is limited, restrict the population or actions, imitate supported behavior, retain local comparisons or effect bounds, state checkable assumptions, or use [Chapter IV, §9](sources.md#9-obtain-observations-through-permitted-experiments-and-interaction) to obtain different observations. If more feedback is feasible, use [Chapter VI, §12](sampling.md#12-obtain-feedback-in-states-the-system-actually-visits) for states the current policy actually visits, or [Chapter VI, §13](sampling.md#13-allocate-permitted-exploration-scenarios-and-interactions) to allocate opportunities to try other permitted actions.

If outcome models and weighting disagree, inspect extrapolation. If a few records dominate, inspect selection probabilities. For unsupported actions, inspect coverage. If missingness depends on outcomes, inspect the observation mechanism. Use those findings to revise the feedback or add evidence. Once the comparison is supported, use [Chapter XI, §7.6](../system/feedback.md#76-cover-states-the-learning-policy-will-actually-visit) if logged returns will guide a policy that may visit different states or choose different actions.

## 12. Learn from multistep processes and long-term returns

**What can actions, states, local judgments, and final consequences each teach? How should supervision preserve timing, credit assignment, and the meaning of subsequent behavior?**

### 12.1 Choose a time structure according to the reach of an action

When the system chooses an action in the current context and the comparison concerns feedback for that choice, consider a contextual bandit (defined in [Chapter I, Section 9.3](../formulation/teaching.md#93-distinguish-the-feedback-structure-from-the-time-horizon)), an action-conditional outcome model, or another single-decision formulation.

If actions change later states, information, opportunities, or outcomes and those consequences matter to the deliverable, preserve the sequential structure. Compare imitation, predicting transitions or an environment for planning, learning long-term value, and improving a policy offline or through interaction.

Multiple log rows, several output steps, and feedback that arrives later can occur under different time structures. The distinction is which consequences the task must compare and how actions affect what happens next. Reuse definitions of objects, states, and joint decisions from Chapters I–III.

### 12.2 Derive distinct training records from the same trajectory

| Trajectory information | What it can teach | Required interpretation and correspondence |
|---|---|---|
| Reference action or action sequence | Imitation or distillation of behavior | Who selected the action, with what information, objectives, and constraints? Was it executed? |
| State transition or change in observation | Environment, process, or subsequent state | Pre-action history, executed action, observed response, and whether the history explains the change |
| Immediate outcome or cost | Local consequences or stepwise feedback | When it occurred, the quantity it represents, and whether it came from reality, a rule, or an evaluation |
| Cumulative return and completion outcome | Whole-task quality, value, or goal-conditioned behavior | Aggregation interval, discount, end rule, costs, and trajectory completeness |
| Action-value or state-value reference | Evaluation of candidates for later selection | Continuation policy, horizon, information, and budget |
| Process property or quality judgment | Local validity, error location, or process evaluation | Step, property, visible information, and evidence for verification |

One trajectory can supply several kinds of records. Preserve the source fields and what each establishes. A realized return is one execution outcome and can inform a value estimate under corresponding conditions. Values under a new policy or optimal behavior require additional comparisons, structure, and coverage.

### 12.3 Align information with the action actually executed

At each step retain the available history, state, feasible actions, executed action, and the response actually observed. Whether a state representation suffices depends on the mechanism and available history. For partial observability, preserve longer histories or relevant beliefs about hidden states. Modeling methods select the implementation.

Distinguish the original proposal, human changes, tool refusal, action executed, and environment response. Failure and recovery can teach particular actions or states. Specify what failed, what was known before recovery, and what happened following the correction.

Use later history to compute retrospective training targets while restricting policy inputs to information available at that step. Keep the provenance and scope of teacher-written derivations, simulated states, and actual tool trajectories.

### 12.4 Distinguish local validity, downstream usefulness, and final success

**Local validity** concerns whether a step conforms to rules, evidence, or the known state. **Downstream value** concerns how much a step helps under a specified continuation. **Final success** describes the realized outcome of the whole process. These signals can complement one another or supervise different targets.

Process supervision can support error localization, step evaluation, correction, and search guidance. [Lightman et al. (2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html) compare process and outcome supervision on a particular reasoning task.

A successful ending can label the whole outcome or support a verified demonstration. Stepwise correctness, necessity, or superiority requires step checks, human or model judgments, comparable branches, or other evidence for attribution. Treat a written explanation as text or a program that can be checked. Establish separately how it corresponds to actual execution and outcomes.

Process judgments can locate errors more precisely. They cost more to obtain and verify, and their criteria must relate to the final objective. Compare combinations of judgments at a few key steps, vectors of local properties, and complete outcome feedback.

If the final outcome can be verified reliably and several solution paths qualify, first consider outcome supervision. Add process supervision where consequential errors require localization and local properties can be judged. Choose full or partial step labels according to verification cost and actual gains.

### 12.5 Specify who continues from a value target

After the same action, an expert, old policy, current student, search procedure, or fixed controller may achieve a different return. A value reference requires the continuation policy, version, horizon, and computation budget.

Learn the old policy's value, estimate a target policy's value under suitable conditions, or compare candidate improvements with a reliable mechanism or actual branch executions. Sequential doubly robust estimation combines outcome predictions and information about action selection to estimate long-term value under identification and history-coverage assumptions ([Jiang and Li, 2016](https://proceedings.mlr.press/v48/jiang16.html)).

Stronger offline search may provide a high-quality reference. Whether a deployed student can reach the same outcome depends on its own information and computation. Compare learning actions, evaluations, or transitions, or leaving some search and tool use available to the student.

### 12.6 Define the limits of returns, termination, and truncated records

For cumulative targets, specify the start and end points, discounting, and treatment of costs, failures, and constraints. Retain raw outcomes and costs before aggregation to make subsequent changes in behavior interpretable.

Distinguish genuine task termination, budget exhaustion, the end of a collection window, environment failures, loss to follow-up, and pending feedback. Genuine termination determines later consequences under the task rules. A truncated record contains a known prefix and unknown future consequences. Failure to finish by a task deadline supports a judgment about that deadline.

For values derived from truncated trajectories, retain bounds, use a defensible continuation estimate, or collect the complete process. At longer horizons, identify the new histories and states a target policy would reach using the support analysis in [Section 11](#11-compare-actions-using-logged-behavior-and-selective-feedback).

### 12.7 Improve credit assignment with process signals and reward redistribution

For reliable but sparse terminal feedback, compare direct process measurements, rule-verifiable intermediate properties, human or model process judgments, value estimates, and reward redistribution.

Potential-based reward shaping can preserve optimal policies under specified process, discount, and boundary conditions ([Ng et al., 1999](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)). For a state potential $\Phi$ and discount $\gamma$, add $F(s,s')=\gamma\Phi(s')-\Phi(s)$ to the original reward. Along a discounted trajectory of length $T$, the added terms telescope to $-\Phi(s_0)+\gamma^T\Phi(s_T)$. For a fixed initial state, policy comparisons are preserved when the terminal term is policy-independent, for example with zero terminal potential, or when it vanishes with bounded potential over an infinite discounted horizon. A useful potential can guide learning sooner. Heuristic intermediate rewards outside this form may change the optimal policy. RUDDER decomposes and redistributes returns to address delayed rewards ([Arjona-Medina et al., 2019](https://proceedings.neurips.cc/paper/2019/hash/16105fb9cc614fc29e1bda00dab60d41-Abstract.html)). Both constructions make the relation between denser feedback and the intended objective explicit.

For heuristic rewards, evaluator scores, and predicted contributions, retain their relation to the final objective. A contribution to a prediction, a causal effect of an action, and the correctness of a step each require different evidence. Compare final task quality and behavior changes before keeping, revising, or replacing feedback.

### 12.8 Limit sequential improvement to what the data support

To transfer existing reliable behavior, retain demonstrations and the conditions under which actions were selected. Improving a policy additionally requires support for alternative actions, subsequent states, and cumulative outcomes. In weakly supported regions, compare behavioral constraints, conservative values, narrower changes, mechanism models, or new interactions.

Conservative Q-learning addresses value overestimation under offline distribution shift and offers a way to limit extrapolation into weakly supported regions ([Kumar et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/0d2b2061826a5df3221116a5085a6052-Abstract.html)). Assess its effect separately from the selection mechanism, meaning of outcomes, and observation quality.

[Chapter IV](observations.md) addresses new interactions and simulation sources. [Chapter VI](allocation.md) allocates opportunities to use them. Specify the trajectory fields, local judgments, rewards, and comparisons the primary task needs before requesting those inputs.
