# Which model to run first

Chapter XIV · §§1–6 · [§§7–10](combine.md) · [§§11–16](deferral.md)

**Given the required result, available capabilities, and operating constraints, who should answer each case? When is another call worthwhile? How should the system choose, combine, or reconcile several results? Which authorized action should it take when the current result is inadequate?**

A *responder* can perform the whole task or accept a defined responsibility within it. It can be a model, rule, solver, fixed procedure with tools, or expert authorized to take the case. Specify its inputs, outputs, scope, and means of accepting a request. Human judgment, statistical predictions, and computational guarantees each need their own grounds for use.

Five questions organize the chapter. Can one competitive deployment handle the task? Can the system identify a better responder before anyone answers? Does the first answer justify another call? How can the system use several answers? What happens to cases it cannot complete now? Routing before an answer, cascading after one, and combining several outputs can each stand alone or form successive decisions in one procedure.

Start with a competitive single deployment. An additional responder needs a place where it can address an outstanding quality problem, exploit an identifiable strength, contribute information, or provide an authorized way to complete the request. Compare gains in delivered results with the full cost of calls, selection, verification, waiting, updates, and maintenance. The project may warrant substantial expense for additional quality.

| Related work | What it establishes | Decision in this chapter |
|---|---|---|
| Task requirements and [Chapter I](../formulation/targets.md) | Deliverable, learning target, error consequences, deadline, and permitted responses | Who can take responsibility, what can be delivered, and what alternatives are allowed? |
| [Chapter II](../formulation/candidates.md) and [Chapter III](../formulation/joint.md) | Answer space, relationships, and joint constraints | How do outputs correspond, and how can they remain jointly consistent? |
| [Chapter IV](../data/observations.md) through [Chapter VII](../data/pretext.md), including [supervision](../data/supervision.md) and [learning opportunities](../data/allocation.md) | Records, supervision, feedback, teachers, and auxiliary tasks | What evidence supports relative strengths, routing, or combination? |
| [Chapter VIII](../models/families.md) and [Chapter IX](../models/reuse.md) | Models, rules, solvers, and specific candidates | Which capabilities should participate, and for which cases or outputs? |
| [Chapter X](../system/interfaces.md) | Component responsibilities, dependencies, and interfaces | Who fills a given role, who follows, and how do their outputs reach delivery? |
| [Chapter XI](../system/learning.md) | Fixed and adjustable components, objectives, combiners, and second-stage data | Why learn a router or combiner, what should it output, and what interfaces does training require? |
| [Chapter XII](../inference/retrieval.md) and [Chapter XIII](../inference/reuse.md) | Available information, computation, budgets, and stopping conditions | Which signals can guide a choice, and what do calls and result processing cost? |
| [Chapter XV](sharing.md) and [Chapter XVI](../interaction/history.md) | Sharing and adaptation, subsequent observations and actions | Which remaining need calls for new capabilities, observations, or continuing action? |

The decision may concern one expert referral or an entire system. Give the modeling, service, and validation teams the alternatives and interfaces they need to implement and compare. Those teams specify network architectures, conventional model settings, combiner training, service implementation, and validation protocols.

## 1. Define responsibility and eligibility from the delivery requirements

**What work is being assigned, who can do it, what must they return, and which quality, time, cost, and acceptance conditions constrain the choice?**

### 1.1 Choose the unit of assignment

Use the task and the procedure from [Chapter X](../system/interfaces.md) to identify whether the choice covers a full request or a defined stage. Models that predict the same quantity can compete for one responsibility. A candidate generator and a constraint verifier perform distinct jobs.

Define the case as an object, jointly decided group, sequence, or ongoing task. Preserve joint budgets, constraints, and identity mappings when dividing work. Fine-grained routing can exploit local strengths but incurs switching and reconciliation costs. Assigning the whole case preserves context but leaves one responder with all the local difficulties. Refer changes in component dependencies to [Chapter X](../system/interfaces.md).

### 1.2 Specify the deliverable and the responder's responsibility

Identify the required answer, prediction, distribution, ranking, decision, program, or joint output. Specify completeness, meaning, format, executability, feasibility, and task-specific quality requirements. Statistical validation may support a model's quality. A rule or solver may certify particular conditions. A specialist can supply a professional judgment and its basis. Identify which properties still require a separate check.

Include selection and verification in the path of a responder that only proposes candidates. An answer marked final must meet the same delivery requirements. Define what a partial result, postponement, or no-result status means wherever the task permits one.

### 1.3 Separate signals available before and after an answer

Before the first call, the router can use the input, known task type, object attributes, required modality, permitted information, visible history, and current service availability. Parsing, encoding, and preliminary judgments used to obtain these signals belong in the routing cost.

After a first answer, its content, model scores, required checks, execution results, completeness, and resources already spent may also be available. Specify which results a second responder sees and what it should judge independently. A comparison that requires several answers belongs after their calls. A router intended to skip those calls must predict the difference from information already visible. Later ground truth can support training and evaluation.

### 1.4 Establish eligibility before comparing quality

Check modality, input length and scope, access to required records, permitted use, completion by the deadline, and downstream compatibility. Then compare eligible responders on conditional quality, cost, and other task values. Overall strength gives a starting point. A case-specific choice needs evidence linked to the input or progress already observed.

Update the eligible set if a service goes offline, an expert cannot accept cases, or a tool is missing. A domain designation describes an intended role. Confirm its scope and operating conditions.

### 1.5 Distinguish case requirements, population objectives, and shared capacity

A request may have a spending cap, deadline, mandatory checks, and completeness requirements. Population objectives may concern mean loss, automatic completion, total spending, or quality across request groups. Preserve the unit of each requirement.

Expert capacity, model quotas, and shared infrastructure limit concurrent work. Referrals need a recipient who can finish in time. Parallel calls need sufficient peak resources. Use an authorized queue or alternative when capacity runs short. Combine quality, cost, and delay only when the project defines their exchange rate. Otherwise retain each constraint and check the distribution of results and resource use over the full task.

### 1.6 Represent disagreement, unavailability, and noncompletion explicitly

Multiple responders can agree, conflict, return only some results, or leave no deliverable. Define the next action for each state, such as checking, retaining a qualified result, referral, postponement, or returning an agreed status.

Distinguish call failure from a completed search finding no suitable answer, and a referral never accepted from a review that ended without a decision. Sections 11–13 assign responsibility for these branches. [Chapter XIII](../inference/reuse.md) defines cancellation and budget termination. [Chapter XVI](../interaction/history.md) handles new observations and actions.

### 1.7 Separate known facts, reasons to compare, and evidence for adoption

Interfaces, versions, permitted scope, visible signals, availability, and resource limits establish what can run. Relative strengths, complementarity, predictability of the right route, gains from fusion, and benefits of deferral require task evidence. Explain why an option merits comparison and what would justify deploying it. Reuse adequate existing evidence.

For an unresolved choice, name the responders and conditions to compare, who can determine the outcomes, and which finding would change the preferred design. The relevant specialists handle data audit, outcome construction, and comparison design.

## 2. Choose a route from the baseline, recognizable differences, and complementary results

**Should one deployment handle the request, should the system assign cases in advance, should it call again after an answer, or should it combine several outputs? How does the chosen procedure reach an authorized outcome?**

### 2.1 Locate the outstanding problem in the complete baseline

Establish what one competitive deployment can already deliver with the available information, time, and money. Remaining losses may concern an input region, an output property, a rare costly error, or average quality. Trace the cause. Missing information belongs in [Chapter XII](../inference/retrieval.md), missing model capabilities in the model and reuse chapters, and omitted computation in Chapters X and XIII.

If another responder can fill the gap, compare assigning it the case, obtaining a second result, and asking it to review the first. Define the affected cases, when to call, and how the output affects delivery.

### 2.2 Use observable conditions to identify plausible routes

| Established condition | Route to compare | Evidence required | Benefit and additional cost |
|---|---|---|---|
| One deployment covers the task within its limits | Single general-purpose deployment | Scope, complete quality, and operating cost | Clear ownership and maintenance. Revisit when a specific gap appears. |
| Responders have stable strengths recognizable before answering | Pre-answer routing | Predictability of relative quality or cost from current inputs | Call only the selected responder. Pay for routing and mistaken choices. |
| A first answer and its checks reveal when another call helps | Cascade | Which states justify which responder, and how its answer will be used | Some cases can finish early. Escalated cases retain all preceding costs. |
| Outputs may complement each other and a selector can identify a better one | Generate several and select | Candidate coverage, comparability, and actual selection quality | More possible answers at the cost of generation, comparison, and checks. |
| Predictions align and joint use can improve the target judgment | Fixed or learned fusion | Alignment, conditional errors, fusion inputs, and final gain | Exploit complementary predictions. Maintain all required members and interfaces. |
| Responders can contribute complementary interpretation, checks, or corrections | Collaboration with defined roles | Each contribution, means of coordination, and acceptance rule | Complete work beyond one responder at the cost of communication and handoffs. |
| The current result is inadequate and an authorized recipient can help | Expert deferral or alternative handling | Relative ability, acceptance conditions, deadline, and return agreement | Extend the scope of service when the subsequent path can finish. |

A system may first route by hard requirements, then use a bounded cascade, obtaining several answers only on selected cases. At every decision specify the signals already visible, additional calls, and final product.

### 2.3 Decide separately who starts, who follows, and how to use results

Routing chooses a responder now. A cascade decides whether to make another call after seeing the current result. Selection or fusion determines what to deliver from results already obtained. Keep their information requirements and costs distinct.

A learned gate may choose one responder and skip the rest, or weight several outputs and require all those calls. Even a near-zero weight saves computation only if the execution procedure skips the call. Likewise, a cheap first answer followed by possible escalation and an up-front prediction of which model to call expose different opportunities for error and expense. Compare each complete path.

### 2.4 Determine whether the system can exploit complementarity

When another responder wins on some cases, ask whether the system can recognize those cases before calling, recognize the better answer after generation, or improve on either answer by combining results. A difference visible in an input can support routing. One that requires the answer can support selection. Some error patterns help primarily through fusion.

Differences in architecture, training, or prompting can suggest candidates, including variants of one architecture. Task-specific errors and informative differences determine whether the mechanism in Sections 5–10 can realize a gain.

### 2.5 Preserve the target and joint structure

Align object, forecast origin, outcome definition, class labels, units, events, ranking pools, and structural elements. Connect outputs serving different targets through the existing procedure. Include joint constraints and nonlinear postprocessing. Individually valid local outputs can form an invalid whole. Specify the meaning of the result after averaging, voting, reranking, or synthesis.

Use the decision costs established in [Chapter I](../formulation/targets.md). Agreement with an intermediate prediction, high generation probability, and support from many responders convey different evidence about what the user needs.

### 2.6 Define the return when a route is unavailable or inadequate

A router may lack a signal, an eligible candidate, or an available selected service. A cascade may exhaust its options without a qualifying answer. A combiner may receive incomplete predictions, changed scales, or conflicting results. Specify the trigger, recipient, deadline, and deliverable for each relevant branch.

The system may retain an existing qualified result or use an authorized deterministic fallback, expert referral, delay, partial result, or refusal. Include all branches when measuring coverage and full cost.

### 2.7 Follow the order of the decisions

Sections 3–4 establish the single deployment and candidate set. Sections 5–6 address pre-answer selection and its training evidence. [Section 7](combine.md#7-use-existing-results-to-decide-whether-to-call-another-responder) covers further calls. Sections 8–10 cover choosing one answer, combining aligned predictions, and coordinating generative outputs and agents.

Sections 11–13 address delivery, referral, and temporary noncompletion. Sections 14–16 compare complete quality, costs, maintenance, and final responsibility. A narrower decision can use one relevant section. Its result should still identify who handles the case, what is known when chosen, which calls run, how the results are used, and who takes over if they fall short.

## 3. Establish a competitive single deployment

**Can one deployment with the necessary inputs, computation, and checks handle the task? Which residual differences might another responder improve?**

### 3.1 Use a deployable end-to-end reference

Include the actual inputs, model or rules, required computation, and result checks. Connect available information and existing solvers as designed before estimating quality and cost. A retrieval-and-ranking procedure, prediction followed by optimization, or generation followed by execution checks can each constitute one deployment. Compare adding another responder to a given role against the complete path the project would actually use.

### 3.2 Retain mechanisms internal to established models

Define a single deployment by its runtime responsibilities and maintenance boundary. The trees in a gradient-boosted decision tree model or random forest are part of its established learning and inference mechanisms. Select them through the modeling chapters. An external choice arises when several independently complete predictors can run and the system must decide which to call or how to combine them.

Multiple heads, conditional computation, and sparse expert layers can likewise be internal. Switch Transformers route internally to use parameters sparsely, with training-stability, communication, and compute implications ([Fedus et al., 2022](https://www.jmlr.org/beta/papers/v23/21-0998.html)). A system calling only the complete model treats it as one responder. Independently deployed models require explicit external routing. Charge internal resources to the model and external gates, calls, fusion, and reception to the deployment. Model design and sharing decisions govern parameter sharing and expert training.

### 3.3 Identify requirements met and the remaining reason to expand

Establish where the current deployment meets quality, deadlines, budget, and required properties. Classify remaining cases by what would change the outcome, such as missing information, insufficient model capability, unfinished computation, unavailable checks, or handling unsuited to a particular request.

Add a responder when it supplies a missing capability in time. Send a faulty interface, deficient input, or omitted check to its owner. If the current deployment meets the requirements and there is no additional quality objective worth its cost, record its scope, evidence, and reasons to revisit.

### 3.4 Relate request differences to observed performance

Examine meaningful conditions such as modality, language, object scope, output structure, time horizon, constraint size, and available records. For a poorly served group, identify the responder likely to help and the signals needed to choose it. More groups add routing and maintenance work. Small groups with little feedback offer weak evidence of a relative advantage.

Connect errors to consequences. Even rare requests can justify a specialist when losses are high, the cases are recognizable, and the recipient can deliver enough benefit.

### 3.5 Compare permitted uses of existing capabilities

Alternative input organization, extra information, a different computation budget, or an existing verification interface may close the gap. Compare their complete quality and cost with another responder. [Chapter XIII](../inference/reuse.md) defines additional compute, progress, and stopping. [Chapter XII](../inference/retrieval.md) defines information sources and terms of use. Configure the baseline with the capabilities it would actually use. Where the evidence already establishes its boundary, proceed directly to comparison on the unresolved choice.

### 3.6 Account for updates and maintenance

Record versions of inputs, model, solver settings, and checkers. Identify which evidence and operating conditions need rechecking after an update and which interfaces continue to apply. Another responder introduces call interfaces, relative-performance evidence, routing or fusion relationships, and unavailability branches. Include their upkeep through deployment.

A capability useful only in training or offline analysis may stay there. [Section 14](deferral.md#14-decide-whether-additional-responders-justify-their-full-costs) compares runtime combinations with distillation and merging into one deployed model.

### 3.7 State when to retain or extend a single deployment

| Current finding | Decision | Evidence to retain |
|---|---|---|
| The deployment meets the task and an addition has no identified role | Use the single deployment | Scope, quality, cost, and trigger for reconsideration |
| Another responder excels in a known input region | Compare pre-answer routing | Conditional advantage, signals, and cost of a wrong choice |
| A useful first-answer check identifies a gap another responder can fill | Compare a cascade or referral | Trigger, relative gain, and acceptance deadline |
| Predictions complement one another and extra calls are affordable | Compare selection or fusion | Alignment, realized gain, and complete cost |
| Required information, computation, or a permitted delivery path is missing | Revisit the corresponding design or add a responder with that responsibility | Specific gap, interface, and permitted scope |

Deliver a reference deployment, the outstanding gap, and the reason for expanding. Each additional responder should have a defined contribution against that reference and evidence that would justify adoption.

## 4. Choose candidates by responsibility, availability, and complementarity

**Which capabilities deserve consideration, when can they take a case, what advantage or complementary information might they bring, and how large a set can the project maintain?**

### 4.1 Record actual interfaces and scope

Start with established general-purpose or adapted models, modality specialists, rules, solvers, fixed tool procedures, and authorized experts identified in Chapters VIII–IX. Verify new sources through research or the relevant specialist.

| Candidate record | Contents | Use in selection |
|---|---|---|
| Responsibility | Complete answer, local prediction, comparison, verification, correction, or expert judgment | Place in the procedure |
| Required inputs | Modality, length, objects, times, records, and history | Eligibility and work needed to obtain inputs |
| Output | Target, format, score meaning, and success and failure states | Comparison, combination, or handoff |
| Capability evidence | Requests covered, relative quality, known limits, and source of evidence | Reason for choosing the candidate |
| Operating conditions | Latency, charges, capacity, hours, and call limits | Ability to finish within budget |
| Versions and dependencies | Model, prompt, tools, records, postprocessing, and checks | Applicability of previous comparisons |

Collect enough information for the decision at hand. For claims such as “stronger,” “specialized,” or “cheaper,” identify the task, input, and operating conditions under which they hold.

### 4.2 Organize candidates by their role

Distinguish alternative providers of one result, contributors of complementary predictions or evidence, and recipients who check, repair, or handle exceptional cases. One capability can serve several roles, each with specified inputs and outputs. Evaluate its scores as judgments when it evaluates, and its answer quality when it generates an answer.

Different prompts, tools, information, or constraints can turn one base model into several comparable procedures. Record what changes, the associated cost, and its demonstrated effect. A role name alone provides little evidence of a behavioral or informational difference.

### 4.3 Align objects, times, targets, and output meanings

Check object identifiers, forecast origin and information cutoff, units, and labels. Current-state and future-state predictions need an explicit task relationship. Different label sets require a justified mapping or a statement of coverage.

A number can be a class probability, preference win probability, generation probability, similarity, or solver objective. Establish its meaning, any necessary conversion, and the basis for that conversion. Match segments, detections, sequence positions, or graph nodes in structural outputs and define the treatment of unmatched elements. The final output must meet the joint constraints. [Section 9](combine.md#9-combine-aligned-numerical-probabilistic-ranked-or-structured-predictions) covers fusion.

### 4.4 Distinguish differences in capability from differences in information

Responders can use different records, tools, histories, search results, or measurements. When added information explains an advantage, include access rights, acquisition time, and cost. Ask whether the existing deployment could improve with the same information.

Where specialist training, computation, or professional judgment accounts for the advantage, specify the processing capability and what evidence it can return. Chapters VII and XI handle information available only during training. A realistic comparison can allow unequal information. Describe what the new source contributes, what different processing contributes, and what each costs.

### 4.5 Identify usable strengths from conditional relative performance

Evaluate candidates on the same requests with outcomes or reliable judgments and a common task cost. Overall quality helps choose a reference. Conditional differences identify requests worth reassigning. Examine common failures for a shared limitation.

Choosing the best available answer in hindsight describes the selection potential of a fixed candidate set. Measure how much a real router or selector can recover with its available information. A fused result can be new and needs direct evaluation. The best existing candidate then serves as a reference.

Error correlations, architectures, and training sources suggest where to look. Verify consequences, location of the errors, output semantics, and the mechanism that would exploit the difference. Similar averages can mask important strengths, including useful roles for a weaker model.

### 4.6 Build a maintainable subset by marginal contribution

Start with a few candidates with distinct roles or plausible complementary strengths. Check the change in scope, quality, or cost when each joins the existing set. A strong standalone model may duplicate existing information. A weaker one can serve a well-defined subset or check.

More candidates require more comparisons, evidence, operating support, and updates. Specify each member's scope, fallback, and removal condition. Rare selection, little fusion gain, or high upkeep warrants another comparison.

### 4.7 Recheck relationships when versions or feedback change

Changes to models, prompts, tools, information, or expert availability may affect quality, input requirements, response behavior, price, or capacity. Update the affected router, combiner, or receiving arrangement. State what logs support when only referred cases have an expert opinion, only selected models receive feedback, or a responder's actions change the eventual outcome.

Deliver the candidate set, responsibilities, current eligibility, output mappings, evidence for complementarity, and reasons to update or remove a member. Use these findings to design initial selection, escalation, and result use.

## 5. Route using information available before an answer

**Before obtaining any candidate answer, which available conditions justify assigning the case to a particular deployment?**

Some responders can accept only certain inputs. Among eligible responders, case information may predict which is worth calling. Execute known eligibility rules first, then use rules or learned estimates for uncertain relative performance.

### 5.1 Define the full responsibility transferred by one routing decision

For each candidate identify what it receives, what information it acquires, what it does, and what it delivers. The unit may be a model, rule system, solver, or a complete procedure with retrieval, tools, and checks. Identical models with different authorized information or tools can represent distinct deployments.

A branch must cover its agreed responsibility. Consecutive jobs such as generating candidates and proving feasibility need an interface in [Chapter X](../system/interfaces.md). The router may then choose the provider of either job. Preserve the case unit from Section 1.1 and the joint constraints, state, and consistency requirements of [Chapter III](../formulation/joint.md). Route a group as a whole when it requires joint solution. If divided, assign responsibility for coordination and relate each call to the user-facing unit.

### 5.2 Turn known acceptance conditions into eligibility rules

Use modality and length, supported objects and tasks, record access, execution permissions, output interfaces, and deadlines to form the eligible set. Reuse established project requirements.

| Known condition | Immediate choice | What remains to check |
|---|---|---|
| Form or size exceeds a candidate's capability | Exclude it or use a defined conversion | Information retained and conversion cost |
| The result needs a specific interface or verifiable property | Retain candidates that supply it | Quality, completion, and cost |
| Required records or tools are unavailable | Consider candidates with the necessary access | Whether they cover the same deliverable |
| A service is unreachable or cannot accept in time | Choose an available candidate or an authorized alternative | The recipient and resulting delivery status |

Keep known eligibility distinct from estimated quality so configuration mistakes, erroneous performance estimates, and service changes can be diagnosed. An empty eligible set invokes the agreed alternative.

### 5.3 Use only signals visible at this decision

Identify the source, arrival time, and acquisition cost of request data, reliable task labels, structure, source, language, object state, history, permitted information, model versions, and service status. Reuse information established in [Chapter XII](../inference/retrieval.md).

Charge an additional encoder, classifier, or large language model (LLM) for its latency, calls, and failures. Define a destination for missing fields. Retain the estimated status and scope of an inferred domain or difficulty. Answers, their confidence, checks after execution, and another model's critique arrive after the relevant calls. In benchmarks, dataset identity, published difficulty, and true answers also have different visibility. Use only fields available in the intended deployment ([Dekoninck et al., 2025](https://proceedings.mlr.press/v267/dekoninck25a.html)).

### 5.4 Prefer rules when the division of work is stable

When a trustworthy interface identifies the task and evidence supports a stable division of work, assign requests by task, modality, language, source, object class, or business constraint. An established general-purpose deployment can handle unrecognized or conflicting conditions.

Rules cost little to run and are easy to inspect and revise. Specify their evidence, upkeep, intersections, unmatched cases, and treatment of incorrect metadata. A domain name identifies a candidate for comparison. Enable it with results from that domain. If a domain label conceals important within-domain differences, add informative conditions or learn relative gain. Retain a small effective rule set as a comparator for learned routing.

### 5.5 Decide whether to route in stages and what each stage retains

Filter on hard eligibility, group by task or input structure, then compare cost and quality within a group. Hierarchies reduce comparisons but can permanently exclude a good candidate and introduce interfaces to maintain.

Retain one group when membership is reliable. For ambiguous or mixed requests, retain several groups and choose one responder from their union, or assign a generalist capable of the whole task. Retaining identities costs no generation calls until the responders actually run. Record who each level can exclude, its grounds, and recovery. If early exclusions repeatedly lose the best candidate, change the grouping or widen retention. Chapters VIII and XV address specialist training and sharing.

In a conversation or repeated work on the same object, choose per request or retain a responder across requests. Reassignment requires the history, commitments, and execution state to transfer intact. Continuity reduces transfer and interpretation costs but still needs a destination for newly arising requirements. Decide from state portability and the consistency the task requires.

### 5.6 Compare costs, capacity, and operating conditions among eligible candidates

When several candidates deliver sufficient, similar quality, choose on expected charge, completion time, queue length, concurrency, or availability. Keep quality qualification separate so routing can respond to load. Estimate costs for the actual input, including context and output length, tools, model loading, and interservice transfers. Queuing, inference, and final checks all affect latency. Verify total costs behind size or unit-price comparisons.

Stay within the task's approved alternatives when adjusting to load. Diverting a busy branch to a materially weaker responder changes its quality commitment. If candidates differ only in capacity and response time, operational load balancing may suffice. [Chapter XIII](../inference/reuse.md) handles the complete budget and schedule.

### 5.7 Compare semantic routing costs with the consequences of misrouting

Without reliable task labels, match the request to known examples in an existing representation or use a classifier, LLM, or agent to identify requirements and choose among registered capabilities. A language model can consult descriptions and return a proposed recipient and triggering fields. Consider this when language conditions are complex and the judgment is affordable.

Include inference, description upkeep, and output parsing. Require registered candidate identifiers and inspectable fields. Enforce eligibility in a deterministic interface and keep descriptions aligned with deployed configurations. A routing judgment nearly as expensive as answering needs a correspondingly large gain.

Semantic relevance can narrow the pool. A judgment that one eligible responder is likely to perform better requires comparative outcomes. Combine these mechanisms where the available signals support both.

### 5.8 Specify the routing output, failures, and conditions for changing course

Return the selected capability and version, scope, allowed information and tools, required inputs, expected delivery conditions, and version of the rule or estimator. Maintain the link from interfaces to dependent rules and records.

Use the agreed alternative when no one qualifies, a supported default when eligible candidates cannot be distinguished, and an available alternative when the selected responder fails to accept. Retain existing state and outputs during rerouting and state what may be reused. Record the actual candidates, exclusions and reasons, selected branch, and acceptance outcome, subject to existing data permissions. These fields distinguish omission from the candidate set, poor selection, and service failure.

Use rules when their signals reliably identify roles, cost little, and give boundary cases an acceptable destination. Consider learning when relative performance varies with pre-answer inputs, and a cascade when the informative difference appears only in a first answer.

## 6. Learn which responder suits the case

**When rules leave candidates unresolved, which difference should the router learn, from what evidence, and over what scope?**

Learned routing requires a consequential performance or cost difference and information available before answering that might explain it. Tie supervision to the benefit of an actual change of assignment.

### 6.1 Express correct routing as a task gain

Specify the goal. It may be lower expense at a required quality level, higher quality at fixed resources, specialist handling for particular difficulties, or simultaneous quality, deadline, and capacity constraints. Estimate conditional performance and the effect of switching. Generic difficulty helps only to the extent that it predicts differences. All candidates may succeed or fail together on a hard or easy request.

Hybrid LLM uses the quality difference between a small and a large model. RouteLLM learns pairwise preferences on common prompts. Both ground routing in comparisons between actual candidates ([Ding et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/b47d93c99fa22ac0b377578af0a1f63a-Abstract-Conference.html); [Ong et al., 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html)).

### 6.2 Choose the quantity the decision requires

| Decision | Quantity to learn | Conditions and advantages |
|---|---|---|
| Find a low-cost candidate that meets a requirement | Success probability, task loss, or quality distribution for each candidate | Separates cost and quality. Align targets and score meanings. |
| Decide whether to switch from a reference | Reduction in loss, quality difference, or net gain | Focuses on the increment. Needs comparable evidence on common requests. |
| Use relative quality judgments | Pairwise preference or candidate ranking | Can use humans, teachers, or evaluators when preferences reflect delivery goals. |
| Identify several adequate candidates | Candidate suitability or multiple acceptable labels | Retains ties and near-equivalents for choice on runtime conditions and expense. |

A single-best label can work, but represent the magnitude and uncertainty of differences. One random generation can reverse a near tie. Training on every such reversal as a serious error can spend capacity on immaterial distinctions. RouterDC accommodates several good candidates for one request in its supervision ([Chen et al., 2024b](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7a641b8ec86162fc875fb9f6456a542f-Abstract-Conference.html)). Retain an absolute quality criterion where delivery requires it. Relative superiority alone cannot establish adequacy.

### 6.3 Match the routing mechanism to available inputs and records

Use performance on similar requests, a quality estimator for each candidate, a candidate comparator, or a learned representation of requests and capabilities. Nearest-case records offer a starting point. Learned interactions can express finer differences when history predicts the behavior of current candidates.

Reuse pretrained encoders for language or other complex inputs. RouteLLM constructs routers from preference data. RouterDC learns both request and model representations through dual contrastive learning, associating a request with suitable models ([Ong et al., 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html); [Chen et al., 2024b](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7a641b8ec86162fc875fb9f6456a542f-Abstract-Conference.html)). The modeling chapters handle training and model settings. Compare input requirements, candidate count, evidence needed for newcomers, and runtime computation. A classifier over fixed candidates usually needs updating when the set grows. Candidate descriptions or representations accommodate changes more directly, but still need evidence on the new combination.

### 6.4 Prefer comparable results on common requests

Run plausible competitors in their real configurations on representative requests and evaluate against the same delivery standard. Record request conditions, information actually provided, outputs, checks or outcomes, and costs. Retain justified differences in information access.

Outcomes, executable tests, human judgments, pairwise preferences, and verified teacher ratings can provide supervision. A teacher may be a model, an agent, or a higher-budget procedure. Verify its judgments against the task. Agents can organize requests, run candidates, locate checks, or construct labels. Record evaluator–candidate relationships and examine systematic preferences. If the judge assesses style while the task depends on numerical error or constraint satisfaction, supplement its judgments with the missing checks. Identify which fields govern selection and which support diagnosis. [Chapter V](../data/supervision.md) covers supervision.

Where generation is stochastic, retain repeated outputs, variation, or ties for consequential comparisons. Prioritize important requests, easily confused candidates, and routing boundaries under [Chapter VI](../data/allocation.md). RouterBench illustrates a common-request record structure spanning multiple models ([Hu et al., 2024](https://arxiv.org/abs/2403.12031)).

### 6.5 Determine what historical allocation logs actually observed

Logs often contain outcomes for the selected responder alone. Check who received comparable cases, where difficult cases went, when unselected candidates have feedback, and how rejection, delay, or later human intervention affected observation. Raw success rates reflect assignment and case difficulty as well as ability.

If assignment cannot change the label and that label was observed, score each eligible predictor against it wherever the record contains the inputs that predictor would have had at decision time. If the responder takes an action that can change the outcome, replay can produce an alternative action. Estimating what would have happened under that action requires evidence that identifies its effect for the cases of interest. See [Chapter V, §11.3](../data/partial.md#113-establish-identification-and-support-for-alternative-actions).

For a single routing decision, the inverse-propensity estimator in [Chapter XI, §7.6](../system/feedback.md#76-cover-states-the-learning-policy-will-actually-visit) uses the probabilities under which the historical policy assigned cases. Check that those probabilities are known or reliably estimable, that every assignment the new router would make had positive probability for comparable cases, and that rare assignments do not dominate the estimate. If an assignment had zero probability, estimating its outcome requires additional evidence, such as an independently supported account of how the action affects the outcome, or new observations under an authorized assignment. Otherwise, limit the comparison to assignments the evidence covers. [Swaminathan and Joachims (2015)](https://proceedings.mlr.press/v37/swaminathan15.html) examine how variable weights affect learning from logged feedback.

The effective sample size $n_{\mathrm{eff}}=(\sum_i w_i)^2/\sum_i w_i^2$ diagnoses weight concentration. In 1,000 records with 900 weights of 1 and 100 weights of 10, it is about 331. In terms of weight dispersion, this resembles roughly 330 equally weighted records. Actual precision also depends on outcomes and their dependence. A new router that more often chooses historically rare assignments can concentrate the weights further. Where the relative outcomes remain unknown, retain a route supported by the available evidence.

### 6.6 Estimate quality and cost separately before applying the project tradeoff

Choose the least expensive candidate expected to qualify, maximize quality within budget, or use agreed weights for loss and cost. Apply hard interfaces, permissions, and constraints as eligibility conditions. Preserve requirements on average quality and critical subgroups.

Preference win probability indicates the direction and frequency of a relative judgment. Paying more also requires information about the size of a gain, task loss, or an agreed tradeoff in preference units. RouteLLM adjusts a threshold to control the proportion sent to the stronger model. Convert that proportion to charges under actual input, output, and service conditions ([Ong et al., 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html)).

Distinguish predicted responder quality, the predicted gap, and uncertainty about that gap. A competitive default avoids needless switching on weak evidence or negligible differences. The quality of a policy optimized against estimates depends on how well they reflect actual outcomes ([Dekoninck et al., 2025](https://proceedings.mlr.press/v267/dekoninck25a.html)).

### 6.7 Admit new responders, tasks, and versions on evidence

Register inputs, outputs, allowed information, fees, and service conditions. Compare a newcomer with existing deployments on target requests. Descriptions, published evidence, related models, and earlier tasks can prioritize regions to investigate. Current project evidence sets the initial scope.

With limited records, retain the default outside supported regions and expand as evidence accumulates. Obtain comparison feedback through permitted exploration or offline comparison, as authorized. [Chapter VI](../data/allocation.md) allocates these opportunities. Bind evidence to models, prompts, indexes, tools, and generation settings. Price changes affect the tradeoff. Capability changes require new relative-quality evidence. RouteLLM reports transfer across tested model pairs, and Hybrid LLM examines transfer and pairwise quality differences. Check the target combination before extending their findings ([Ong et al., 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html); [Ding et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/b47d93c99fa22ac0b377578af0a1f63a-Abstract-Conference.html)).

### 6.8 Adopt the router on realized assignment outcomes

Compare with a competitive single deployment and simple rules. Determine whether the router reaches cases a candidate improves, diverts important cases from a reliable option, and saves enough to pay for selection, comparative data, and maintenance. Routing-label accuracy aids diagnosis. Delivery quality and full costs decide adoption.

Confusing two equally good candidates may affect only expense. Missing the sole candidate that satisfies a critical requirement changes coverage. Reflect the consequences in the comparison and, with [Chapter XI](../system/learning.md), in training. If hindsight selection offers clear potential but pre-answer signals recover little of it, check whether useful signals appear after a first answer. Try a cascade if the resulting gain can pay for observation. Retain the simpler deployment if it cannot.
