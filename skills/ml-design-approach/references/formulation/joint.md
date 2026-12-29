# Objects and joint decisions

Chapter III · §§1–3 · [§§4–8](structures.md) · [§§9–15](properties.md)

**Which objects should contribute information to one another, which outcomes should be predicted jointly, and which decisions should be made together? Which relationships and properties must the computation preserve to improve the complete result?**

The same data can be organized as individual items, windows, sets, hierarchies, graphs, or continuous fields. A system can produce the same deliverable through itemwise predictions, separate outputs that share context, a joint probabilistic model, or several predictors followed by a common solver. The choice depends on which distinctions, dependencies, and coordinated decisions the task requires, and on the information, supervision, and computation available.

[Chapter I](targets.md) defines what the system learns and what its predictions mean. [Chapter II](candidates.md) determines how the system obtains candidates and finds a solution. This chapter defines which objects it processes together, how they relate, and which structural properties it preserves. These choices can vary independently. The same learning target can support different scopes of interaction. A different candidate generator or solver can preserve the same relationships.

Start with a specific limitation and reuse existing object definitions, relation records, findings about input availability, and validation results. Determine whether the system lacks information exchange, a representation of statistical dependence, a way to ensure joint feasibility, or a property the task requires. Compare methods that address the identified limitation.

## 1. Define the objects and the scope of a single decision

### 1.1 Distinguish records, prediction targets, and joint decisions

The storage format suggests one way to group the observations. The required output and the relationships among observations determine the appropriate modeling units.

| Unit | What to specify | Design implication |
|---|---|---|
| **Raw record or observation** | Does a record describe an object, an event, a time slice, a local measurement, or a repeated entry? | How to assemble the available information and handle duplicates or omissions |
| **Underlying object** | Its identity, lifetime, spatial or temporal extent, and the records that refer to it | Which records can be linked and which objects must remain distinguishable |
| **Input context** | The other group members, history, neighbors, global quantities, and external conditions available for this object | Which relationships the model can use and whether the information arrives in time |
| **Unit of prediction** | A label, an object, a group of variables, a trajectory, a complete structure, or results at several levels of detail | How to represent outputs, align labels, retain information, and identify errors |
| **Unit of joint decision** | Which outputs share an objective, resources, rules, or execution conditions and must be chosen together? | Whether to select, optimize, coordinate, or revise decisions jointly |
| **Unit of evaluation** | Does quality depend on an item, a complete structure, a group of requests, a time horizon, or some other unit? | How local improvements affect overall quality and whether the evaluation captures consequential errors |

These units can differ. Several objects can supply context for separate outputs. Several predictors can produce parameters independently for a common solver. A computational batch can contain several logically independent instances. In that case, the computation must respect the boundaries that apply in deployment.

### 1.2 Specify one-to-many, many-to-one, and variable-size outputs

Record how inputs correspond to outputs. Several arrangements are possible.

- Several records support a single prediction about an object.
- One input calls for several objects or several attributes.
- The input and task conditions determine the number of outputs.
- The same object has different outputs at different times, scales, or levels of a hierarchy.
- Some outputs must refer back to an input location, a persistent identity, or another output.

Check whether the representation can express an empty result, a variable number of objects, duplicates, missing components, and multiple valid structures. If annotations cover only part of the result, specify which parts receive supervision, which correspondences the model must infer, and what evidence establishes the correctness of the whole.

Compressing several objects into one number or vector too early can erase distinctions that later stages need. Retaining every record increases the cost of computation and record linkage. Choose the degree of compression according to the objects, relationships, and statistics the remaining stages require.

### 1.3 Define group boundaries and when a group becomes available

A group can be processed as a whole only once its membership is sufficiently well defined. Specify how members are identified, when the group is complete, which records may arrive late, and what the system can see at the deadline.

Possible boundaries include a fixed window, an event, the lifetime of an object, a connected component, a spatial neighborhood, the set of items awaiting a decision, or a group formed dynamically for the task. Any boundary can exclude relevant interactions across groups or admit many irrelevant objects.

If waiting for the full group takes too long, compare streaming updates, early delivery of partial results, retention of global state, and reconciliation when new information arrives. The task determines which previously delivered results may be revised.

For each proposed increase in scope, identify the information or coordination it adds and the additional waiting time, storage, computation, and update work it requires.

### 1.4 Identify what the objects must preserve together

Several distinct requirements can justify processing objects together.

- **Complementary information.** Other objects, earlier observations, or neighbors help distinguish outcomes that the current input leaves ambiguous.
- **Statistical dependence.** A subsequent calculation depends on how several uncertain quantities vary together.
- **A joint objective.** The combination of outputs or the course of the entire process determines quality.
- **Coupled feasibility.** Several outputs must jointly satisfy resource, logical, matching, or execution requirements.
- **Properties under changes of representation.** Reordering objects, changing coordinates or granularity, or switching representations requires a specified correspondence between results.

These requirements call for different mechanisms. The following sections examine information exchange, joint distributions, joint optimization, and ways to preserve required properties. Each source of complexity should serve an identifiable purpose.

### 1.5 Define the objects and horizon covered by an action or policy

[Chapter I, Section 3.1](targets.md#31-define-the-complete-decision-the-policy-will-make) distinguishes a single action, a joint decision about several objects, a complete sequence of actions, and a closed-loop policy that chooses again when new information arrives. Here the question is which objects and how much time each decision covers.

Record which decisions may be deferred, which actions have already been executed, which objects can communicate, and what must be settled before the next observation. These details determine how much work belongs to a single joint output, a sequence planned in advance, or a policy that updates during execution.

[Chapter I](targets.md) examines the evidence needed to learn a policy and compare alternative actions. [Chapter II](candidates.md) covers the operation of candidate generation, planning, and search. These findings establish the objects, time horizons, and information boundaries that must be considered together.

## 2. Determine which stages require joint processing

**What would joint processing improve, and does that improvement require shared inputs, shared learning, joint uncertainty, or a joint decision?**

### 2.1 Distinguish four arrangements that can be combined

| Arrangement | When to consider it | Implementation | Benefit and cost |
|---|---|---|---|
| **Shared context** | Other objects or earlier observations contain useful information | Aggregate features or state, propagate information along relations, or learn interactive representations before producing outputs | Gives the predictor more evidence. Requires data acquisition, linkage, communication, and computation over the context. |
| **Shared model components** | Objects, outputs, or tasks follow reusable patterns | Share parameters, representations, or components while retaining necessary object-specific inputs and specialized components | Pools evidence across tasks and reuses computation. Differences between tasks and interference during learning need attention. |
| **Joint uncertainty** | Compound events, aggregate risk, or later calculations depend on joint variation | Learn a joint distribution, relevant dependence parameters, or coherent scenarios | Supports decisions about uncertainty across the whole result. Requires sufficient data and a suitable representation. |
| **A joint final decision** | Choices interact through objectives, constraints, or execution requirements | Evaluate complete candidates or use structured inference, constrained selection, optimization, or coordination | Resolves trade-offs and enforces joint feasibility. Requires a suitable interface and computation for each instance. |

A shared model can answer item by item. Several independent models can support a joint decision. Specify what each arrangement makes possible before deciding which combinations to compare.

### 2.2 Use the final calculation to test whether itemwise decisions suffice

Let $x$ denote the available information, $a=(a_1,\ldots,a_m)$ the decision, and $Y=(Y_1,\ldots,Y_m)$ the unknown outcome. First suppose that, conditional on the available information, the decision leaves the distribution of $Y$ unchanged. Suppose also that the loss has the form

$$
L(a,Y)=\sum_{i=1}^{m} L_i(a_i,Y_i)
$$

and that the feasible set is the Cartesian product of the individual action sets. The conditional expected loss is then

$$
\mathbb{E}[L(a,Y)\mid x]
  = \sum_{i=1}^{m}\mathbb{E}[L_i(a_i,Y_i)\mid x].
$$

Each term can be minimized separately. Each decision needs the relevant marginal quantity conditional on $x$. The outcomes $Y_i$ may be correlated.

When actions affect the outcome distribution, include their effects in the risk and check whether each term depends only on its corresponding action. If an action affects another object's outcome, preserve that relationship when deciding whether the problem still decomposes.

Itemwise predictions can use shared context. The decomposition conditions every risk on the same information $x$. How the predictor uses that context remains a design choice.

The argument establishes **what the final decision requires for a given risk and information set**. With finite data and model capacity, richer context, shared representations, or a better inductive bias can improve estimates of the marginal quantities. Evaluate those learning and information gains separately from the need for a joint decision.

The loss determines which label dependencies matter in multilabel classification. Two examples illustrate the distinction. [Dembczyński et al. (2012)](https://epub.ub.uni-muenchen.de/91571/1/s10994-012-5285-8.pdf)

- **Hamming loss** counts errors label by label and satisfies the decomposition above. For a binary label, choose one if its conditional probability exceeds $1/2$ and zero if it falls below $1/2$. Either choice is optimal at a tie. The conditional marginal suffices.
- **Subset zero–one loss** counts the prediction as correct only if every label is correct. An optimal decision is a mode of the joint distribution. Combining the individual marginal modes can yield a different label vector.

Inspect the loss and the feasible set before investing in a joint probabilistic model.

### 2.3 Choose the scope of prediction separately from the scope of optimization

Coupled feasibility requires coordination in the final decision. If expected loss remains additive, separate predictors can estimate local costs, benefits, or relevant marginal quantities. A common solver can then choose the actions.

Determine which dependence information each downstream calculation requires.

- Does the task use the probability that several events occur together?
- Does a constraint or loss contain interactions among unknowns, a maximum, a threshold, or another nonlinear combination?
- Does tail risk depend on several objects taking extreme values in the same scenario?
- Must the system describe which values the parts of a complete trajectory, scene, or structure take together?

An interaction term, covariance, compound-event probability, or other sufficient quantity may answer the question directly. Let the downstream operation determine how much of the joint distribution to represent. [Chapter I](targets.md) explains what these learning targets mean. [Section 10](properties.md#10-preserve-the-statistical-dependence-required-by-downstream-calculations) considers how to preserve dependence across objects.

### 2.4 Preserve relevant differences when sharing a model

A model can learn common patterns across objects, time series, relation types, or tasks. Specify which differences in identity, attributes, environment, and task conditions affect the output.

A *multi-output* problem requires several quantities for one instance. *Multitask learning* trains a model on several objectives or tasks. Both allow model sharing. Deployment requirements determine whether the system produces the outputs separately or together.

Compare separate models, shared input representations, a shared backbone with specialized components, sharing within groups, and a common model with object-specific adjustments. Relevant evidence includes the volume of data per group, the extent of reusable patterns, errors concentrated in particular groups, the information available for new objects, and the need to update components independently.

Tasks can help or interfere with one another during training. Grouping tasks into shared networks makes the extent of sharing a design variable. Check quality on each task, the full computational cost, and the distinctions the shared model must preserve. [Standley et al. (2020)](https://proceedings.mlr.press/v119/standley20a.html)

Document parameter sharing and joint distributions separately. Sharing pools evidence for learning. A joint distribution specifies how multiple outputs can vary together.

### 2.5 Choose among itemwise, groupwise, and global processing

| Current conditions | Arrangements to compare first | What to check |
|---|---|---|
| The current input suffices, and quality and feasibility can be evaluated per item | Itemwise prediction or decision | Whether more context supplies useful information or sharing parameters improves estimation |
| Dependence is concentrated within small, stable groups | Groups, windows, or local neighborhoods | Effects that cross boundaries, availability of group members, and grouping cost |
| Useful information occurs at several scales or levels | Local processing with higher-level aggregation and feedback | What aggregation preserves, how levels coordinate, and whether information is counted twice |
| Local predictions work, but decisions share explicit constraints | Local learning followed by joint optimization | Whether intermediate predictions suffice and the global objective and constraints are accurate |
| The complete output exhibits important patterns of joint variation | Joint representations, joint scenarios, or structured prediction | Which supervision reveals those patterns, how large the output is, and how it will be used |
| Dependence is broad and exhaustive interaction is expensive | Decomposition with coordination, or a small amount of global information | Whether omitted relationships change decisions and how much the approximation costs in quality |

Choose a scope that preserves the necessary relationships and can be supported at delivery time. When a larger scope helps, identify whether the gain comes from better information, greater coordination, or a fuller account of joint uncertainty.

## 3. Establish where relationships come from and how they may be used

**Which relationships can the system treat as given, and which require inference, further evidence, or an explicit account of uncertainty? What will be available at prediction time, and how should the inputs, predictions, and final decision use it?**

### 3.1 Distinguish known relationships from those that require inference

[Chapter I, Section 2.6](targets.md#26-assign-responsibility-for-structure-constraints-and-known-computation) distinguishes relationships that are already known from those the model must infer. A representation that admits only valid states, a restriction applied during construction, a deterministic calculation, or an explicit check can enforce a known relationship. Inference requires inputs, outputs, and learning targets that retain evidence about the relationship. The choice also depends on where the evidence comes from and what use it supports.

Relationships may come from the task definition, object identities and recorded connections, physical or business rules, human annotations, statistical learning, or suggestions from a model, including a large language model or an agent. Specify what each source establishes.

A well-defined equality or feasibility condition can be enforced directly. For approximate regularities, measured connections subject to error, or inferred associations, consider soft weights, relation features, or alternative candidate structures. Stronger constraints can be imposed once the evidence warrants them.

### 3.2 Record the participants, direction, type, and timing of a relationship

A relation record should answer the questions that affect its use.

- Which objects does the relation connect, and how reliable is the mapping between identities?
- Is the relation directed? Does the direction represent temporal order, influence, membership, or something else?
- Can the same pair have several relations? Does a relation have attributes or a strength?
- When does the relation hold? Can it be observed at decision time? Which results must change after an update?
- Is the relation pairwise, or does it encode a condition on several objects together?
- Does an absent record mean that the relation is absent, unobserved, or still undetermined?

The same stored edge can have several interpretations. Specify whether it provides information, defines statistical dependence, expresses a feasibility condition, or organizes computation. Each use has its own evidentiary and verification requirements.

### 3.3 Match the use of a relationship to its uncertainty

| Available evidence | Uses to compare | Main trade-off |
|---|---|---|
| The definition and its domain of validity are established | A representation that admits only valid states, fixed connectivity, an equality, a hard constraint, or a deterministic calculation | Enforces the property directly. Its definition and scope must be maintained. |
| Connections are reliably observed, but their attributes are noisy | Retain the connections, learn their strengths or effects, and include measurement conditions | Uses known topology while allowing for uncertainty in attributes. |
| Only some connections are recorded | Use known relations and retain an unknown state, or infer missing relations | Can improve coverage. Unobserved and known-absent relations must remain distinguishable. |
| The relation varies with input or time | Construct the graph dynamically, condition interactions on the input, update state, or retain alternative structures | Adapts to current conditions, with additional computation and requirements for stable, timely updates. |
| A model proposes most relations | Use proposals as features, soft links, search candidates, or conditions requiring verification | Reuses the model's capabilities. Downstream errors and independent evidence determine how strongly a proposal can constrain a decision. |

For learned relations, examine both their claimed meaning and their use in the task. Predictive benefit can justify a link used for information exchange. A link used as a statement of fact, a condition for action, or a causal explanation requires independent support for that interpretation.

### 3.4 Establish whether a relationship is available in deployment

Some relationships become visible only in a complete record, a retrospective aggregate, a manual annotation, or the output of an expensive calculation. Deployment requires a way to acquire each relation, a time when it becomes available, and an acceptable cost. During training, a relation can instead contribute through a teacher, auxiliary supervision, or privileged information under the conditions set out in [Chapter I](targets.md).

The same check applies to other nodes in a graph, later records in a window, correspondences between views, and shared state. For a new object, specify which attributes, neighbors, history, and relation labels are available before its first prediction.

When deployment provides no direct access to a critical relation, compare methods that use only known connections, infer the relation, actively acquire information, or preserve uncertainty in the output. The project's requirements determine whether additional observations are permissible.

### 3.5 Choose how to organize the inputs, predictions, and final decision

Use the distinctions in [§2](#2-determine-which-stages-require-joint-processing) to identify the part of the design that needs to change.

- **Input context.** Which objects supply information for a prediction? Specify how the model can identify them and use their timing, positions, group membership, or connections. Fixed features, a variable number of observations, a state carried forward, or explicit links can provide context for predictions that are still made separately for each object.
- **Predicted outputs.** A complete prediction may be one object's result, several outputs aligned to particular objects, an unordered set, a complete sequence, results at several levels of a hierarchy, or a joint scenario. Choose the output structure that preserves the distinctions and correspondences required for delivery. The input may have a different structure.
- **Final decision.** Determine which predictions must be evaluated, combined, matched, optimized, or reconciled together. Local predictors can supply costs, parameters, or scores to a solver that enforces a common constraint.

The decision may concern one input component, one type of output, or one joint decision. Choose its organization and specify how it connects to the rest of the system. Serial, parallel, or iterative computation can then be chosen according to which intermediate results each step needs and what it costs to obtain them.

If only the scope of parameter or representation sharing is in question, use [§2.4](#24-preserve-relevant-differences-when-sharing-a-model). If the predictions already supply everything a joint solver needs, go directly to [constraints in §11](properties.md#11-enforce-constraints-on-the-complete-result) or [coordination in §12](properties.md#12-decompose-computation-and-execution-around-the-necessary-relationships). The choices in §§4–8 become relevant when the design must change how information is represented or how outputs correspond to objects.

### 3.6 Derive representation requirements from the distinctions and operations the task needs

Separate what the task **requires the representation to preserve** from relationships that **might improve prediction**. A required distinction can rule out a representation. A proposed benefit gives a reason to compare alternatives and identifies what evidence to seek.

1. **Identify which cases the representation keeps distinguishable.** Check identity, count, order, elapsed time, membership, connections, position, and scale where they matter to the task. If different outcomes are possible for the same observable input, account for that uncertainty. A representation needs to distinguish cases for which the task requires a distinction and the available information supports one.
2. **Specify the downstream operation.** Will the system count or accumulate values, retrieve a particular past observation, compare members, pass information along a connection, aggregate by membership, compute relative positions, or verify that a complete decision is feasible? Each operation places a concrete requirement on what remains accessible.
3. **Check what remains accessible after compression.** If a summary merges cases that the task must distinguish, determine whether another input preserves the difference. If the distinction would otherwise be lost, retain finer observations, change the summary, or revise what the next component receives.

When fixed fields, reliable summaries, or known calculations support the required operations, consider processing items separately or using those features directly in a model. If a prediction must retrieve particular members according to the current input, resolve fine differences in order, use several types of connection, or produce a complete structure, compare representations that preserve access to those members and their interactions. Both approaches can merit comparison. An existing structural model that has proved reliable for this use, a suitable pretrained capability, or an explicit structural requirement may already favor one of them. Weigh the expected task benefit, the capabilities already available, and the cost of the complete design.

### 3.7 Identify candidate representations from the relationships the task uses

Several rows may apply to the same task. For each, specify the objects involved and whether the relationship matters to the input, the prediction, or the final decision.

| Information the task needs | Candidate representations or computations | What determines the choice |
|---|---|---|
| Explicit fields, fixed correspondences, or reliable summaries already express the required information | Itemwise processing or a model using relation features or aggregate features | Which distinctions survive summarization, and do they suffice for the subsequent operation? Where this is uncertain, compare with a representation that retains more structure. See [§2.5](#25-choose-among-itemwise-groupwise-and-global-processing) and the relevant section below. |
| Order, elapsed time, evolving state, or correspondence across steps | A sequence, a recurrent state, a history window, or a set or relational structure with time attributes | Which ordering matters, when are observations available, and must the system retrieve particular past observations or update a state as they arrive? See [§4](structures.md#4-sequences-and-time). |
| Group composition, cardinality, relationships among members, or an unordered output | A set or multiset, itemwise encoding followed by aggregation, or explicit interactions among members | What do identity, duplicates, and counts mean? Can the enumeration change without changing the underlying problem, and would an aggregate retain enough information? See [§5](structures.md#5-sets-and-multisets). |
| Containment, membership, part–whole relationships, correspondence across levels, or a known aggregation rule | A hierarchy, a membership mapping, or representations and reconciliation across levels. A directed acyclic graph or a more general relational structure can express multiple membership. | What does each level represent and which objects does it cover? Where do groups overlap, how are their values combined, and which levels require outputs in their own right? See [§6](structures.md#6-hierarchies-and-multiple-levels-of-aggregation). |
| Connections between particular objects, their directions or types, or a relation involving several objects together | Relation features, a graph, a hypergraph, a factor graph, or computation along recorded relations | Does the identity of a neighbor affect the result? Are the connections reliably available, and how far must information travel? See [§7](structures.md#7-graphs-hypergraphs-and-relational-structures). |
| Coordinates, distance, orientation, local neighborhoods, boundaries, or a continuous field | A grid, point set, mesh, geometric graph, coordinate-conditioned field, or operator mapping one field to another | Establish the meaning of coordinates and connectivity, the sampling rule, the required output resolution, and what conversion would discard. See [§8](structures.md#8-grids-geometry-and-continuous-fields). |

Timestamps, coordinates, or a relation table in the source data suggest candidates. How those values enter the required computation determines which candidates are useful. Compare what each preserves, how the system would use it, and what must be delivered. Required invariance, equivariance, or other transformation properties impose further conditions ([§9](properties.md#9-specify-which-transformations-should-preserve-or-change-the-result)). Joint variation and shared constraints lead to separate choices in [§10](properties.md#10-preserve-the-statistical-dependence-required-by-downstream-calculations) and [§11](properties.md#11-enforce-constraints-on-the-complete-result).

### 3.8 Compare different ways to express the same relationship

The same information can be encoded in several ways. Even with the representation fixed, the computation can vary. Compare alternatives by asking which operations each makes possible for the current task.

| Alternatives | Conditions that affect the choice | Evidence to examine |
|---|---|---|
| Historical features, a sequence, a set with timestamps, or a temporal graph | Can the history be summarized? Do particular events, their order, or the gaps between them matter? Do the relevant connections follow one sequence? Must the system respond as observations arrive? | Compare which past observations each representation makes accessible, how it exposes their relationships, and the cost of incremental updates. Check that any time information needed downstream survives conversion. |
| Set summaries, interactions among members, or explicit connections | Does the decision use statistics of group composition, comparisons between specific members, or knowledge of which members are connected? | Prefer a reusable summary when it retains the required information and reduces end-to-end cost. When the distinction depends on a particular pairing or connection, retain access to the relevant members and a way to compute their interaction. |
| A tree, membership matrix, directed acyclic graph, or general graph | Are groups strictly nested? Can an object have several parents or belong to overlapping groups? Is the aggregation mapping known? Are there other cross-level relations? | Compute known aggregates directly and represent additional connections according to the information they supply. Check that the representation preserves each relation's meaning and compare the costs of maintaining and using it. |
| A regular grid, irregular point set, mesh, or geometric graph | Are observations regularly spaced? Is connectivity known reliably? What does resampling discard? Must a neighborhood cover a fixed physical range? | Compare the benefit of reusing computation on a regular grid with conversion error, the sampling weights required, the meaning of the resulting neighborhoods, and cost at the target scale. |

When several predictions must satisfy a common rule, compare incorporating the structure in learning, supplying local predictions as parameters to a joint solver, and combining the two. Identify whether the relationship supplies predictive information, defines a condition on the final result, or serves both purposes. Compare the reliability and cost of the mechanisms for each purpose.

To test whether ordering matters, distinguish changing the enumeration from changing the problem. Reordering complete records together with their identities, timestamps, and links describes the same instance if all correspondences are preserved. Check the appropriate output behavior under that reordering, including the corresponding permutation for object-aligned outputs. Changing the actual temporal order or assigning a value to a different object describes a different instance. Use the task and its evidence to determine what should happen to its prediction. Comparing models with and without a relationship can estimate its incremental value, provided the comparison also considers whether the model can use the information it receives.

### 3.9 Specify how several relationships fit together

Treat different encodings of one relationship as alternatives initially. If several relationships matter, specify the role of each, whether they concern the same objects or different groups of objects. One representation may support them all, or separate components may be appropriate. Combining encodings is worth comparing when they provide complementary information or a computational advantage that justifies the added cost.

Order within an object, membership or connections between objects, membership across hierarchical levels, and constraints that couple outputs can enter at different stages. For each component, state which relationship it handles and which computation it performs. The inputs, predicted outputs, and final decision can have different structures. Specify the following at each interface.

- How object identities, positions, times, and membership correspondences pass to the next stage.
- What survives aggregation or compression and whether the next stage can recover each required distinction.
- How component outputs align when counts vary or some members or values are missing.
- Where the system uses cross-object dependence and where it enforces constraints on the complete result.
- Which conversions, updates, and coordination steps must run for each instance and whether they fit the deadline.

Existing components can be reused when their interfaces supply what the subsequent decision needs. If conversion loses an important relationship, revise the compression, add a connection, or process a wider group of objects together. [§12](properties.md#12-decompose-computation-and-execution-around-the-necessary-relationships) develops the choices for decomposition and execution.

### 3.10 Select an approach on the basis of feasibility and expected benefit

Establish which candidates are feasible before ranking them by expected performance and cost.

1. **Representation.** Can the design express the objects, outputs, and equivalences the task requires? Does it retain the distinctions needed for the downstream operations?
2. **Evidence and availability.** Will the necessary relationships, attributes, and context be available by the time they are used? What evidence supports inferred relationships, and how would errors propagate?
3. **The complete decision.** Do the outputs support the required probability calculations, combination, execution, and shared constraints? Identify the component responsible for each requirement.
4. **Existing capabilities and additional work.** Which features, models, rules, or solvers can the project reuse? What still has to be learned or acquired?
5. **End-to-end cost at the target scale.** Can the system acquire and link information, convert representations, predict, coordinate, update, and verify results within the budget at the intended scale?

If a missing prerequisite can be met, record when, at what cost, and how meeting it would change the design. A necessary condition that is unattainable within the project's scope rules out the candidate. If the benefit remains uncertain, state the improvement expected and identify the comparison most likely to distinguish the candidate from its strongest alternative.

Look for evidence that the relationship is reliable, that it distinguishes cases the existing inputs leave ambiguous, and that using it improves the delivered result. A comparison may retain or remove a relation, shuffle connections, separate relation types, or change the range over which they are used. Specify what changes in both information and computation. If performance improves, distinguish the contribution of informative connections from that of extra fields, additional parameters, or a more effective solver.

The data audit establishes identity, timing, coverage, and the meaning of records. Validation design establishes how to compare alternatives credibly. Use those findings to choose which relationships to retain, over what scope, and how strongly to rely on them.

Record how each candidate represents relationships in its inputs, organizes its predictions, and combines them into a final result. State the expected benefit, cost, and finding that would change the choice. Use the relevant sections below to resolve outstanding differences in methods, conditions, or costs, then identify the preferred design and its principal alternative. A decision about one component can end here when the evidence already settles it.
