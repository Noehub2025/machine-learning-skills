# Time, sets, hierarchies, graphs and geometry

Chapter III · [§§1–3](joint.md) · §§4–8 · [§§9–15](properties.md)

## 4. Sequences and time

**Which aspects of order, elapsed time, and history affect the output? How far must the system look, and what information about the future may it use for the current decision?**

### 4.1 Distinguish meaningful order from storage order

Sequence order can represent the occurrence of events, positions in language, execution steps, a spatial scan, or an arbitrary serialization. Identify which changes of order change the meaning of the task.

Shuffling records that retain their correct timestamps can preserve the same history. Exchanging the occurrence times of the events can change the required result. When array positions encode order, verify that their meaning agrees with the task. A set or graph may also represent the records if timestamps, directed edges, or other relations preserve the relevant ordering.

Elapsed time, duration, absolute time, and relative position can each affect the result independently. Retain the quantities the task uses. A record index alone cannot encode irregular elapsed time.

### 4.2 Choose how to retain and access history

| Arrangement | When to consider it | Benefit | Costs and conditions |
|---|---|---|---|
| **Fixed window or historical features** | Recent observations or a few summaries capture most dependencies | Explicit inputs work with conventional models or local networks | Check information lost beyond the window or during summarization. |
| **Recurrent state or state-space representation** | Observations arrive continuously and the relevant history can be compressed into a state | Streaming updates with little repeated work | State capacity, forgetting, initialization, resets, and missing observations affect quality. |
| **Direct access to a longer context** | The current input determines which distant details must be retrieved or compared | Retains fine distinctions and allows earlier information to be revisited | Input size, interactions, cache storage, and updates can be costly. |
| **Blocks, local and global context, or several scales** | Both local patterns and long-range information matter | Allocates computation across scales and reuses summaries | Block boundaries and summaries must preserve important details. |
| **Explicit state estimation followed by prediction** | A usable state and observation model exists, but part of the state is hidden | Separates measurement error, dynamics, and prediction | Requires defensible, identifiable state assumptions. Retain uncertainty about state when needed. |

Recurrent models, temporal convolutions, Transformers, state-space models, and hybrids provide different ways to read or compress history. Transformers use attention to let sequence positions interact. Mamba makes state updates depend on the input. Identify what the system must retrieve and whether it must process a stream before specifying the network architecture. [Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762) and [Gu and Dao (2024)](https://arxiv.org/abs/2312.00752)

When a few statistics with stable meanings capture the effect of history, first compare them as inputs to conventional models. Richer sequence representations deserve comparison when the task depends on fine ordering or explicit correspondences across long intervals.

### 4.3 Choose an output structure that reflects dependencies

| Output arrangement | When it applies | Benefits and costs |
|---|---|---|
| **Separate predictions by position or horizon** | Shared inputs suffice and each output can be evaluated against its own objective | Supports parallel computation and independent maintenance. Joint feasibility and joint uncertainty need separate treatment. |
| **Direct prediction of multiple positions or future time points** | Several targets share context and the output horizon is well defined | Reuses the encoder and shared information. Output size and variation in quality by position require attention. |
| **Chained or autoregressive outputs** | Earlier outputs constrain later ones, or the length varies | Represents conditional relationships explicitly. The order, serial latency, and earlier errors affect later predictions. |
| **Global structural scoring and inference** | Explicit local or global compatibility relationships connect labels or steps | Allows complete structures to compete. Requires a suitable score and inference procedure. |
| **Blockwise or hierarchical prediction followed by coordination** | Local predictions are accessible, but the full problem is large | Reduces the size of each prediction problem. The system must retain information across blocks and allow corrections. |

A conditional random field models dependencies among labels given the observations and can score a sequence of labels jointly. Specify which dependencies enter the model and whether its structure permits efficient inference. [Chapter II](candidates.md) covers the choice of inference procedure at run time. [Lafferty et al. (2001)](https://web.cs.ucla.edu/~yzsun/classes/2014Spring_CS7280/Papers/Probabilistic_Models/crf_sequence.pdf)

A direct multistep vector can use common inputs for several targets. If the task also requires how future outcomes vary together, specify a joint probabilistic representation or a way to generate complete scenarios, as discussed in [Section 10](properties.md#10-preserve-the-statistical-dependence-required-by-downstream-calculations).

### 4.4 Preserve elapsed time and observation status in irregular records

Observations may be irregularly spaced, several events may share a timestamp, and variables may arrive asynchronously. Compare these options.

- Retain timestamps, elapsed times, observation masks, and the last observation time.
- Resample to a common time grid with explicit rules for interpolation, aggregation, and missingness.
- Use an event sequence or a graph with temporal relations, retaining event types and occurrence times.
- Model a continuously evolving state or use a point process for discrete event occurrences.

A neural controlled differential equation uses a continuous path to drive a hidden state and can work with irregular, partially observed time series. The Neural Hawkes Process uses continuous-time dynamics to model the occurrence of events of different types. The two methods have different output targets and observation assumptions. [Kidger et al. (2020)](https://proceedings.neurips.cc/paper/2020/hash/4a5876b450b45371f6cfe5047ac8cd45-Abstract.html) and [Mei and Eisner (2017)](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6463c88460bd63bbe256e495c63aa40b-Abstract.html)

Compare gridding and aggregation when the output concerns a fixed interval and precise within-interval timing has little effect. To estimate a continuous state, retain values, measurement times, and observation status, then compare state updates with continuous-path methods. To predict an event's type, occurrence time, count, or waiting time, consider an event representation and a point process. An observed interval containing no events and an interval with no observation require distinct states.

Resampling aligns observations but can discard rapid changes, event counts, and ordering. Working with the original events preserves more of this information at the cost of variable-length inputs and asynchronous interactions.

Identical timestamps may reflect genuine simultaneity or limited recording precision. Use the available timing information to decide whether to treat events at the same time as a set, counts, or known ordered steps. Preserve any unresolved ordering ambiguity.

### 4.5 Determine which context is available at decision time

A fully observed input sequence can provide context from both directions when the task permits it. Real-time prediction and decision making can use only information available at the relevant instant.

Distinguish the following.

- Observations that have occurred and reached the system.
- Future conditions genuinely known before the system must answer.
- Future variables that the model must predict.
- Earlier outputs available as ground truth during training but generated by the system in deployment.
- Decisions that may be revised after new observations arrive.

For an unknown future variable, the system can rely on history alone, predict the variable separately and pass it on, predict related quantities jointly, or solve under specified scenarios. The choice depends on its influence on the final result, the independent evidence available for forecasting it, and whether a single point estimate suffices. An additional forecast can supply valuable context but incurs error and computational cost. Retain a distribution or scenarios when the decision is sensitive to that uncertainty. For inputs supplied by a user's plan or an explicit assumption, return the conditioning information with the result.

Interpolation, smoothing, and sequence completion also depend on the time at which an answer is required. For online use, identify which observations must already have arrived to construct the current input, then choose a procedure that can run in time.

If training uses observed earlier outcomes but deployment uses the model's own predictions, check for shifts in the input distribution and accumulating errors. Compare direct multistep prediction, retaining several paths, updating state more frequently, or training under representative conditions of use. [Chapter I](targets.md) discusses the evidence these learning strategies require.

Current decisions must use the information available at the time. A plan can specify responses to different future scenarios, with each contingent choice executed only once the relevant observation arrives.

### 4.6 Choose among whole-sequence, rolling-horizon, and closed-loop decisions

[Chapter I, Section 3.4](targets.md#34-choose-a-deterministic-action-a-distribution-or-a-sequence) distinguishes an action from a distribution or a sequence of actions. The time at which further observations become available determines when a sequence can be revised. A whole-sequence formulation accommodates objectives and constraints spanning several steps. Stepwise decisions can use newly arrived information. A rolling horizon coordinates choices within a finite period and allows the system to recompute them as the state changes.

Check when the first executable decision must be ready, how far ahead relevant conditions can be predicted, how much recomputation is affordable, and how executed actions change the remaining feasible set. A limited horizon may exclude an important terminal condition or a dependency across periods.

When several participants execute actions, specify which states they can share, whether they can decide synchronously, and when messages arrive, as discussed in [Section 12](properties.md#12-decompose-computation-and-execution-around-the-necessary-relationships). [Chapter I](targets.md) covers the evidence needed to establish the consequences of an action.

### 4.7 Use the location of errors to revise the sequence design

If the model repeatedly loses long-range dependencies, compare longer context, direct retrieval of earlier details, and a better state representation. If errors concentrate in short-term details, examine local precision and sampling resolution. If errors accumulate with the forecast horizon, compare direct, chained, and rolling predictions, or retain several scenarios.

If predictions follow an incidental listing order, trace how the representation encodes the true order. If the complete output cannot be executed, add structural evaluation or joint coordination. If serial output accounts for most of the latency, compare parallel or blockwise generation followed by coordination.

## 5. Sets and multisets

**Which objects can exchange positions in a listing? What do counts and repetitions mean, and which correspondences must the inputs and outputs preserve?**

### 5.1 Define the effect of input permutations on the output

If reordering a fixed collection of objects should leave a group-level result unchanged, require *permutation invariance*. If there is one output per input object and its identity must be preserved, reordering the inputs should reorder the outputs accordingly. This property is *permutation equivariance*.

A system can require both. It might compute a representation for each object that follows the object under permutation, then aggregate the representations into a group-level conclusion. Alternatively, each object can use context from the whole group while retaining its own output.

Object identities, attributes, times, and positions may still inform the decision. Changing one of these properties changes the input content. Relisting the same objects at different array positions preserves that content.

### 5.2 Choose a set representation according to the information required

| Method | When to consider it | Benefits and costs |
|---|---|---|
| **Prespecified statistics followed by a conventional model** | Counts, distribution summaries, or known aggregates capture the important information | Cost and meaning are easy to inspect. Check whether the summaries erase combinations or local differences. |
| **Itemwise encoding with symmetric aggregation** | A shared encoder and group summary can express the members' contributions | Handles variable cardinality and can respect input order symmetry. Summary capacity and the interactions it can express affect quality. |
| **Within-set interactions followed by pooling or itemwise outputs** | Relative relationships, competition, contrasts, or combinations matter | Uses information across members directly. The interaction cost can be high for large sets. |
| **Grouping, inducing points, or local and global summaries** | Sets are large and the main relationships have exploitable structure | Reduces the need for exhaustive interaction. Evaluate losses from grouping, summarization, and approximation. |
| **An explicit relational structure over the set** | Some connections have stable meanings and can narrow the scope of interaction | Exploits locality or relation types. Connections must be maintained and effects across groups accounted for. |

Deep Sets studies set functions based on symmetric aggregation. The Set Transformer uses attention for interactions among members and examines ways to reduce their cost. The choice depends on whether the task needs itemwise contributions, interactions among members, or an explicit relational structure. [Zaheer et al. (2017)](https://proceedings.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html) and [Lee et al. (2019)](https://proceedings.mlr.press/v97/lee19d.html)

Check permutation properties and information capacity separately. For continuous representations that aggregate by summation, the dimension of the latent space limits which set functions they can represent. Assess the set sizes and distinctions a fixed-dimensional summary must handle for the intended task. [Wagstaff et al. (2019)](https://proceedings.mlr.press/v97/wagstaff19a.html)

### 5.3 Specify the meaning of counts, duplicates, weights, and empty sets

A sum retains accumulated contributions, a mean emphasizes normalized composition, and a maximum selects the strongest response. Determine which changes in cardinality, weights, multiplicities, or distribution shape should affect the answer.

A *multiset* allows repeated elements, and their multiplicity may be informative. If duplicates arose because the system loaded the same record more than once, resolve them using object and event identities. When they represent distinct real objects or repeated observations, preserve their actual contributions to the task.

A mean or normalized aggregate can be accompanied by the count, total weight, or extent of observation when needed. With a sum, check how the scale changes with the number of members. Define how the system represents and handles empty sets, missing members, and filtered members.

In a sampled set, the number of observed members may reflect sampling density. Distinguish the population size, the observed sample size, and the weight of each member. Choose an aggregation that supports conclusions about the intended population.

### 5.4 Match unordered outputs according to their meaning

Set matching resolves correspondences when outputs may be enumerated in any order. The bipartite matching loss in the Detection Transformer (DETR) is an example. [Chapter I, Section 2.1](targets.md#21-derive-the-distinctions-the-model-must-learn-from-the-delivery-criteria) defines which differences between reference answers matter to the task. Here the correspondence between predicted and reference members must be established during matching. [Carion et al. (2020)](https://arxiv.org/abs/2005.12872)

Before using matching for training or comparison, define each output object's identity and attributes, then specify which correspondences are valid interpretations. The matching cost must retain distinctions that matter for the task. If the task requires a complete one-to-one correspondence, perform matching over the entire output.

Specify the following details.

- How is the number of outputs determined? Do fixed slots impose a maximum?
- What happens to unmatched predictions and unmatched targets?
- How are duplicate predictions, empty slots, and legitimately repeated objects distinguished?
- Must the system preserve multiple equally valid matchings?
- Which component enforces other logical, geometric, or resource relationships among outputs?

Matching handles ambiguity due to output ordering. Evaluate class, location, count, and joint feasibility according to the delivery requirements. When the system must generate and search candidate sets, use the methods discussed in [Chapter II](candidates.md).

### 5.5 Resolve symmetry and identity according to the required output

If the available information makes several objects indistinguishable but the task requires exactly one, specify a further selection criterion or the alternatives the task accepts as equivalent.

A persistent identity with task-specific meaning, a genuine priority, or another informative attribute can distinguish the objects. The system may also return the set of equivalent solutions or randomize if the task permits it. In the latter case, establish whether the distribution of outcomes must respect the symmetry or whether individual executions must satisfy a particular consistency requirement.

An input row number introduces an ordering and thereby makes enumeration part of the selection rule. Use it only if the task accepts that rule. When identity has real meaning, preserve the correspondence from the data through the model inputs to the delivered result.

### 5.6 Distinguish reordering from changes in membership

Permuting a fixed set, adding a member, removing one, duplicating a record, and regrouping the members are different operations. Permutation properties govern the listing of a fixed collection. The task determines what should happen when membership changes.

An object's prediction may legitimately change with group composition when it uses group context. If independent requests must produce the same result regardless of how the system happens to batch them, restrict interactions across requests and check the scope of aggregation, normalization, and caching.

Consider set methods when enumeration order has no task meaning, cardinality varies, and member contributions or interactions carry information. The main costs arise from lossy summaries, exhaustive interactions, output matching, and adaptation to new set sizes. If information travels chiefly along stable relationships, compare graph or hierarchical representations as well.

## 6. Hierarchies and multiple levels of aggregation

**Which objects form a hierarchy or obey aggregation relationships? What information does each level require, and how can local results form a coherent whole?**

### 6.1 Establish the role of the hierarchy

| Type of hierarchy | What it represents | Design implications |
|---|---|---|
| **Class or concept hierarchy** | Inclusion, implication, parent and child classes, and possible multiple membership | Label representation, compatibility, information sharing, and scope of prediction |
| **Part–whole structure** | Which parts compose an object and how they connect | Local representation, composition, structural scoring, and completeness checks |
| **Aggregation and disaggregation** | How a total or another statistic is computed from bottom-level objects | Aggregation matrices, reconciliation, and joint representation of probabilities or samples |
| **Multiscale observations** | How observations at different resolutions or over different time intervals correspond | Context, retention of detail, interactions across scales, and reconstruction |
| **Hierarchical model sharing** | Which objects follow population-level patterns and which retain within-group differences | Group-specific models, partial pooling, hierarchical statistical models, and local adaptation |
| **Hierarchical computation or search** | How grouping can reduce comparisons and computation | Search order, pruning, and revisiting earlier choices, as discussed in [Chapter II](candidates.md) |

Class inclusion, addition of quantities, and parameter sharing have different meanings and conditions. Establish which relationship applies before assigning it to a tree or choosing the corresponding mechanism.

### 6.2 Choose bottom-up, top-down, or reconciled predictions according to information quality

For numerical aggregation, a system can predict at the bottom level and aggregate upward, forecast at the top and allocate downward, obtain separate forecasts at several levels and reconcile them, or represent several levels jointly.

Bottom-up forecasting enforces a known aggregation rule directly and retains bottom-level detail. Its quality depends on the number of objects, noise at the bottom level, and the availability of labels there. Top-down forecasting can use more stable aggregate information, provided its allocation rule reflects current composition and differences within groups. Reconciliation can exploit reliable predictors at different levels. It requires extra forecasts, estimates of how their errors relate, and computation to make the forecasts coherent.

Consider the following questions.

- At which level are observations and supervision most reliable?
- Which levels require separate outputs, and at which levels are errors most costly?
- Does information at a higher level help distinguish lower-level outcomes? Do local details improve the aggregate prediction?
- Which consequential differences disappear if aggregation occurs early?
- Which components need updating when group membership or aggregation rules change?

A joint representation can pass summaries upward and context downward, or retain direct links across levels. At each compression step, identify what is preserved and what later stages still need.

### 6.3 Represent trees, crossed groups, and multiple membership explicitly

An object can belong to several groups, a node can have several parents, and reporting categories can overlap. Preserve the full membership relation using a directed acyclic graph, a membership matrix, a relation table, or a factor structure. Then choose a learning and inference method that can use it.

For quantities to be summed, establish additivity, whether members are mutually exclusive and exhaustive, and what weights apply. When memberships overlap, specify how to remove duplicate contributions, account for intersections, or apply another defined aggregation. In a class hierarchy, a child may imply a parent. Separately establish whether the children are mutually exclusive and whether they exhaust the parent class.

When hierarchical definitions change over time, construct each output using the definitions and memberships valid at the time it describes. Comparisons across versions require a computable mapping and an account of the parts that cannot be compared directly.

For a class hierarchy, the system can predict the finest classes and derive parent results from known inclusion relations. This is appropriate when the fine level is informative and determines the meaning of the coarser result. Another option is to predict at several levels and reconcile under implication and mutual-exclusion constraints. This can exploit signals and supervision at different levels but must handle incompatibilities and errors spanning levels. If the child classes exhaust a parent, the parent's probability equals the probability of their union. If the children also exclude one another, their probabilities may be summed. If coverage is incomplete, retain the part of the parent that has no finer classification. [Chapter II](candidates.md) discusses using a hierarchy to reduce the number of comparisons in search.

For outputs at multiple temporal resolutions, specify the start and end of each interval, whether windows overlap, the units, and the aggregation function. Forecasts covering the same period at different resolutions can be reconciled using a known mapping. Forecasts with different origins or different periods of coverage must be interpreted under their respective conditions. Coarser intervals can reveal stable long-term patterns, but they yield fewer observed periods and erase short-lived detail. If the scales supply complementary information, compare separate forecasts followed by reconciliation. When the fine scale supplies enough information, aggregate directly. Temporal hierarchies provide one approach to reconciliation across nonoverlapping temporal aggregates. [Athanasopoulos et al. (2017)](https://kourentzes.com/forecasting/wp-content/uploads/2017/02/Athanasopoulos_2017_TemporalHierarchies.pdf)

### 6.4 Reconcile point forecasts under known aggregation rules

When every level is a linear aggregate of a bottom-level vector $b$, the complete vector satisfies $y=Sb$, where $S$ records known memberships and weights. Computing all levels from a bottom-level forecast enforces the relationship directly. A system may also reconcile forecasts from several levels by projecting them onto the set of coherent vectors.

Let $\hat y$ contain the base forecasts at all levels. For a full-column-rank $S$ and a positive-definite weight matrix $W$, weighted least-squares reconciliation gives

$$
\tilde y
= S\left(S^\top W^{-1}S\right)^{-1}S^\top W^{-1}\hat y.
$$

The formula projects $\hat y$ onto the column space of $S$ under the metric defined by $W^{-1}$. The choice of $W$ determines how adjustments are distributed. With $W=I$, the result is ordinary least-squares reconciliation. A diagonal $W$ with base forecast error variances on the diagonal gives variance-weighted reconciliation. Using the full base forecast error covariance gives minimum trace reconciliation (MinT). For unbiased base forecasts, MinT minimizes the sum of reconciled error variances within the class of linear unbiased reconciliation methods. In practice the covariance must be estimated. With many series, a full estimate may be unreliable, so shrinkage estimators and diagonal approximations are common choices. Compare bottom-up forecasts, simple reconciliation, and fuller covariance estimates in light of the available error data, the intended uses of each level, and the constraints. [Wickramasuriya et al. (2019)](https://robjhyndman.com/publications/mint/)

Coherent totals satisfy one requirement. Nonnegativity, bounds, integrality, fixed entries, and other restrictions must also appear in the representation or solver when the task requires them. Reconciliation alters the base forecasts. Evaluate the cost of those changes for the final task as well as the residual aggregation error.

### 6.5 Distinguish coherence of means, quantiles, and joint scenarios

If actual quantities satisfy deterministic linear aggregation and all levels condition on the same information, their conditional means obey the same aggregation rule. To obtain a quantile or prediction interval for an aggregate, apply the aggregation to a joint distribution and calculate the relevant quantile of the result.

For example, the sum of two independent standard normal variables has variance two. Its 95th percentile is about $1.645\sqrt{2}\approx 2.33$, while adding the two marginal 95th percentiles gives $3.29$. Direct addition overstates the upper quantile in this example and gives an overly wide interval if applied to both symmetric endpoints. Comonotonicity, in which the components move together in the same rank order, guarantees quantile additivity. Outside such conditions, the direction of the error depends on the joint distribution. [Embrechts et al. (2013)](https://www.sciencedirect.com/science/article/pii/S037842661300157X)

For a probabilistic forecast of the whole group, aggregate coherent bottom-level scenarios upward or reconcile the distribution of the complete vector. Keep members, times, and hierarchy levels aligned within each scenario.

Probabilistic reconciliation can enforce aggregation in every sample while changing marginal distributions, interval widths, and correlations. Assess structural coherence, probabilistic quality, and suitability for the final risk calculation separately. [Panagiotelis et al. (2023)](https://robjhyndman.com/publications/coherentprob/)

### 6.6 Recognize when a hierarchy offers an advantage

A hierarchy is worth considering when stable part–whole or aggregation relationships exist, the levels provide complementary information, or the outputs must agree across levels. The main costs are maintaining relationships, predicting at multiple levels, handling errors across levels, and reconciling forecasts.

If the benefit mainly comes from a few shared population patterns, a common model with local adjustments may suffice. If early aggregation discards important detail, delay compression or pass more information back down the hierarchy. When the hierarchy changes frequently or group memberships overlap extensively, compare a relation graph or an explicit aggregation map that can represent the structure currently in force.

## 7. Graphs, hypergraphs, and relational structures

**Which connections carry useful information or define a joint condition? How should the system compute along them, and how far must interactions reach?**

### 7.1 Define nodes, edges, relation types, and where the output belongs

A graph can encode known relationships, relationships to be inferred, or connections introduced for computation. Nodes may represent entities, events, variables, segments, or states. Edges may carry direction, type, time, attributes, and confidence.

Specify whether the output belongs to a node, an edge, the entire graph, a subgraph, or a different structure to be generated. The input and output graphs can differ. Preserve the correspondence between their objects and specify which input information each prediction may use.

A condition involving several objects simultaneously can be represented by a hyperedge, a factor node, or another relation with several arguments. When replacing it with pairwise connections, check that the original relation's identity, its members, and the condition itself remain recoverable. The computation must also be capable of using that information.

### 7.2 Choose a method according to what the relationships must do

| Method | When to consider it | Benefits and costs |
|---|---|---|
| **Relational features or neighborhood statistics with a conventional model** | Stable statistics capture the main relationships, or data and computation are limited | Reuses tree or linear models. The features need maintenance and may miss higher-order information. |
| **Message passing and graph neural networks** | Information travels chiefly along known or constructible edges | Shares local computation and accommodates graphs of varying sizes. Reach, aggregation capacity, and graph quality affect results. |
| **Graph attention or a graph Transformer** | The task needs context-dependent interactions, broad access, or structural and positional information | Combines local and global information, with costs for encoding structure, computing interactions, and handling different graph sizes. |
| **Inference over relations, factors, or structured scores** | Variable compatibility and joint scores can be expressed explicitly | Combines local evidence into a global judgment. Inference cost depends on the factors and graph structure. |
| **Graph representations with a deterministic solver** | Learning supplies unknown attributes or priorities and known rules define feasibility | Uses both learned information and established rules. The interface to the solver and its run-time costs need to be designed. |

The message passing neural network framework combines local message passing with a graph-level readout. GraphGPS combines positional or structural encodings, local message passing, and global attention. [Gilmer et al. (2017)](https://proceedings.mlr.press/v70/gilmer17a.html) and [Rampášek et al. (2022)](https://arxiv.org/abs/2205.12454)

When using attention, decide which objects each node can access and how edge types, distances, paths, and positions enter the computation. Restricting attention to neighbors limits scope and cost. Broader access can create more direct paths for information, provided the representation still distinguishes structures that matter for the task.

Choose a graph method according to how relationships inform the required output. When reliable aggregate features already express them, compare a less costly model first. Add capacity for interactions, local structure, or inference across objects when the prediction requires it.

### 7.3 Match propagation to the meaning of a connection

Connected objects may be similar, complementary, or opposed, or one may exert a particular influence on the other. The relation's meaning determines how information from neighbors should enter a prediction.

When nearby objects share a pattern, compare smoothing and aggregation. To preserve differences, direction, or competition, use relation types, edge directions and attributes, the node's own information, separate propagation by group, or learned interactions. For uncertain edges, retain weights or candidate connections, or limit how far their effects propagate.

Distinguish an unrecorded edge from an observed absence. When adding connections based on distance, similarity, rules, or learning, explain whether they represent task relationships or routes for information exchange. Identify the information and computational cost each new connection introduces.

If relationships are unknown but the task provides supervision, estimate the connectivity as part of the model. Compare fixed construction rules, weighted candidate links, and learned structure. Discrete structure learning for graph neural networks is one such approach. A link that improves prediction requires further evidence before it can be interpreted as a real-world relationship or used as grounds for action. [Franceschi et al. (2019)](https://proceedings.mlr.press/v97/franceschi19a.html)

### 7.4 Distinguish reach, information bottlenecks, and structural expressiveness

Recorded connections become useful only if the model provides an information path and sufficient representational capacity. The graph and the computational scheme together determine what a node can access after a given number of propagation rounds.

If important information lies far away, compare more propagation rounds, global nodes, aggregation across levels, different computational edges, or more direct interactions. For each option, assess the information gained, the extra computation, and the effect of irrelevant signals.

Long-range signals can encounter a bottleneck when many paths feed into a limited state. Repeated mixing can also weaken distinctions that must remain visible. Examine the distance relevant to the observed failure, the connectivity along those paths, and the state capacity to decide which change addresses the cause most directly. [Alon and Yahav (2021)](https://arxiv.org/abs/2006.05205)

Structural expressiveness is a separate question. Under the neighborhood-aggregation assumptions studied by Xu and colleagues, message passing is at most as discriminating as the one-dimensional Weisfeiler–Lehman (1-WL) graph isomorphism test with the same initial node labels. The authors give an architecture that attains this bound under their assumptions. Graphs that 1-WL cannot distinguish, including certain pairs of regular graphs, receive identical graph representations in this model class. Tasks that depend on such distinctions require structural encodings, higher-order relations, or other distinguishing information. Check the following properties separately. Does the model respect node relabeling? Can it distinguish the structures that matter? Does it learn useful patterns from the available data? [Xu et al. (2019)](https://arxiv.org/abs/1810.00826)

### 7.5 Preserve the correspondence among identities, positions, and updated relations

A node number can be a storage label or a reference to an identity with substantive meaning. Renumbering requires consistent changes to node attributes, edge indices, and the output correspondence. If the model uses identity embeddings or positional encodings, specify which stable information they provide and how a new object can obtain it.

Structural position encodings can depend on a direction, sign convention, or choice of basis. If the task requires a given property under node relabeling, check the full computation from encoding through aggregation to output. [Section 9](properties.md#9-specify-which-transformations-should-preserve-or-change-the-result) considers the choice of symmetry.

For dynamic relations, use the graph that is valid at decision time. Edge updates and the addition or removal of nodes may affect neighbors and cached results. Record how far updates must propagate and how much delay is acceptable. If the target is connectivity itself, identify which edges enter as observations and which remain to be predicted.

### 7.6 Expand graph computation according to the observed limitation

If actual relationships are missing, improve record linkage or retain uncertainty about the structure. If a required connection exists but relevant information cannot reach the output, change propagation or context. If information arrives but the model cannot distinguish critical structures, change the representation, the order of the relations, or the computation. If local predictions are useful but the complete output violates a condition, add structured inference or deterministic coordination.

Graph size, density, relation types, and update frequency jointly determine cost. Compare global interaction, additional edges, and extra propagation rounds against the current limitation. Retain evidence of the benefit attributable to each increase.

## 8. Grids, geometry, and continuous fields

**Which properties of space, coordinates, and sampling have meaning for the task, and which depend on the representation? How should the computation preserve local and global relationships?**

### 8.1 Choose a spatial representation that fits observations and outputs

| Representation | When to consider it | Benefits and costs |
|---|---|---|
| **Regular grid or raster** | Local neighborhoods are regular and observations and outputs share a resolution | Supports shared local computation. Sparse domains, resolution, and boundaries affect efficiency and accuracy. |
| **Point set with point attributes** | Measurements are irregularly located and retaining the original samples matters | Avoids committing to a dense grid. Sampling density, neighborhood definition, and geometry require explicit treatment. |
| **Mesh, graph, or cell structure** | Available connections, boundaries, or local elements carry geometric meaning | Preserves topology and supports local computation. The structure's quality and any changes need monitoring. |
| **Objects and geometric relationships** | The task concerns objects, poses, contacts, or relative positions | Compresses raw signals while retaining relations. Object proposals, matching, and geometry estimation can lose information. |
| **Coordinate-conditioned implicit field** | Continuous output values are needed at varying query locations | Separates the representation from the query positions. Fine detail, the number of queries, and boundary representation affect cost. |
| **Function-to-function operator** | Both input and output are fields, and the mapping must work across discretizations | Reuses the mapping across sampling schemes. Discretization error, resolution, and the domain of validity must be addressed. |

These representations can be combined. Establish which coordinates, connections, and scales the records supply, then decide where local grid computation suffices and where object-level or global relationships are needed.

### 8.2 Choose computation according to locality and global influence

Stable local patterns can support convolutions, neighborhood features, or local message passing. Correspondence across regions may require multiscale context, attention, global state, or more extensive interactions. If an output depends on boundary conditions for the whole domain, global conditions, or long-range coupling, those inputs must be able to reach the relevant locations.

Locality is an assumption about how far an observation's influence extends. When changing windows, neighborhoods, or scales, examine whether errors concentrate at boundaries, involve long-range effects, or distort large structures. Compare increasing effective reach with improving the precision of local computation.

The detailed network design depends on the modeling method. Specify the adjacency, relative positions, global conditions, and output correspondences the chosen method must handle.

### 8.3 Specify coordinates, units, directions, and boundary conditions

Absolute position, relative distance, orientation, scale, and external references can carry different information. Record the coordinate system, units, reference directions, boundary conditions, and the quantities that must transform together under a change of coordinates.

If the deliverable depends only on intrinsic geometry, compare relative representations or equivariant computation. Retain external directions, locations, or scales when they affect the result. For vectors, positions, and other geometric outputs, specify how the output should transform.

E(n) Equivariant Graph Neural Networks (EGNNs) provide one way to construct equivariant computations under rotations, translations, reflections, and node permutations. Establish which transformations the task admits and how the inputs, external conditions, and outputs transform under each. [Satorras et al. (2021)](https://proceedings.mlr.press/v139/satorras21a.html)

### 8.4 Preserve the meaning of sampling density, resolution, and scale

Adding sample points, changing grid resolution, or remeshing can give a different view of the same object or reveal information absent from the original observations. Specify how the ideal outputs should correspond across representations and what the additional information should improve.

Aggregation and numerical approximation may need weights for area, volume, elapsed time, or another measure. A plain sum changes scale when the same content is sampled more densely. For an integral or a density, choose a computation consistent with the quantity's meaning.

Sampling also changes the meaning of a neighborhood. A fixed number of nearest neighbors controls computational cost but covers a different physical extent as density changes. A fixed physical radius preserves an interaction range while allowing neighbor count and cost to vary. Choose according to whether the task defines the relation by distance, count, or connectivity.

A neural operator represents a mapping between function spaces and allows the same model parameters to be used across discretizations. Assess parameter reuse, discretization error, the detail required, and actual predictive quality at the target resolution separately. [Kovachki et al. (2023)](https://www.jmlr.org/papers/v24/21-1524.html)

### 8.5 Establish correspondence across views and modalities

Observations can share an object identity, time, location, or local content. Correspondences may be partial. Before processing views together, establish whether observations are synchronized, whether they cover the same domain, whether their units and coordinates can be converted, and how reliable the correspondence is.

Options include deterministic alignment before fusion, interactions between views that each retain their own structure, and explicit learning of a correspondence or matching. Reliable alignment reduces what the system must learn. Partial alignment allows greater flexibility but adds search, uncertainty, and computation.

Modalities available only during training can serve as teacher inputs or auxiliary supervision under the conditions in [Chapter I](targets.md). Missing or delayed modalities in deployment affect which inputs and state are available at decision time. A joint model must represent the combination of observations the system actually has.

### 8.6 Use the error pattern to revise the representation, scope, or required property

If positions or units fail to correspond, correct input alignment and conversions. If rasterization or aggregation erases detail, change the sampling, representation, or granularity. If local predictions are accurate but the overall structure is distorted, increase the effective reach of information or supply the relevant global conditions. If changing coordinates produces a change that the task forbids, revisit the required symmetry and how the computation enforces it.

The choice of spatial structure depends jointly on representation error, available supervision, global information, and computational cost. Geometric and physical relationships can supply additional evidence. Sections 9 and 11 examine where these relationships hold and what constraints they can justify.
