# How to obtain candidate answers

Chapter II · §§1–6 · [§§7–10](solve.md) · [§§11–14](coverage.md)

**How can a system obtain possible answers, verify and select them, and refine them as needed? Its design must fit the task's requirements, the available information, and the complete budget for inference.**

A learning target can support many ways of obtaining an answer. A system might choose from a fixed set, search the current input or an updatable collection, construct a result under explicit rules, or use a model to propose candidates for search and refinement. The choice determines which answers the system can represent, which it can find within a deadline, where it can make mistakes, and what each delivered answer costs.

[Chapter I](targets.md) identifies what the model should learn, what information its output must preserve, and which sources of evidence can support learning and improvement. This chapter builds on those decisions and the task requirements. [Chapter III](joint.md) supplies the relationships and properties that construction, search, and verification must preserve. A design can address an entire solution or a single limitation. Reuse available classifiers, candidate collections, generators, solvers, and evaluators where they suffice. Identify the change most likely to improve the results that reach the user.

## 1. Define the answer space and the role of a candidate

### 1.1 Distinguish four sets of outcomes

When asking whether the system can find a correct answer, distinguish the following sets.

| Set | What to examine | Diagnostic question |
|---|---|---|
| Answers the task accepts | Acceptance criteria, conditions, allowed values and structures, and whether several answers can qualify | Does the design accurately represent the requirements? |
| Answers the mechanism can retrieve or construct | Available classes, input objects, entries, construction primitives, representations, and solver capabilities | Could the proposed approach reach an acceptable answer? |
| Candidates actually obtained for this instance and budget | Items retrieved, branches expanded, and complete results generated or revised | Did the system reach a result worth selecting? |
| Results available for delivery after verification and selection | Which candidates satisfy known requirements and how the system chooses among them | Did filtering, scoring, or final selection discard a better answer? |

Treat the task's acceptance criteria as given. To change them, return to the task definition. New classes, collection entries, or construction primitives can expand what a system can reach. More retrieval, deeper search, or more samples can expand what an existing mechanism returns at a given budget. Better evaluation and verification can improve how the system uses the same candidates.

Several acceptable answers may exist. Does the task require access to any one of them, the best one attainable, or a collection that covers particular cases? These objectives call for different definitions of success, different comparisons, and different kinds of diversity. If a complete set is the deliverable, evaluate the set as a whole and identify missing components. Account for output length, precision, permitted actions, the number of candidates, and the deadline. For a continuous trajectory or another high-dimensional result, specify whether the system predicts a single answer, samples alternatives, or optimizes from one or more starting points.

### 1.2 Identify what each candidate contributes

- A **complete answer or action** can be compared, verified, and submitted directly.
- A **partial solution** still needs construction, combination, or continued search. It must retain the state required to finish.
- **Evidence or background material** informs the answer. The accuracy of the final result depends on access to relevant material and how the system uses it.
- A **program, query, formula, or plan** yields an answer through execution. Keep three checks separate. Does the representation express what was intended? Does execution succeed? Does the resulting outcome satisfy the task?
- An **initial state, template, example, or prototype** gives construction or refinement a starting point. The final candidate can differ from the source.

If the output must be an item in a collection, determine how the system obtains its stable identifier and checks availability. For a new answer based on retrieved material, identify which claims the material supports and how to check the final result. Retrieval-augmented generation (RAG), for example, conditions a generator on retrieved documents ([Lewis et al., 2020](https://papers.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)). The role of the candidate determines what the preceding stage must supply and what the next stage can still change.

### 1.3 Separate candidate acquisition from selection and refinement

Choose the source of candidates and the mechanism that uses it. A source might be a fixed set, the current input, an external collection, rules, an existing model, or a solver. The system can produce one or more complete answers, expand partial solutions, use a fast screening stage before a more detailed comparison, verify specified conditions, revise an error or obtain another candidate, or combine candidates into a new result.

A single-result method can suffice. Where several stages or sources are useful, identify each point where the system discards candidates, the information passed forward, and whether later stages can reopen earlier decisions. An item counts as a candidate while it awaits selection, verification, or further work. [Chapter III](joint.md) addresses how a task organizes these items into sets, sequences, or other structures.

### 1.4 Choose among five ways to obtain a candidate

Sections 2–6 address two design questions. Does the answer already have a defined identity, or does the system need to construct it? If construction is necessary, can explicit computation supply the needed structure, or does some part require a model?

#### Find the existing object or construct an answer

| What the system must do | Approach to consider | When to change or extend it |
|---|---|---|
| Compare options that arrive as identifiable candidates | **1. Fixed classes or explicit options** | If comparing or maintaining all options is costly, consider a collection and retrieval. If the required structure is missing, introduce a construction step. |
| Recover an object, location, boundary, or mapping from a given input while retaining its content | **2. Extraction, localization, or copying** | Use retrieval if the task needs an external identity or additional material. Add computation or generation if the candidates are building blocks. |
| Locate a relevant item, entry, or current value in an externally maintained collection | **3. Retrieval from an updatable collection** | If the entire collection can be compared directly, consider a simpler selection procedure. If the collection supplies evidence, templates, or partial answers, arrange the construction that follows. |

Assign a method according to what it does in the task. A model that generates an entity name and resolves it to a known item performs retrieval (§4.6). A set of options produced from the input may support direct selection. Finding and interpreting a raw input span requires attention to extraction. If these descriptions refer to a single computation, they describe one design. If the required answer can only be constructed after acquiring an initial state, a position, or a group of components, retain the underlying acquisition procedure and examine routes 4 and 5.

#### Determine which parts of the construction require a model

Can the available primitives, rules, algorithms, or solver formulation construct the complete result within the budget?

- **4. Use explicit construction or a solver** when it can perform the main search or calculation. A model may still estimate unknown parameters, choose an order, or identify promising initial states.
- **5. Use model-based construction or generation** when the model must find the main content or structure by applying a mapping that it already knows or can learn. Check whether the necessary model and learning evidence are available. Identify any remaining steps the system can compute directly.
- **Combine model proposals with explicit construction** when different parts of the problem lend themselves to different methods. A model can propose a partial structure, for example, and a solver can find the remaining variables.

A small set of primitives can define a complete answer even when the set of possible results is too large to enumerate. The ability to verify a format or enforce some constraints does not by itself establish that the system can construct the candidate efficiently. Reconsider the role of the model when the rules leave a gap, the underlying content requires inference, or solving the problem takes too long.

#### Compare the assumptions that distinguish plausible alternatives

**Direct class selection or retrieval from a collection.** Select directly when the system can access all candidates, compare them at a reasonable cost, and distinguish the relevant options. Retrieve first when only a small fraction needs inspection or when locating the current value or status of an item is part of the task. A small collection can still be scored directly as its contents change. A common combination reserves more detailed comparisons for the candidates returned by retrieval.

**Extraction and generation.** If the desired output is an identifier, a position, a numerical value, or evidence in the author's own words, use an extraction procedure that can return the available answer without altering it. Where a candidate needs normalization, combination, or calculation, identify that operation and choose how to perform it.

**Explicit computation or model-based construction.** When an existing procedure satisfies the requirements at an affordable cost, reuse it. A model should address a concrete limitation, such as a shortage of time, an input that is difficult to specify formally, or a structure the procedure cannot construct. When construction depends chiefly on a model, retain useful explicit calculations. A solver that works reliably but slowly can use a model to propose a partial result, an initial state, or an approximate answer.

#### Identify the approach to try and the most informative alternative

Use the answer unit and the way it is obtained to narrow the choice. Consider the feasibility and cost of acquiring a missing collection, solver, or model as well as resources already available. Each alternative should address a specific limitation of the first choice. A growing number of options may favor retrieval, parts extracted from the input may still need to be assembled into a complete answer, and a long optimization may benefit from a learned candidate. Defer alternatives that would add expense without improving the result.

Record what the system should do first, why that operation fits the task, which trade-off an alternative would change, and what evidence would justify switching or combining approaches. Sections 7–14 examine the computational practices that determine whether the chosen approach works in practice.

## 2. Select from fixed classes or explicit options

Does the system have a well-defined set of options that covers the candidates users need, and can it make a reliable choice within the available budget?

### 2.1 Identify what is fixed

Record the meaning, current version, and known aliases of each class, as well as the procedure for adding a class or retiring one. Identify which classes are mutually exclusive and which can appear together. A model can retain a fixed set of class definitions while using a variety of ways to represent each class.

- **Index classes by output position or parameters.** Estimate a score for each available class. This is useful when the set is stable and class-level supervision is available.
- **Represent classes by their descriptions or prototypes.** Use the model to compare the input with each candidate. The candidates can enter the model at inference time.
- **Supply the options with each request.** Learn to choose among the options given to the system, with the request defining the current choices.

The last two approaches can reuse available representations or matching methods. Contrastive Language–Image Pre-training (CLIP) compares text descriptions of classes with image representations ([Radford et al., 2021](https://proceedings.mlr.press/v139/radford21a.html)). Check whether class descriptions distinguish nearby candidates, whether the predictor can observe these differences, and whether the model can handle additional classes. Names can be supplemented with aliases, attributes, examples, and confirmed prototypes. Judge each addition by its effect on the errors of interest.

### 2.2 Compare full scoring, hierarchical selection, and screening

| Approach | Conditions | Benefits and limitations |
|---|---|---|
| Score all allowed classes | The class set is small enough for full comparison, or the decision requires it | Simple to evaluate class by class. Computation or model size can grow with the number of classes. |
| Select groups, then classes within groups | Fast group selection can isolate the right part of the class space | Reduces the number of comparisons. A mistake early in the hierarchy can exclude the correct class. |
| Retrieve candidate classes and then score them | The class set is large and the classes have readily searchable representations | A relatively expensive comparison becomes possible. The system must maintain the index and control retrieval failures. |
| Exclude classes that are currently unavailable | An explicit rule determines which candidates the request can access | Concentrates work on admissible classes. Both the availability information and the point at which the system applies the filter must be correct. |

For a hierarchy or screening procedure, compare the cost of keeping several promising branches, reopening a decision, or expanding the search for difficult inputs with the loss from early elimination. This section treats the hierarchy as an indexing method. [Chapter III](joint.md) addresses the semantics of a class hierarchy when it constrains which answers are valid.

### 2.3 Specify the output unit for multiple labels or composite candidates

A multilabel task may require a set of classes. Given the same candidate scores, a threshold for each class, a fixed-class-count rule, and joint selection under constraints can give different answers. Decide whether the number of labels is fixed, whether an empty set is allowed, which combinations are admissible, what conditions must hold together, and whether class scores are enough to compare the likely payoffs from alternative combinations. Decide when to return one candidate set and when to compare several sets.

If class scores and known constraints determine the value of the set, form the set directly from separately scored classes. If the choice depends on interactions that must be learned, consider joint evaluation or structured construction. [Chapter III](joint.md) addresses how to choose the objects and interactions that require joint treatment. [Chapter I, §5](targets.md#5-approach-4-learn-candidate-order-utility-correctness-or-value) addresses the meaning of a score.

### 2.4 Handle new classes, class changes, and absence of a match

Identify whether adding a class requires changing the class definition, how candidates are represented, which scores the system can compute, or all three. Systems with class-specific outputs generally require a new class and a model update. Systems that use descriptions or prototypes can add the new representation first, then assess whether the model can distinguish it from its alternatives. A distinct label in the candidate list only gives the system a way to request that class.

Where none of the classes is suitable, use an option the task permits: return an explicit no-match result, request more information, turn to another approach, or enlarge the set of candidates. A system that discovers new items also needs a way to obtain their identifiers and add them to the collection. Test no-match detection on inputs closely related to existing classes that the system should still reject. Compare the operational cost of false acceptance with the cost of incorrectly rejecting a candidate that does belong to a known class.

### 2.5 Decide when this approach is worthwhile

A fixed set lets the system use the same candidates and learning targets across requests and confines the next decision to a known set of options. It also requires information about infrequent classes and permits new classes only when the task can recognize and represent them. Compare the cost of the current design with the cost of handling a larger class set and a larger scoring model. Prefer scoring all classes directly when the class set is stable, the cost of scoring every class is acceptable, and the available supervision is sufficient. If collection entries can be added faster than the model can be updated, and the new entries have informative descriptions, compare a common score based on each candidate's description with retrieval from a maintained collection. Use a construction or generation mechanism when the return value can contain new content or needs a combination of options.

## 3. Extract, locate, or copy from the current input

Can the system identify the required answer within the current input and preserve the relevant values or content throughout selection?

### 3.1 Choose an output representation that matches the available candidates

| Required answer | Candidate mechanisms | Conditions and costs |
|---|---|---|
| A single input item, position, or contiguous span | Select an item, predict a position, or locate span boundaries | The correspondence is direct. Check boundaries, length, and the need for a no-match result. |
| Several positions, spans, or items | Extract several candidates, use a sequence of pointers, or assemble an answer | Represents evidence distributed across the input. The system must manage ordering or grouping where relevant, repeated candidates, and omissions. |
| Input details and new content | Copy parts of the input and generate the rest | Preserves selected input values while allowing new content. Decide which mechanism applies to each part. |
| A region or object hidden in raw measurements | Propose candidate regions, or predict coordinates or parameters and then classify or verify | Gives access to a space that may be continuous. Consider how many candidates the system can identify, localization precision, and screening. |

Pointer Networks select output symbols from positions in the input, allowing the number of available choices to vary across requests ([Vinyals et al., 2015](https://proceedings.neurips.cc/paper/2015/hash/29921001f2f04bd3baee84a12e98098f-Abstract.html)). Pointer-generator networks combine copying with the ability to generate a word from a vocabulary ([See et al., 2017](https://aclanthology.org/P17-1099/)). Specify whether a copied value denotes an original observation, a normalized value, an identifier, or a position. Preserve the interpretation needed downstream.

### 3.2 Check coverage from the start of input processing

Truncation, paging, sampling, chunking, changes in resolution, and an early candidate detector can remove an item before the extractor sees it. Determine whether the full input contains the necessary content, whether processing preserves it, and whether the available boundaries or combination rules permit the correct answer to be returned. Identify the items still available after each screening step. If a question requires evidence from several regions, identify when the pieces are combined.

If input truncation or candidate detection accounts for many failures, increase the input's coverage or change which proposals the extractor can evaluate. If the results are already accessible but the extractor selects the wrong item, uses the wrong boundaries, or assigns candidates to the wrong inputs, revisit localization and scoring. Data preparation covers implementation of input alignment and other feature processing. [Chapter III](joint.md) addresses which objects require joint treatment.

### 3.3 Separate candidate extraction, normalization, and identity resolution

An original span, a normalized value, and an identifier in a catalog may represent different answers. If the user needs the original evidence, retain its position and context. If the user needs the identity of an entity, resolve the extracted candidate against the current entity collection. If a variable must enter a calculation, convert it to the right scale, unit, precision, and type.

These operations can be implemented separately or learned together. Base that choice on the opportunity to verify an intermediate result, recover from an error, or retain several interpretations when normalization is ambiguous. [Chapter I, §4](targets.md#4-approach-3-learn-intermediate-results-for-a-subsequent-solver) addresses intermediate learning targets and the information that passes between stages. If extraction yields only part of an answer, use it alongside retrieval, computation, or generation. For a candidate that represents an exact copy of an input, specify which transformations the task permits.

### 3.4 Handle an input that cannot support the answer

An extractor needs a way to recognize when the input cannot support an answer. The Stanford Question Answering Dataset (SQuAD) 2.0 includes questions that the provided passage cannot answer ([Rajpurkar et al., 2018](https://aclanthology.org/P18-2124/)). Those cases require their own evidence for learning and evaluation.

Use any approach the task permits, such as supplying additional evidence through retrieval, requesting missing information, returning no match, or using a mechanism that constructs a new answer. State what the answer introduced through the new method relies on and how to confirm it. Prefer extraction where the candidate retains useful input detail, its position and meaning can be recovered, and the likely candidates appear in the input. Combine extraction with candidate construction when the task requires complex composition, free-form completion, or information outside the input.


## 4. Retrieve candidates from an updatable collection

What should the collection contain, how can the system find useful entries as a request arrives, and how can it ensure that inference uses updated entries?

### 4.1 Decide what each entry represents

A collection can expose selectable objects and complete answers, or return text, examples, templates, partial solutions, and reusable programs (§1.2). An answer collection must give the user access to the relevant objects, their stable identifiers, current information, and access conditions. A collection of evidence must preserve the link between the evidence and the claim it supports. For a template or case, preserve the conditions under which it applies and identify the parts a user can change.

Determine the smallest retrievable unit, including whether several entries refer to one object. Identify the fields, modalities, aliases, and context used for matching, the changes that require a new representation, and the entries available to the current request. Specify whether the requested output is an identifier, a snapshot of the content, or a reference for later execution. Compare three records when diagnosing a failure: the collection of available objects, the index used to locate them, and the candidates the result includes for a particular request and budget.

### 4.2 Match the retrieval mechanism to the information that distinguishes candidates

| Mechanism | When to consider it | Benefit | Cost or condition |
|---|---|---|---|
| Keys, fields, rules, or structured queries | The query can express the desired conditions explicitly and the fields are reliable | Clear treatment of exact requirements | Requires reliable fields and query construction. Other mechanisms must handle unresolved ambiguity. |
| Term-based or sparse retrieval | Exact names, symbols, keywords, or rare terms distinguish candidates | Inverted indexes support efficient retrieval, and the matching terms can be inspected | Requires attention to vocabulary gaps, missing descriptions, and field weights. |
| Learned sparse representations | A searchable representation should retain a sparse structure and permit additional matching terms | Learns term weights and expands the search vocabulary | Requires computation to produce and update representations. Performance depends on sparsity. |
| Dense dual encoders | Semantic or cross-modal correspondence matters and the system can encode entries in advance | The model can precompute its candidate encodings and reuse them when searching at scale. | The representation must distinguish the cases the task requires, and the index must support it. |
| Multiple vectors or late interaction | A single vector hides important local correspondences and the candidate encodings should remain reusable | Retains individual features or token-level comparisons | Increases storage and comparison costs and requires a compatible retrieval method. |
| Hybrid retrieval | Different methods return complementary candidates | Combines exact matches with learned similarities | Allocate the budget for each source, measure the cost of deduplication and merging, and identify the additional acceptable results found. |

Best Match 25 (BM25) is a widely used term-based method ([Robertson & Zaragoza, 2009](https://doi.org/10.1561/1500000019)). Dense Passage Retrieval (DPR) uses dual encoders ([Karpukhin et al., 2020](https://aclanthology.org/2020.emnlp-main.550/)). SPLADE learns sparse term representations ([Formal et al., 2021](https://arxiv.org/abs/2107.05720)), while ColBERT retains token-level comparisons through late interaction ([Khattab & Zaharia, 2020](https://arxiv.org/abs/2004.12832)). Use the input terms, candidate descriptions, modalities, and characteristic errors of the application to decide which representations to try.

Use a cross-encoder or a large language model (LLM) when the query and candidate need detailed joint processing and the candidate set permits it. Apply more intensive scoring to the set returned by a faster search, or to every entry in a sufficiently small collection. Identify the interactions the system must preserve, then compare how much of the computation the system can share across requests.

#### Improve how queries and entries are represented

- Preserve explicit conditions by giving identifiers, classes, attributes, and numerical inputs their own fields alongside free text.
- Use known aliases, alternative descriptions, examples, or additional modalities to identify the same object.
- For a short or ambiguous input, formulate a query suitable for retrieval. Search several interpretations if the initial evidence does not establish which one is correct.
- Decompose a query into the results that must be found and specify how to incorporate them into the answer.
- Retain the original search alongside an expanded query to identify which candidates each representation adds.

Query2doc uses an LLM to generate pseudo-documents for query expansion ([Wang et al., 2023a](https://aclanthology.org/2023.emnlp-main.585/)). The model supplies context for a query, with the subsequent search returning the candidate. Check whether expansion preserves the original conditions, whether it changes the focus of the search, and whether the extra entries justify its cost. Multiple entries for one object may need to share a canonical identifier. A finer representation can distinguish local properties while obscuring their context or using up slots with duplicates. Retain the entry, the underlying object, or both according to what the next stage needs.

### 4.3 Distinguish collection coverage, matching errors, and approximate-search errors

A candidate can go missing at several stages.

1. The collection lacks the item, or the available version is obsolete.
2. The collection has the item, but its representation or indexing fields hide a distinction that matters.
3. The item would receive a high score under the chosen representation, but the approximate search misses it.
4. An individual search finds the item, then filtering, deduplication, merging, or the final candidate limit excludes it.
5. The candidate is available to the final selector, which passes over it.

Where feasible, compare an exact search with the approximate index using the same representations, search metric, and collection of admissible entries. The fraction of exact top-ranked entries that approximate search retrieves measures recall relative to exact scoring. The original answer's rank under exact scoring helps isolate errors in the representation and the matching objective.

Approximate nearest-neighbor (ANN) algorithms reduce the cost of finding likely matches through fewer comparisons, compressed representations, or indexes that organize which items a query visits. Compare retrieval quality, latency, memory, the time needed to construct the index, and how it handles changes in its entries. The Faiss documentation provides examples of exact flat indexes, inverted files, quantized and graph indexes, and the operations they support (accessed November 26, 2026). Time spent with a larger search budget can recover only the candidates lost to approximation. When accurate fields are available, consider a separate path that always uses them alongside the complementary search for semantic similarity.

### 4.4 Choose when to filter candidates and how many to retain

The appropriate point for a filter depends on the status of the condition as a hard requirement, the number of candidates it admits, and the index's ability to search within that subset.

- **Filter before a search** to enumerate the admissible entries or narrow the search to an eligible subset. Frequent changes and highly selective conditions require an index that can exploit them.
- **Apply filters during search** if the index can construct a candidate set around a search region while enforcing conditions. The cost depends on how often the filter accepts a candidate.
- **Filter the results of a search** to reuse an existing index. Check whether the returned collection includes enough admissible candidates. Expand the search or issue a follow-up query if many entries fail the condition.

Read availability from a state consistent with the final selection. Where a predicted field produces frequent errors, consider provisional priorities, branching, or an alternative path in place of immediate exclusion. Distinguish explicit requirements from decisions based on preliminary estimates. To set the length of a result list, compare additional coverage with downstream cost. Choices include a fixed candidate count, a minimum score, allocations to different groups, and request-specific limits. Test the reliability of any score threshold on the candidates that actually reach the decision. The Elastic documentation illustrates the differences between pre-filtering and post-filtering for a nearest-neighbor query. Check the implementation used by the project (accessed November 26, 2026).

### 4.5 Check complementarity before combining retrieved lists

When retrieving by several fields or methods, from multiple sources or search schedules, determine the accepted results unique to each source and their effect on the final answer. Options include combining all entries before reranking, reserving candidates for each source, combining ranks, weighting comparable scores, or learning a rule that depends on the request. Reciprocal Rank Fusion (RRF) uses the rank of each candidate in each list ([Cormack et al., 2009](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)). Its score for candidate $d$ is

$$
\operatorname{RRF}(d)=\sum_{r\in R}\frac{1}{k+r(d)},
$$

where $R$ denotes the rankings and $r(d)$ the rank of $d$ in ranking $r$. The authors used $k=60$. With a larger $k$, rank differences near the top carry less weight. An entry omitted from a particular list receives no score from that list. This favors candidates seen by several sources when their ranks are comparable.

Check for duplicate records, aliases, and different versions of the same object. See whether one source occupies a disproportionate share of the available slots, scores from different sources have different meanings or reliability, or a cutoff excludes candidates before the reranker can see them. Count the cost of accessing sources, querying them, encoding their items, resolving duplicates, and checking results. If a source contributes mostly redundant candidates, allocate fewer resources to it. If it fills a particular gap reliably, ask whether the system can recognize the corresponding requests before it selects sources.

### 4.6 Retrieve items by generating a name or identifier

A model can generate an entity name, document identifier, or structured code and resolve it to an admissible entry. The result corresponds to an item in the collection. Choices about which strings can represent a given object, how to resolve an ambiguous name, how to restrict the set of admissible candidates, and how to update that set influence the result.

Generative Entity Retrieval (GENRE) constrains an autoregressive search for names to an indexed set of entities and allows new names to enter that set ([De Cao et al., 2021](https://arxiv.org/abs/2010.00904)). The Differentiable Search Index (DSI) uses model parameters to locate documents from a learned mapping between documents and identifiers. A change in the input collection can thus require an update to the model's internal index ([Tay et al., 2022](https://arxiv.org/abs/2202.06991)). For each technique, check what happens when an item is added, removed, or updated. A generative search can exploit a pretrained generator and may reduce explicit similarity comparisons. Its costs include learning identifiers, correcting errors in names or codes, enforcing restrictions, and adapting to changes. Check whether the generated identifier is valid, whether it denotes the intended version, and whether a new item can actually be reached under the operating budget.

### 4.7 Trace an update across the collection, index, and final read

| Change | What to check | Mechanisms to consider |
|---|---|---|
| New item | Its record is present, its representation is ready, and the index can return it | Incremental indexing, a temporary separate set for new entries, or periodic rebuilding |
| New name or description | The matching representation still reflects current information | Re-encode the item, retain necessary aliases, and refresh dependent caches |
| Change in availability or applicable conditions | The search and final read use the same effective state | Expose updated conditions to search and confirm them before delivery when necessary |
| Deleted or merged item, or change of identity | The index, identifier, aliases, and earlier references can recover the proper status | Delete or mark the record as unavailable, map it to a surviving entry, and handle earlier references |
| New encoder or quantization method | The query encoder, candidate representations, and index use compatible settings | Update them together or keep matched versions available while switching |

The indexed entries, current collection, encodings, cached values, and end-to-end procedure may change at different times. Preserve their correspondence when switching versions. Choose between incremental updates and rebuilding on the basis of available operations, the number of changes, the cost, and deadlines. Check each index's support for identifiers, addition, and removal in the relevant documentation (Faiss documentation, accessed November 26, 2026).

### 4.8 Determine whether the search can distinguish real queries and newly added entries

Determine whether the retriever can handle the language, modalities, domain terms, query patterns, and item descriptions it will encounter. When adapting a retriever or reranker, obtain supervision for the cases it typically confuses, no-match inputs, new or changed collection entries, and the candidates that the reranker actually receives.

Drawing likely matches as candidate negatives can expose different mistakes from sampling random candidates that are easy to exclude. Before treating a promising candidate as a hard negative, check whether it is another admissible answer, an alias for the same object, or a relevant entry left unlabeled because the relevance records are incomplete. When more than one answer is acceptable, retain supervision for each valid answer.

Identify which comparison the existing search cannot make, which new information would reveal the difference, and whether the gain in retrieval coverage justifies the cost of updating the encodings and index. [Chapter I](targets.md) addresses how to obtain the evidence.

### 4.9 Decide when retrieval is the preferred approach

An updatable collection can make new objects or information available for retrieval once its entries and index reflect the update. It can also reuse representations computed for unchanged entries. Use retrieval when entries change frequently, the query and entry data identify a promising set of candidates, and the system can access the matching mechanism at inference time.

Include all costs from the point of adding a record through selecting and confirming a candidate. If likely answers do not occur in the collection, broaden its coverage or add a construction mechanism. If a candidate can be found in the index but the scoring rule labels it an unlikely match, improve the representation or matching objective. If exact scoring puts the item among the leading candidates but the approximate search fails to return it, examine index settings and the search budget.

## 5. Construct answers using rules, structure, and solvers

Which parts of an answer can a system obtain from known primitives, constraints, and computations? Which steps should it delegate to a model, and what can the explicit calculation guarantee?

### 5.1 Define the construction primitives and the complete result

Identify the initial state, input objects, or variables. Specify the allowed transitions, values, grammar productions, and edits. Which conditions can the system check at each step, and which require a complete solution? Define how the system recognizes a completed candidate and produces the required deliverable. If construction stalls, specify whether it can backtrack, obtain missing information, or use another starting point.

Rules can come from the task, existing code, an interface specification, a database, or a domain model. Confirm that their reachable states include the answers the task requires. If the underlying specifications change, check the versions of the rules, primitives, and corresponding checkers. A model could supply values, parameters, initial conditions, ordering, or priorities to an otherwise reliable procedure. [Chapter I](targets.md) identifies these learning targets. The test here is whether the chosen sequence of operations converts those inputs into a complete result for a given instance.

### 5.2 Select construction and optimization methods that fit the problem

| Available structure | Method | How it behaves |
|---|---|---|
| A small, finite set with inexpensive tests | Enumerate all candidates, enumerate in blocks, or produce candidates on demand | Straightforward coverage. An increase in the size of the configuration space can raise costs rapidly. |
| Stable rules for part of the solution | Fill templates, use grammar productions, query known relationships, or construct the object with an algorithm | Reuses previous work. The rules need maintenance and some conditions may remain ambiguous. |
| Repeated or readily decomposed subproblems | Dynamic programming, decomposition followed by combination, or caching | Eliminates repeated searches. The state must capture every relevant part of the subproblem, and there may be many distinct states. |
| A problem whose global feasibility conditions can be expressed formally | Boolean satisfiability (SAT), satisfiability modulo theories (SMT), or constraint programming | Can find states that satisfy an entire set of constraints. The length of the formulation and the cost of solving depend on the problem. |
| Known feasibility conditions and objective | Linear, integer, mixed-integer, or other suitable mathematical optimization | Optimizes the stated objective directly. Some methods provide bounds or optimality certificates. Check model fit, numerical precision, and runtime. |
| Known structure with some unknown parameters or decisions | Use a model to find parameters, search directions, or a starting point, then optimize explicitly | Reuses known methods while exposing uncertain decisions to a model. The choice of interface and prediction errors affect the result. |

Confirm that the solver supports the variables, constraints, and objectives it needs to enforce. If the design uses discretization, approximation, relaxation, or decomposition, identify which feasible answers or objective values those changes affect. If repeated subproblems dominate runtime, reuse their returned values. For a costly search over many invalid configurations, introduce earlier checks or apply a solver that can exploit global constraints. If the system can quickly find a feasible solution but improves slowly, review the objective search and stopping criteria.

### 5.3 Decide which constraints to enforce during construction and which to check afterward

A variable domain, representation, state machine, grammar, type system, or test applied during a search can enforce conditions known at construction time. Searching only positions that satisfy those conditions releases resources to explore more promising branches. The PICARD method constrains autoregressive decoding by incrementally parsing candidate sequences and rejecting tokens that cannot extend the current solution ([Scholak et al., 2021](https://aclanthology.org/2021.emnlp-main.779/)). Ask whether a given check enforces syntax, types, encoded constraints, or a specified interaction between variables.

Test whether the current state suffices to determine the condition and whether a state that satisfies it still has at least one admissible continuation. Compare the time and additional candidates saved by an early check to the cost of applying it on every update. If the search admits backtracking or restoring a branch, determine how the system can recognize the need for recovery and how it releases any restrictions. Retain the final check for properties that require the full result. Exploit constraint propagation when it reveals a contradiction before repeated searches. Record whether a decision to prune follows from a proof that no solution is possible or from a model's estimate of search value. These decisions have different implications for coverage.

### 5.4 Identify the actions that can occur in the environment

For an action that must satisfy a constraint, a system can expose admissible actions through its initial representation, enforce constraints while constructing a candidate, filter candidate actions before selection, use a solver to identify feasible combinations, or correct the action after the model proposes it. Compare when each method enforces feasibility, the information it requires, and its cost. [Chapter I, §3.6](targets.md#36-account-for-constraints-and-changing-conditions-in-the-policy) explains how constraints on a learned policy affect its learning target. [Chapter III, §11.3](properties.md#113-decide-where-to-impose-the-constraint) covers the treatment of joint constraints. Treat the action actually executed after any correction as the delivered result. Record the original proposal, the reason for the change, and the executed action. If the system repeatedly corrects the main decision, consider changing the model's learning target to a candidate, cost, value estimate, or starting point and letting a solver establish the final action.

### 5.5 Identify the result available at the deadline

A task may require a feasible solution, a result that meets a threshold, several matching candidates, a bound, or a proof of optimality. Use these requirements to determine which solver features and execution times matter. Google OR-Tools' constraint programming solver, CP-SAT, distinguishes the status of the computation from whether a feasible result is available. Its statuses include a feasible solution, proven optimality, proven infeasibility, and an unknown outcome. When the system reaches a deadline, consult both the reported status and the solutions available under that status (Google OR-Tools documentation, accessed November 26, 2026). Check the corresponding interface for other solvers.

Record the candidates the explicit checks have confirmed, the current objective value, any bounds the solver reported, the optimization model to which those numbers apply, and the numerical tolerances. Read the reason for termination. Accessing a valid result after a deadline, an invalid model, and a proof of infeasibility involve different actions. If the method has yet to find a feasible result, follow the procedure for that case. A solver's proof corresponds to the problem it was given. The project must confirm that the constraints, parameters, and objective represent the intended problem and check any rounding, numerical tolerances, or discretization against the required precision.

### 5.6 Use learning to direct the solver's effort

A model can suggest an initial state, decide which branches or variables to explore, select operators, rank subproblems, or choose the next neighborhood. Try it first on computationally expensive decisions whose structure recurs across instances. [Gasse et al. (2019)](https://proceedings.neurips.cc/paper/2019/hash/d14c2267d848abeb81fd590f371d39bd-Abstract.html) used a learned model to select branching variables in branch-and-bound. If a design requires proof of optimality, use the learned model's predictions to order branches or provide initial states and leave the proof to the solver's bounds, feasibility checks, and stopping rule.

If the system uses a learned score to eliminate a branch or fix a variable permanently, measure the resulting change in what the optimizer can reach. An adaptive procedure can retain an exact search path, reopen variables, or reverse heuristic decisions. Compare the time spent and the final accuracy. A reduction in the number of attempted branches may increase runtime if the model call is expensive, and a strong initial state may demand substantial resources. If optimization is already efficient, finish with the solver. If it meets the requirements at high computational cost, consider the value of training the model to reproduce part of its work.


## 6. Use a model to construct or generate candidates

Which generation procedure can produce candidates worth delivering, comparing, or extending, given the information, model, and budget available?

### 6.1 Choose how the model generates its output

A model can produce one answer deterministically or generate several answers from a conditional distribution. The output can be a sequence of symbols, a numerical vector, a structure, a trajectory, or an object that combines modalities. Select a generation method that supports the required representation, conditioning information, range of output lengths, and constraints.

| Procedure | When to try it | Benefits and costs |
|---|---|---|
| A single prediction or a decoder applied to a latent representation | A single operation can produce a complete answer, or the deadline imposes strict limits | Short execution path. Check expressiveness, coverage of multiple solutions, and constraint handling. |
| Autoregressive generation | Earlier decisions help determine later ones, outputs vary in length, and a suitable model is available | Can extend a sequence conditionally and enforce local constraints. Sequential dependencies add latency and early commitments can exclude useful answers. |
| Parallel prediction and iterative completion | A method can propose many elements simultaneously and resolve conflicts in a few rounds | Reduces sequential work. Each round must coordinate the number of elements, dependencies, and differing combinations that could satisfy the objective. |
| Diffusion or another iterative method | The model fits the target, and improving or controlling a complete candidate over several iterations is worth the computation | Different initial states and conditions can produce different candidates. Repeated generation updates, guidance, and constraint handling add computational cost. |
| Reversible transformations or continuous-flow generation | A learned transformation can generate samples in the output or latent space | Can generate complete candidates. Cost depends on the transformation, numerical integration, and required precision. |
| Edit an earlier candidate | The candidate contains much of the target structure, and the conditions or feedback identify the changes needed | Concentrates computation on the changes. The initial state and available editing operations restrict the reachable solutions. |

Mask-Predict predicts several words in parallel and uses later steps to revise uncertain positions ([Ghazvininejad et al., 2019](https://aclanthology.org/D19-1633/)). Flow matching learns a continuous flow for generating samples ([Lipman et al., 2023](https://arxiv.org/abs/2210.02747)). LLaDA uses a masked diffusion process to generate text ([Nie et al., 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/48b383b24230e0e6e649d9c98dae4d8c-Abstract-Conference.html)). Compare their ability to produce useful candidates and the full cost of doing so. Architecture, training, and sampler choices are specific to the modeling method.

### 6.2 Establish how far the generator can reach and how it stops

The generator may use the request itself, earlier observations, retrieved material, a target, constraints, partial solutions, tool results, and prior attempts. Check that the computation can access these conditions at inference time, and that they provide enough information to distinguish the desired answers.

Identify what the vocabulary, encoding, continuous parameterization, and generation method can represent. Account for length limits, the number of objects, resolution, range, and precision. A template, constrained decoder, or cutoff may restrict the candidate set further. Identify the starting state, the evidence permitted in each round, the input positions the method can change, the conditions marking the end of generation, and the output patterns seen in training or adaptation. If the generating mechanism cannot finish a candidate because its model of the answer is incomplete or its length or action limit is too restrictive, correct that limitation first. If the candidate space is adequate but the search rarely finds a relevant answer, investigate the conditioning, the model's capabilities, and the distribution of generated answers. [Chapter I](targets.md) addresses training targets and supervision.

Distinguish the completion of a generation operation, emission of an end token, and availability of an acceptable output. For an incomplete answer at the deadline, identify whether the system should select an earlier complete candidate, return a previously verified result, or use the task's protocol for an incomplete result.

### 6.3 Decide whether candidate generation should produce one result or many

Use a single candidate when a direct answer suffices. Candidate generation through a conditional distribution, a latent variable, or random sampling can generate distinct solutions. Preserving alternatives is useful when they cover different types of valid answers, allow a later evaluator to choose among several answers, or enable exploration within the task. Choose how to sample or screen the candidates and how much effort to spend per request. Consider the initial state, generation conditions, prompt, model, sampling procedure, the candidate set retained at each step, and the number of candidates to acquire. Compare the new answers each choice makes accessible against the resources it requires.

Suppose a fixed query leads to independent samples from the same distribution and each sample has probability $p$ of meeting the acceptance criterion. With $N$ samples, the probability that at least one is acceptable is

$$
1-(1-p)^N.
$$

For $p=0.1$, ten samples give about a 65% chance. To reach 90%, the smallest acceptable count is 22, since $N\ge \ln(0.1)/\ln(0.9)\approx21.85$. Coverage can improve by increasing the probability $p$ that a single draw is acceptable or by drawing more samples from the same distribution. Methods that condition later searches on earlier results, share an open branch, or generate from a different distribution on each trial require separate evaluation of their marginal contributions. Fixed candidate distributions can also vary by request. Since $1-(1-p)^N$ is concave in $p$, using the mean of the request-specific probabilities can overestimate mean coverage. A stable improvement in average coverage from larger samples may still conceal a group of requests with negligible $p$ that gain little at the current budget. [Section 12.2](coverage.md#122-direct-additional-computation-to-the-current-limitation) uses this distinction to guide how the system allocates its effort.

Temperature, top-$k$, and top-$p$ (nucleus) sampling change how concentrated the sampling distribution is and which items can be generated. The study of nucleus sampling examined the relationship between probability maximization, quality, and diversity in open-ended text generation ([Holtzman et al., 2020](https://arxiv.org/abs/1904.09751)). Use the acceptance rate, the types of acceptable answers found, and the selected answer's quality to evaluate sampling rules for a task.

### 6.4 Measure the form of diversity that the objective rewards

Two candidates might differ in the answer they give, an input they use as evidence, an action they propose, the internal structure of their estimates, or the path required to reach them. Preserve differences that help a model find a valid result or a selector choose a better answer. Different phrasings of the same result, repeated entity identifiers, and predictions that all reflect the same error provide little additional coverage.

Use a different initial state, underlying retrieval, or search path. Try sources that reflect different strengths and error distributions. Reserve capacity for alternative outcomes or branches. Remove equivalent candidates to spend the next unit of computation on a less well-explored part of the search. The generator can also update its inputs in response to candidates already available. Define equivalence by examining what the task allows the user to treat as interchangeable. Programs, plans, numerical answers, and different phrasings can require different tests. [Chapter III](joint.md) considers how to expose these relationships.

### 6.5 Choose between direct generation, completion, and editing

An item retrieved from a collection or identified in the input may serve as an initial candidate, a template, a source of values to copy, or evidence for generation. Optimizing the candidate list for similarity alone may give an initial state that is difficult to improve. Retrieve and edit when an available result and the target share structure and the changes can be made locally. [Hashimoto et al. (2018)](https://proceedings.neurips.cc/paper/2018/hash/cd17d3ce3b64f227987cd92cd701cc58-Abstract.html) used this design for structured outputs. Let the behavior of the editor and the expected quality of the result inform the choice of starting points.

A model that generates the entire answer can explore a wider range of candidates. Editing retains reliable values and avoids repeated work. Check whether the initial state traps the model in a region where it cannot improve, whether the editor can reach the required structure, and whether it preserves the earlier answer's strengths. A system can combine copying, editing, and generation in the same answer. For each part, determine the evidence for the decision, which changes are permitted, and how to inspect the final result.

### 6.6 Use conditions and guidance to preserve the required properties

Examples of useful inputs include descriptions or masks that restrict a candidate, explicit state or constraint bounds, target classes, and the requested objective value. Additional guidance can come from an auxiliary score, a constraint, or a gradient. Diffusion-LM applies controls in a continuous space before reading out discrete tokens ([Li et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/1be5bc25d50895ee656b8c2d9eb89d6a-Abstract.html)).

Compare guidance settings on coverage of acceptable candidates, task quality, and total computation. Stronger guidance can concentrate outputs around a few solutions. If the task admits distinct types of acceptable answer, check which types remain represented. If the design demands an exact constraint, enforce it in the construction procedure or check the completed value. A generator may benefit from more relevant conditioning information, direct observations that identify a more reliable starting point, changes to suit the target outputs, or supervision that makes the previous errors easier to distinguish. Changing the generation procedure itself is another option. [Chapter I, §§7–10](teaching.md#7-use-teachers-to-acquire-and-improve-capabilities) discusses how to obtain the evidence.

### 6.7 Decide when generation is the preferred approach

Generation can construct answers that a method cannot enumerate in advance and can reuse a model's ability to represent complex outputs. Assess variation in output quality, misuse of conditioning information, invalid generations, uncertainty about coverage under the available budget, and the cost of verification.

Use direct generation if a single sampled or predicted result meets the task requirements at an acceptable cost. If good candidates are available but the system selects them unreliably, improve scoring or verification. If a small adjustment can reliably recover a suitable answer, compare a targeted refinement step with the existing result. If promising candidates rarely appear in the search at all, change the conditioning, the candidate sources, or the model's capacity to generate the intended candidates before spending more on sampling.
