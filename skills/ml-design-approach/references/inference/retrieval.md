# What evidence to retrieve at inference

Chapter XII · §§1–6 · [§§7–9](context.md) · [§§10–16](delivery.md)

**What can the system establish from the current request, and which missing facts or observations can it usefully obtain before the answer is due? How should it present that information to the model or computational component that will use it?**

A deployed model can answer from the supplied input, or consult documents, the web, an entity's history, task examples, or additional measurements. Even a single source admits several interfaces, including original passages, structured fields, historical segments, summaries, and learned representations. Choose what to acquire, how to acquire it, and which details the downstream component can use. A source may contain the missing fact yet be inaccessible before the deadline, or return it in a form the model cannot interpret. Justify the number of sources, input length, and tool calls by their contribution and full cost.

| Related decision | What it establishes | Decision here |
|---|---|---|
| [I. Learning target](../formulation/targets.md) and task requirements | Deliverable, use, deadline, quantity to estimate | Facts, observations, conditions, and instructions for this decision |
| [II. Solution space](../formulation/candidates.md) and [III. Structure](../formulation/joint.md) | Candidates, relationships, required properties | Coverage and relationships the input must preserve |
| [IV. Observation design](../data/observations.md) | Available data, sources, and measurements | Which can be read and used during a request |
| [V. Supervision](../data/supervision.md), [VI. Allocation](../data/allocation.md), and [VII. Transfer](../data/pretext.md) | Labels, teachers, additional information, and their learning roles | What remains available at deployment and what contributes only during training |
| [VIII. Model selection](../models/families.md) and [IX. Reuse](../models/reuse.md) | Available capabilities, model inputs, runtime interfaces | What the model can read and which gaps external observations can fill |
| [X. Component interfaces](../system/interfaces.md) | Responsibilities and dependencies | Which source supplies which component, with what content and status |
| [XI. Task feedback](../system/learning.md) | Adjustable components, objectives, feedback paths | How the runtime interface preserves the conditions under which the capability was learned |
| [XIII. Computation](reuse.md) and [XIV. Routing and deferral](../deployment/routing.md) | Available computation, responders, permitted alternatives | Acquisition and reading costs, missing information, and what can still be delivered |
| [XV. Adaptation](../deployment/sharing.md) and [XVI. Sequential decisions](../interaction/history.md) | Adaptation to entities or tasks, subsequent observations and actions | Histories, examples, observation interfaces, and conditions requiring adaptation or further interaction |

The decision may concern one extra field or several sources. Data preparation and modeling implement retrieval, feature computation, model inputs, and tool calls. The later chapters determine how much computation to invest and whether an observation should trigger a different next action.

## 1. Define the information gap and the conditions for use

**What must be known for the current result, what is already available, and under what conditions could additional information help?**

### 1.1 Work back from the deliverable and its decision time

Identify the entities, result, recipient, and deadline. Work back to the facts, history, task conditions, rules, and uncertainties relevant to the decision. Separate supplied inputs, quantities an existing capability must estimate, and facts that can be looked up for this request. A future outcome usually requires prediction. An authorized record of a past event can be an input once it becomes available. When comparing entities, periods, or candidates, specify the units the evidence must cover. A fragment may support a local judgment while a statement about a complete set requires observations of its members or their common state.

### 1.2 Turn a quality shortfall into a specific information question

Identify what could explain the error: entity identity, current state, relevant history, the applicable rule, a missing source detail, or an observation that distinguishes candidates. State what obtaining it could change. If the input already contains the evidence, inspect placement, format, representation, and the receiving component's ability to read it. If that component can read the evidence but cannot reason or compute the result, revisit the solution procedure or computation budget. The choice of source matters when the missing distinction requires new content. [Joren et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/33dffa2e3d2ab74a783d1a8c292f66d9-Abstract-Conference.html) distinguish context sufficiency from answer correctness.

A well-supported reference or a more complete input can test the potential value of filling the gap. Record the extra information the diagnostic used. Establish separately whether the deployed system could obtain and use it.

### 1.3 Identify what each item establishes

| Kind of content | Possible use | Conditions to retain |
|---|---|---|
| Input from the user or an upstream component | Identify the request, entity, and known conditions | Source, entity correspondence, time, missing values |
| Recorded or measured observation | Supply evidence about the case | Coverage, measurement process, version, availability time |
| Deterministically derived value | Transform known inputs into a required quantity | Source inputs, rule, units, valid range |
| Summary, extraction, or learned representation | Organize relevant details or reduce reading cost | Original information, retained granularity, compression assumptions |
| Prediction, inference, or generated hypothesis | Estimate an unknown, propose a query, or suggest an explanation | Conditioning inputs, estimand, uncertainty, means of confirmation |
| Example, rule, or tool description | Specify task interpretation, an operation, or output requirements | Applicable task, version, visible inputs, binding requirements |

Maintain links from an extracted field to its source, from a calculated result to its inputs, and from a model judgment to its evidence. A generated hypothesis can motivate another query. Any factual support attributed to that query must come from a source it actually returned.

### 1.4 Establish availability for this request

Check permission, accessibility, entity correspondence, whether the record already exists, and whether it will arrive before delivery. Include prerequisites such as a user response, external service, or measurement. Check both source coverage and what its interface can return. Filters, query support, pagination, retention, result caps, access rights, and service status can each narrow what is available. Information obtained only during training, retrospective review, or an exhaustive offline solve can serve those purposes. A deployment input needs a feasible runtime acquisition path.

### 1.5 Align times, identities, and scales

Distinguish the time the fact describes, when it was recorded or published, when a revision took effect, and the request cutoff. Preserve entity mappings, units, time ranges, granularity, and source conditions across joins. Similar text or field names can conceal different meanings. Trace repeated facts to their original source and check whether updates have propagated. When the task needs a consistent state, check snapshot compatibility. Specify the timing and join conditions that matter to the design so implementation can enforce them.

### 1.6 Identify what the receiving component can use

Name the consumer and its input requirements: fields, passages, numerical distributions, image regions, sequences, or learned representations. A value found in a long document, complex layout, or history may require its heading, unit, negation, exception, entity reference, or temporal ordering for interpretation. Preserve these relationships when selecting or compressing content. If the current consumer lacks a suitable interface, compare a conversion, reuse of an existing encoder, a different granularity, or a change of consumer. Use [Chapter X](../system/interfaces.md) when this changes component responsibilities.

### 1.7 Separate source facts, a preferred candidate, and evidence for adoption

Coverage, interface, visibility time, format, and price can establish feasibility. The independent contribution of added information, the consumer's ability to exploit it, and tolerable compression loss require evidence for the complete task. State which missing distinction favors the proposed source and input format. Adopt a route when existing evidence supports it. Otherwise isolate the uncertainty that could change the decision. Evaluate acquisition, transformation, and use together, including missing returns and recovery.

## 2. Choose a source and an input form for the specific gap

**Which gaps warrant external access, what should the component receive, and when would another route be preferable?**

### 2.1 Establish the need before comparing acquisition methods

Compare the supplied input, previously learned capabilities, and accessible sources. A stable relationship may already be usable from the current input. An entity-specific or changing fact favors lookup when a reliable interface exists. If existing content is hard to find or read, change selection or presentation. If the available observations themselves omit a necessary distinction, consider another record, measurement, or tool observation. For each dependency in a multisource design, identify its role, cost, arrival time, and consequence of failure.

### 2.2 Use verifiable conditions to identify candidates

| Established condition | Candidate | Required input and status | Main tradeoff |
|---|---|---|---|
| Current inputs and existing capabilities suffice | Answer directly | Request, required fields, established interface | Few external dependencies. Coverage depends on the input and capability. |
| Relevant evidence is in an accessible, updatable collection | Retrieve documents or web sources | Content, source location, version, access status | Adds current facts and detail at the cost of retrieval, reading, and source assessment. |
| Records and relationships express the needed information | Query a database, operational system, or external record | Entity, fields, units, time, scope, query status | Exploits explicit semantics and computation. Requires correct identity, query, and snapshot. |
| Relevant entity or session history is available | Read history, state, or memory | Time range, provenance, content still valid | Recovers information omitted from the request. Coverage, identity, and subsequent changes matter. |
| Examples or instructions can resolve an ambiguity | Retrieve examples, rules, schemas, or capability descriptions | Inputs and outputs, scope, version | Provides task-specific information. Selection, length, and applicability determine value. |
| A missing observation can be obtained in time with permission | Measure or call an observation tool | Entity, process, time, error, execution status | Resolves distinctions absent from existing inputs at a cost in resources and delay. |
| The source is sufficient but the consumer's input is limited | Select, organize, extract, or compress | Retained content and relationships, references, means of reinspection | Reduces reading cost. Omissions and transformations can change the result. |

These conditions justify a candidate. Compare what the actual consumer gains, the new dependencies, and the quality sustainable in deployment.

### 2.3 Choose the source and the representation separately

A document collection, web page, database, or history specifies where content comes from. Passages, fields, summaries, and learned representations specify what the consumer sees. Distinguishing these choices helps locate a failure in source coverage, retrieval, or transformation. Preserve precise fields, units, and supporting locations for exact values and conditions. For relationships spanning several passages, assess whether the selected combination or a fuller original covers them. Keep a direct interface when it supplies sufficient content at acceptable cost. Consider compression or filtering when the consumer's capacity or reading behavior is limiting.

### 2.4 Give language models and agents verifiable acquisition tasks

Consider public sources and connected services within the permitted scope. A large language model (LLM) or agent can formulate queries, select fields, locate passages, link entities, interpret tool descriptions, and organize evidence. Inspect query conditions, returned records, original locations, extractions, transformations, and missing items. Tie a model's proposal to the actual return before crediting the operation with new information. When the next query depends on the preceding observation, pass the observation interface and remaining gap to [Chapter XVI](../interaction/history.md). [Chapter X](../system/interfaces.md) governs dependencies between tool calls and other components.

### 2.5 Divide responsibility among supplied inputs, lookups, and new observations

The request can identify the entity and goal, history can supply persistent state, external material can update facts, and a measurement can resolve what remains unknown. Identify the decision each source could change and the quantities still requiring prediction or calculation. Compare channels on identity, granularity, freshness, latency, and cost. Original records permit reinspection, structured interfaces reduce interpretation, and new measurements can reveal absent distinctions. If a source helps only some cases, specify conditions for direct delivery and escalation. The chapters on computation, routing, and interaction address resource allocation, learned triggers, and the next action.

### 2.6 Return meaningful acquisition and insufficiency states

Distinguish a completed query with no match, a filtered or truncated result, a failed call, an uncreated record, and an inconclusive observation. Specify when a prior result, older source, partial answer, alternative source, or expert is permitted. Describe how changed evidence limits delivery, and use [Chapter XIV](../deployment/routing.md) for deferral or fallback. For a further query, pass the remaining gap and observations already obtained. If a prerequisite cannot be met, deliver what the evidence supports or return the unresolved requirement to the task owner.

### 2.7 Follow the decision that remains open

Section 3 examines direct use of input and existing capabilities. Sections 4–6 cover document collections, the web, and structured records. Sections 7–9 cover history, examples, and extra measurements. Sections 10–12 address evidence selection, input organization, and compression. Sections 13–14 align provenance, timing, status, and full costs. Sections 15–16 identify reasons to revise a route and specify its handoff. For a local decision, establish the missing information, its source, the receiving component and interface, and the finding that would change the choice.

## 3. Solve directly with the supplied input and existing capabilities

**Can the current information and capabilities deliver the result? Which quantities still need to be estimated or computed, and when would an external source be worthwhile?**

### 3.1 Establish a candidate using what is already available

Direct inference is viable when the input distinguishes the relevant entities and cases, the applicable rules or relationships are stable, and an existing model or computational component can perform the task. Check input completeness, granularity, and actual performance. This route limits latency, external access, and operating dependencies. Its coverage depends on the input, learned capabilities, and established rules. A recent fact, private entity history, or absent measurement can justify looking elsewhere. Reuse project results within their supported scope. For a new entity or task, identify what changed before proposing additional information or adaptation.

### 3.2 Specify what the existing capability contributes

A learned component can recognize patterns, infer relationships, estimate parameters, generate content, or transform inputs. A rule or solver can carry out a known calculation. Specify the input to each and the conditions supporting output quality. Knowledge in parameters and facts in records differ in how they can be updated and inspected. Use a learned relationship within its established scope. For an entity-specific fact at a specified time, look for evidence in the input or an accessible record. Treat a prediction according to the estimand and uncertainty defined in [Chapter I](../formulation/targets.md). When the task calls for the value of an existing record, define a retrieval interface.

### 3.3 Improve access to information already present

For content in the request, an attachment, or an upstream result, check parsing, field retention, entity alignment, and whether the relevant evidence lies in the portion the consumer reads. Compare structural parsing, targeted localization, original passages, and structured views. Tables, images, audio, and time series need interfaces that expose the pertinent structure (§11). The incremental cost is reading and transformation. A remaining shortfall in reasoning, computational budget, or observations calls for a different intervention.

### 3.4 Retain grounds for checking the direct result

Preserve locations for extracted values, inputs and rules for calculations, and the estimand and performance conditions for predictions. Specify which inputs an explanation or recommendation uses and what it is intended to support. A statement about a particular fact needs traceable evidence from that case. A claim about predictive capability needs suitable validation. This distinction clarifies whether an external source would add a fact, original detail, task rule, or independent check.

### 3.5 Specify when direct delivery or supplementation is available

Missing fields, freshness requirements, entity coverage, and downstream input requirements can distinguish requests that are already answerable from those requiring lookup. If recognizing the need itself requires learning or another observation, specify what the trigger could see and the cost of a mistaken decision. Identify the source that could resolve the gap and how its result would rejoin inference. A direct answer may also be a permitted fallback when a source is expensive or unavailable. State the coverage, meaning, and quality of each route.

### 3.6 Retain or revise the direct route on its net benefit

Use direct inference when it meets requirements under actual input conditions and supplementation offers little incremental benefit. If failures concentrate on absent facts, histories, or measurements, compare sources that can supply them. If sufficient content already arrives, examine its organization, the consumer, and the solve. Retain an external dependency when the task gain warrants its access, latency, and maintenance costs. Record the direct route's inputs, capabilities, supporting evidence, operating range, and findings that would justify a switch. Implementation, capability updates, and validation can then address the remaining work.

## 4. Retrieve task evidence from an updatable collection

**Which information belongs in an updatable collection, how will the system locate it at request time, and how much material must reach the consumer?**

### 4.1 Consider retrieval when knowledge changes or requires source-level detail

Retrieval is a candidate for accessible content that changes frequently, concerns particular entities, contains long-tail details, or requires attribution. Establish coverage of the entities and versions at issue and whether the interface returns the needed material. Source records and indexes can be updated while the model continues to interpret, compare, predict, or generate. Retrieval-augmented generation (RAG) combines parametric capability with an external document index. [Lewis et al. (2020)](https://papers.nips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html) also evaluated replacing the index.

Specify the missing fact, relation, condition, or instruction. A keyed lookup can suffice for a few known fields. Retrieval is useful when varied expressions must be matched to a larger collection. Access, identifiers, update procedures, and reading capabilities determine coverage. Include ingestion, parsing, version management, index refreshes, and per-request reading in the cost. When infrastructure already exists, start with the scope needed for the known gap and enlarge it in response to omissions.

### 4.2 Choose what locates a record and what the consumer receives

Titles, terms, metadata, vectors, summaries, and graph nodes can locate material. The consumer may need original text, fields, tables, images, relationships, or several records together. If a compressed representation locates a fact whose units or original wording matter, return a means of opening the original. A narrow match in a long document can lead to a fuller reading unit.

Choose a field, passage, section, short document, or collection of related records according to use. Shorter excerpts concentrate attention and reduce cost. Wider selections preserve definitions, qualifications, negations, exceptions, and cross-paragraph relationships. If the interface returns identifiers or similarity scores, establish who can retrieve the payload. If it generates an answer, check access to supporting locations, original materials, and unresolved items.

### 4.3 Choose a retrieval method by the evidence the current method misses

| Distinguishing condition | Candidate | Contribution | Cost or limitation |
|---|---|---|---|
| Known entity, document identifier, version, or field constraint | Keyed lookup, field filter, catalog | Restricts the search to a defined scope | Requires usable identifiers and field semantics |
| Names, model numbers, or exact terms distinguish documents | Term matching, keyword search, Best Match 25 (BM25) | Preserves discriminating lexical matches | Aliases, tokenization, and vocabulary mismatch matter |
| Queries and documents express the same content differently or in different languages | Semantic vector or cross-lingual retrieval | Matches meaning across expressions | Establish coverage for the domain, languages, and granularity |
| Lexical matches remain useful but terms are missing | Learned sparse retrieval such as SPLADE | Learns term expansion and weights in a sparse representation | Adds a model and index maintenance. Check that lexical omissions justify them. |
| Relevance depends on several local matches | Multivector late interaction such as ColBERT | Preserves finer matching signals | Additional representation and matching cost |
| Methods recover different useful records | Hybrid retrieval or several retrieval paths | Combines complementary coverage | Adds fusion, deduplication, and filtering. Measure newly covered evidence. |

The BEIR benchmark found lexical retrieval competitive across heterogeneous tasks and corpora ([Thakur et al., 2021](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html)). SPLADE learns sparse expansion ([Formal et al., 2021](https://doi.org/10.1145/3404835.3463098)). ColBERTv2 combines late interaction with compressed representations to trade storage against fine-grained matching ([Santhanam et al., 2022](https://aclanthology.org/2022.naacl-main.272/)).

For query $Q$ and document $D$, a common BM25 score is $\sum_{q\in Q}\mathrm{IDF}(q)\,\frac{f(q,D)\,(k_1+1)}{f(q,D)+k_1\big(1-b+b\,|D|/\mathrm{avgdl}\big)}$. Here $f(q,D)$ is term frequency, $\mathrm{IDF}$ is inverse document frequency, and $\mathrm{avgdl}$ is mean document length. The parameter $k_1$, often 1.2–2.0, sets term-frequency saturation. The parameter $b$, often 0.75, controls length normalization. Term matching helps with exact names and identifiers. Synonyms or cross-language expressions can require query expansion or another representation ([Robertson and Zaragoza, 2009](https://doi.org/10.1561/1500000019)). Enforce mandatory identity, time, and permission constraints with explicit fields or rules. Similarity ranks eligible material. [Chapter X](../system/interfaces.md) addresses combining and ordering results from several routes.

### 4.4 Size the reading unit to preserve the required relationship

A table cell may require a heading, a statement its preceding condition, or a term a definition in another section. Preserve structural links or expand a match to its enclosing section, neighborhood, or related document. Fine-grained localization and a wider reading unit are compatible. A short, closely connected document may be read whole. Cross-document expansion needs a basis such as a citation, shared entity, or topic relationship. [Section 10](delivery.md#10-select-evidence-that-jointly-supports-the-decision) addresses combining evidence after acquisition.

LongRAG explores long retrieval units with a long-context reader, transferring some detail recognition to the reading stage ([Z. Jiang et al., 2024](https://arxiv.org/abs/2406.15319)). Increase scope when current segmentation loses a necessary relationship and the consumer can recover it from the longer input. If expansion mainly adds repetition or distraction, retain fine retrieval with selective expansion. When layout carries meaning, preserve the page, table, or image region. Text extraction alone may lose column relations, legends, or visual position (§11).

### 4.5 Separate local facts, cross-passage synthesis, and collection-wide questions

Obtain direct support for a local fact, complementary evidence for synthesis, and an explicit account of coverage for statements about a collection. RAPTOR recursively clusters and summarizes chunks to provide several abstraction levels ([Sarthi et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8a2acd174940dbca361a6398a4f9df91-Abstract-Conference.html)). This can locate dispersed material. Include summary generation, coverage tracking, and refresh costs, and retain links back to exact conditions.

For collection-wide themes or relationships, consider entity graphs, grouping, and community summaries. GraphRAG constructs an entity graph and community summaries for global synthesis ([Edge et al., 2024](https://arxiv.org/abs/2404.16130), revised 2025). Check that relevant relationships can be extracted, corpus boundaries described, and links to source material maintained. Counts, complete lists, proportions with specified denominators, and aggregates require population coverage and defined calculation semantics. Prefer a comprehensive query when the records are structured. For documents, establish how to cover and extract the full set before computing a statistic.

### 4.6 Propagate updates to what can actually be read

Track versions of source content, parsed records, indexes, summaries, and other derived views. Corrections, withdrawals, and expiry should reach the interface that serves requests. Stable identifiers can support itemwise updates and version filters. Cross-document relationships and global summaries may require broader refreshes. [Chapter XIII](reuse.md) addresses construction and computation. Specify the version readable for this request and when it is valid.

Historical queries require records applicable to the specified time and accessible under its information conditions. Current-state queries require the applicable version actually returned. A latest-only interface cannot supply every historical revision. Distinguish unprocessed content, a stale index, and a genuinely unmatched entity. Direct access to the source may be possible during an update. If an older version is permissible, return its date and scope.

### 4.7 Decide from coverage of useful evidence and downstream benefit

For existing but unfound evidence, change query wording, metadata, retrieval method, or unit size. For absent evidence, expand the sources or revisit observation design. For sufficient retrieved evidence that the consumer fails to use, inspect organization and interfaces. Compare hybrid retrieval, longer documents, hierarchical summaries, and graphs against the specific gap, downstream quality, reading cost, and maintenance burden. Retain a single method when its coverage suffices. Specify the collection, preferred locator, actual reading unit, dependencies between source and derived views, update rules, and fallback. [Chapter X](../system/interfaces.md) and §§10–12 distinguish relevance from factual support and address combining passages.

## 5. Obtain inspectable, current material from the web

**Which gaps justify external access, how can the system reach primary evidence, and what must it retain from pages, attachments, and service responses?**

### 5.1 Use external sources for missing coverage, changing facts, or dispersed material

Public sources can add new entities, recent changes, specialized material absent locally, or facts distributed across publishers. Specify whether the missing item is a record, definition, release note, statistic, technical document, attachment, or lead to a fuller source. Wider coverage and faster access to original releases entail source selection, indexing limits, parsing, availability, and version dependencies. Use supplied information when sufficient. Compare the gain of external reading with acquisition and use costs. Check the actual interface for public pages, connected services, and restricted records. A change in permitted access requires a task-level decision.

### 5.2 Match the entry point to the material

| Information required | Starting point | Conditions to confirm |
|---|---|---|
| Official status, record, or version of a known entity | Publisher's page, record interface, repository, or notice | Identity, version, effective scope, update time |
| Primary research or technical basis | Specialist index, publication, author materials, official documentation | Access to the original, version, conclusion actually supported |
| Public value, list, or statistic for a defined population | Original data catalog, structured download, or query | Definitions, coverage, update period, fields |
| Open question with unknown publishers | General or specialist search | Index coverage, original publisher, page content |
| Details delegated to an attachment or an external reference | Original document, table, dataset, or cited source | Attachment version, correspondence with the page, extraction status |

Use a known publisher, identifier, or uniform resource locator (URL) directly when possible. Search discovers sources, a record interface supplies explicit fields, and a specialist index narrows scope. A stable primary source discovered once may support direct access for later requests. [Chapter XIII](reuse.md) compares maintaining a local copy or index with repeated access.

### 5.3 Use a language model to express a query or locate material

A model can resolve conversational references, expand abbreviations, add synonyms, translate a query, identify entities and dates, or split an established set of information needs into separate queries. Match the transformation to the actual vocabulary gap. Preserve the original goal and hard constraints, including identifiers, negation, version, date window, units, and geography. Use deterministic filters or search syntax when available.

HyDE generates a hypothetical document and embeds it to retrieve real documents ([L. Gao et al., 2023](https://aclanthology.org/2023.acl-long.99/)). This can bridge a short query and richer source language. Treat the generated passage as a retrieval aid and obtain factual evidence from the retrieved source. [Chapter X, §6.2](../system/pipelines.md#62-convert-the-request-into-an-executable-query-while-retaining-its-conditions) discusses this division of labor. Track the original and expanded queries, useful additional results, cost, and bias toward the model's assumed explanation. Exact lookup is preferable when an identifier and filter suffice. Use [Chapter XVI](../interaction/history.md) when the next query itself depends on an observation still to come.

### 5.4 Inspect the actual source and its necessary context

Identify whether a search interface returns a title, snippet, summary, field, extracted original, or synthesized answer. Google describes query-dependent snippets drawn from page content or a meta description that may be truncated ([Google Search Central, 2026a](https://developers.google.com/search/docs/appearance/snippet)). Use snippets for discovery. For precise facts, values, qualifications, or attribution, obtain the page, attachment, or cited record.

Preserve the title, date, author, text, headings, footnotes, version, and references that affect interpretation. Treat an attachment containing the detail as a separate source. A structured application programming interface (API), downloadable file, or rendered page may be needed for script-generated content. For charts or complex tables, preserve the visual or structural view and corresponding page location (§11). A reachable page may expose only part of the text, return an inaccessible attachment, or restrict the relevant record. Report what was actually obtained. A complete extraction can go directly to the consumer when it retains the necessary details and conditions, with the original location available for reinspection.

### 5.5 Account for the timing of the fact, the record, and its indexing

Publication, modification, effective date, and retrieval time answer different questions. Select sources on the time the task needs. Search visibility has its own lag and coverage limits ([Google Search Central, 2026b](https://developers.google.com/search/docs/crawling-indexing/ask-google-to-recrawl)). If the index is stale, inspect the publisher, change log, or versioned interface. A recent page edit may leave the relevant fact unchanged. Historical questions may need dated originals or revision histories.

An empty search can reflect indexing lag, query mismatch, parsing failure, or a record that was never created. A claim that no record exists in a defined scope calls for a registry, list, or query with established coverage of that scope.

### 5.6 Judge directness, applicability, and independence of sources

Identify who produced or maintains the record, the entity, time, and scope it covers, and the content supporting the current claim. Original publishers, studies, records, and version-matched documentation usually expose these conditions most directly. Other sources may aid interpretation, identify disagreement, or reveal omissions. Assess relevance as well as quality and recency. Before treating claims as conflicting, align identity, version, time, units, and definitions.

Several pages can reproduce the same observation. Keep the most complete inspectable copy and identify the common origin. Independent observations or analyses may supply different grounds for a conclusion. Add sources for a missing condition, coverage, or critical check. Convey any narrower evidential scope to the consumer. Leave a specific residual gap for a later decision about another query or a fallback.

### 5.7 Require inspectable products from acquisition by an agent

WebGPT combined searching, browsing, locating material within pages, and collecting supporting excerpts ([Nakano et al., 2021](https://arxiv.org/abs/2112.09332), revised 2022). A system using an LLM or agent can similarly specify the queries run, source locations, material actually obtained, extracted fields and supporting passages, links between originals and summaries, and items still missing. This lets the next component decide whether to use a field or open the original.

Keep a hypothetical query, an extraction, a summary, and a further inference identifiable by their roles. Preserve original locations for exact checks and recovery of omitted conditions. Multiple tools can share the entity, time, and goal while retaining separate source and execution statuses. [Chapter X](../system/interfaces.md) covers component and tool interfaces. [Chapter XVI](../interaction/history.md) covers decisions that depend on what a preceding call returned.

### 5.8 Adopt web access on incremental value, stability, and full cost

Use external retrieval when the internal collection lacks relevant content and an accessible external source can supply it in time. Narrow broad searches or use a stable publisher directly when most results repeat existing material. Correct version selection, parsing, or entity matching when failures concentrate there. For recurring requests, compare open search, direct reading, and an updatable local collection. They differ in breadth, control over field and version semantics, repeat cost, and maintenance ([Chapter XIII](reuse.md)). Specify the entry point, query assistance, originals to read, grounds for source selection, time requirements, and the meaning of empty or partial returns. Assess downstream quality, latency, reliability, and maintenance together.

## 6. Obtain entity-specific information from databases and external records

**Which records, fields, relationships, or aggregates must the source return? What must the consumer know about identity, time, scope, and query status to interpret them?**

### 6.1 Prefer a direct query when the information is already recorded

If the entity, filters, or fields are known, check whether an existing database, operational system, or record interface can return them during the request. Structured sources can resolve identities, filter, join, and aggregate before returning a precise value. Establish that records cover the entity, fields express the intended quantities, access is permitted, and results preserve units, time, missingness, and scope. Reuse data audit findings. Costs arise from mapping task concepts to fields, joining systems, covering the requested range, and keeping the service available. For records not yet created, histories no longer retained, or fields withheld by the interface, specify the gap and consider another source, a measurement, or a prediction.

### 6.2 Acquire the metadata needed to interpret the data

Table names can locate records without explaining value codes, entity relationships, units, time conventions, or operational definitions. Specify both the data and its interpretive material. BIRD provides database descriptions and external knowledge, including value meanings and mappings between language and stored values ([Li et al., 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/83fc8fab1710363050bbd1d4b8cc0021-Abstract-Datasets_and_Benchmarks.html)). Spider 2.0 highlights large schemas, dialect documentation, and project code in real text-to-SQL workflows ([Lei et al., 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/46c10f6c8ea5aa6f267bcdabcb123f97-Abstract-Conference.html)). At deployment these descriptions need an accessible source or maintained semantic layer.

Reuse dictionaries, field definitions, maintained queries, and versioned aggregation rules. Where permitted, inspect sample values, ranges, or summaries to resolve ambiguity. Retrieve the relevant part of a wide schema by entity, subject, or request, retaining keys and definitions for the entire join path. [Chapter X](../system/interfaces.md) addresses query construction, execution, and checks. The immediate decision is what information has to be accessible.

### 6.3 Match the interface to the variability of the request

| Condition | Candidate | Benefit | Requirement or cost |
|---|---|---|---|
| Known entities and fields covered by an established interface | Keyed record lookup | Stable field meanings and returns | Limited by exposed fields, scope, and version |
| Fixed query structure with variable conditions | Parameterized query, maintained template, or semantic layer | Reuses joins and aggregation definitions | Maintain parameter meanings and applicability |
| Varied natural-language requests with documented fields and relationships | Model-assisted binding of schema, entities, and values | Broader expressible queries | Requires checking bindings and resulting query |
| Information distributed across systems | Retrieve separately and join by entity and time | Combines complementary records | Align identities, granularity, and updates |
| Records contain free text or attachments | Restrict the population with fields and search the content | Uses explicit filters and unstructured evidence | Specify what search locates and how to obtain full coverage if needed |

Assign stable definitions to deterministic interfaces and use a model where expression or mapping varies. The model supplies an inspectable query and grounds for its bindings. Data come from its execution. For precomputed fields, caches, or materialized views, confirm refresh rules and statistical definitions. For an approximate aggregate or sample, state the error and coverage so the recipient can use it as an estimate with the appropriate scope.

### 6.4 Align entity identity, record granularity, and joins

Establish whether records describe one entity or an explicit relationship between entities. Stable identifiers, aliases, hierarchies, and validity times can establish correspondence. If identity is inferred from text, retain the basis and remaining ambiguity.

| Aspect | Information needed | Consequence |
|---|---|---|
| Identity | Primary keys, external identifiers, aliases, mapping versions | Assigns records to the intended entity |
| Granularity | Entity, event, version, or statistical window represented by one row | Defines valid comparisons and aggregations |
| Join | Keys, direction, one-to-many or many-to-many cardinality | Determines post-join counts and interpretation |
| Value | Type, unit, definition, precision, conversion | Supports comparable numerical operations |
| Time | Event, write, and effective times and window definitions | Determines membership in the decision period |
| Missingness or revision | Null, absence of event, unknown, withdrawal, supersession | Preserves distinct record states |

State the counting unit and how duplicates and multiple versions enter an aggregate. Resolve same-name fields by definition. Reuse audit findings and source contracts. Data preparation implements joins, deduplication, and conversions. An additional identity source, a mapping table, or a versioned endpoint can change the design itself.

### 6.5 Retrieve the range the downstream calculation requires

A few relevant records can suffice for localization. A complete list, exact statistic, or population comparison needs a defined range, pagination, and aggregation semantics. Ranked similarity results or capped responses do not establish population coverage. A database can return a sufficient aggregate with its filters, grouping unit, window, and definition. Return detail or sufficient intermediate values when the consumer must recompute or compare.

A zero value, a null, and a query returning no rows have different meanings. Follow the source semantics for unknown, unfilled, or inapplicable values. Separately report timeout, failure, truncation, sampling, completed pages, and outstanding coverage. Verify the denominator, comparison population, and ordering rule for averages, proportions, ranks, and summaries. A complete aggregate can avoid transmitting unneeded rows.

### 6.6 Match consistency across reads to the actual decision

Determine whether several reads must describe the same state or a known time difference is acceptable. For changing data, compare snapshot, versioned-query, and consistent-read facilities. In PostgreSQL 18 at Read Committed, an ordinary SELECT sees committed data as of the start of that query and the transaction's own preceding changes. Two queries in a transaction may therefore see different states. A count of 100 orders followed by an aggregate after another transaction has committed five new orders can cover 105 on the second read. Repeatable Read provides a transaction snapshot for such reads. Verify the particular database and interface guarantees ([PostgreSQL Global Development Group, 2026](https://www.postgresql.org/docs/18/transaction-iso.html)).

Across systems, record observation and effective times, versions, or watermarks and define acceptable skew. If a common snapshot is essential, obtain a supporting source or prealigned records. If asynchronous states are acceptable, pass the time differences on. Late arrivals, withdrawals, and revisions distinguish what was visible at a past decision from a current reconstruction of past events (§13).

### 6.7 Change the interface in response to a specific failure

Prefer direct reading when a timely interface already returns sufficient data with known semantics. Varied wording may justify model-assisted binding. Schema complexity or unclear definitions call first for better metadata. A successful query can still answer the wrong question. Check entity bindings, field meanings, join granularity, time, and aggregation. For limited result scope, use a complete query, aggregate, or pagination. For absent records, consider acquisition or prediction. Compare any incremental information from another source with synchronization, matching, maintenance, and failure costs. Specify entities, scope, fields and metadata, preferred interface, alignment, result granularity, status, and triggers for revision. [Chapter X](../system/interfaces.md) assigns query construction and execution.
