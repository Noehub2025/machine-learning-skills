# Context selection, compression and delivery

Chapter XII · [§§1–6](retrieval.md) · [§§7–9](context.md) · §§10–16

## 10. Select evidence that jointly supports the decision

Choose which accessible material should enter the computation. Relevance narrows the pool. Coverage, complementarity, and connections between observations determine whether the selected material supports the result.

### 10.1 Identify the information each judgment requires

List the values to obtain, entities to identify, comparisons to make, constraints to satisfy, and conditions under which the result holds. Distinguish what the current material establishes from what an additional item would contribute. An item might supply a fact, establish applicability, connect two objects, provide a parameter, define a population, or keep an alternative explanation open.

Two values become comparable only when their objects, times, and measurement conventions align. A local conclusion may depend on definitions and conditions elsewhere. Accordingly, the selection unit can be a field, sentence, page, group of records, or set of interdependent passages. When the requirements are unclear, a language model or agent can propose missing fields and relationships from the request and current material. Check these proposed requirements against the task and sources and retain their status as inferences.

### 10.2 Choose a selection criterion that reflects the task

Structured filters, lexical or entity matching, semantic similarity, rerankers, task-specific scores, and explicit support relations answer different questions. First restrict scope using reliable object, time, version, and record-type conditions. Among semantically similar items, ask which supplies the required field, supports the conclusion, or completes a relation. Deterministic checks suit explicit criteria. Use an appropriate model where text or cross-modal interpretation is necessary.

Define what a relevance, support, or sufficiency score measures, its inputs, and the cost of wrongly excluding material. For judgments requiring several items, consider both individual value and what an item adds to those already selected. Reserve room for indispensable evidence, then choose among substitutes by quality and reading cost. That prevents many high-scoring items about a single aspect from crowding out required evidence. The relevant modeling and data-preparation guidance covers scorer and reranker implementation.

### 10.3 Select complementary material and remove redundant copies

| Candidate pattern | Available choice | Benefit and qualification |
| --- | --- | --- |
| Exact duplicates or overlapping excerpts from one source | Deduplicate, merge near duplicates, or join by source location | Reduce reading while retaining provenance and substantive differences |
| Relevant items all address the same aspect | Rerank by relevance and marginal contribution, or select by aspect | Improve complementary coverage when the differences matter to the task |
| The result requires specific fields, conditions, or comparison dimensions | Check coverage, reserve space for required items, or select by coverage gain | Make priorities explicit and verify that decisive conditions are represented |
| Alternative explanations or exceptions remain plausible | Retain the evidence and conditions for each | Keep alternatives distinguishable at additional reading cost |
| Material spans objects, periods, versions, or levels of detail | Group by the task-relevant relationship and select within groups | Preserve comparability and communicate relations between groups |

Maximal marginal relevance balances query relevance with novelty relative to the selected set $S$. From the remaining set $R\setminus S$, choose $\arg\max_d[\lambda\,\mathrm{sim}_1(d,q)-(1-\lambda)\max_{d'\in S}\mathrm{sim}_2(d,d')]$, initializing with a relevant item or zero redundancy for an empty set. At $\lambda=1$ only relevance counts. Smaller values favor differences from selected items. [Chapter X, §5.6](../system/pipelines.md#56-select-a-result-that-meets-requirements-beyond-individual-rank) covers selection across a set. Here the use is to prevent near duplicates from occupying the input. Still check that novelty supplies necessary support, object relationships, or independent sources. [Carbonell and Goldstein (1998)](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf).

Distinguish repeated wording, repeated copies of a source, and repeated observations. Syndicated copies can be merged. Measurements taken at different times or under different conditions may capture change or uncertainty. For counts, frequencies, and aggregates, the deduplication key defines what gets counted.

### 10.4 Retain material that must be interpreted together

Expand the retained unit when a passage depends on a heading, definition, condition, footnote, related record, or another piece of evidence. Options include contiguous excerpts, expansion to a parent passage or section, following a citation or link, joining by entity key, and retaining related records together. For cross-document dependencies, specify shared objects, join fields, and direction. Supply a relationship table or field mapping when the connection is already structured.

Preserve the scope of negation, the rule qualified by a condition, the unit of a number, the population to which a conclusion applies, and the premise behind an explanation. Each can reverse the interpretation of an isolated phrase. Start with explicit dependencies and check the expansion. If it mostly adds background, narrow the unit and retain a route back to the original. If multistep links still break, supply the missing links or change the input representation.

### 10.5 Match coverage to the scope of a population-level judgment

For an aggregate, complete enumeration, cross-object comparison, or generalization, define the population, objects, and period. Determine how much acquisition covers and how much remains after selection. Exact counts and population statistics generally require access to the corresponding records or verified aggregates. Retain filters, denominators, missingness rules, and deduplication conventions with database queries, grouped calculations, or structured extracts. A semantic retrieval result supports claims about the located material. A claim about a population also requires evidence of coverage.

For synthesis, consider full source material, a hierarchy, group summaries, or an aggregated graph view. Identify essential members, relationships, exceptions, and low-frequency observations. Pass coverage along with each view since frequent themes can conceal exceptions and successive summaries can erase local differences. If sampling is acceptable, pass its selection mechanism and scope of inference to validation. If coverage must be complete, identify the missing part. The relevant chapters cover query, aggregation, and multistage computation design.

### 10.6 Check sufficiency and the consumer's ability to use the evidence

Ask whether the selected material suffices for the requested result and whether the consumer can use it correctly. An evidence gap calls for a different source, acquisition scope, or selection rule. Adequate evidence that goes unused points to input organization, representation, or consumer capability.

*Sufficient Context* examines sufficiency separately from observed answer correctness and uses a model-based evaluator to estimate sufficiency for a question and its context. Translate task requirements into checkable information needs and check the evaluator on multistep dependencies, omissions, and conflicting evidence. A language model or agent can map proposed conclusions to supporting passages and missing fields, conditions, or links. For structured calculations, check required parameters and constraints. Trace support and missing items to the material itself. Record separate grounds for relevance, sufficiency, and final correctness. [Joren et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/33dffa2e3d2ab74a783d1a8c292f66d9-Abstract-Conference.html).

### 10.7 Change the stage responsible for the gap

Keep the selection size when it covers what matters, the consumer can use it reliably, and additions mainly increase duplication and cost.

| Finding | First change to consider |
| --- | --- |
| Necessary material never entered the information pool | Revisit sources, queries, and acquisition units in §§4–9. Use [Chapter II](../formulation/candidates.md) if the gap concerns which deliverable answers can be generated. |
| Necessary material was retrieved and then excluded | Change selection criteria, required-item retention, or set selection. |
| Individual items are present but a condition or relationship is missing | Retain dependent items together, supply the link, or expand the source passage. |
| Duplicate content fills the input | Deduplicate, group by purpose, or select for complementarity. |
| Local evidence supports a narrower claim than the requested result | Acquire population coverage or narrow the permitted claim. |
| Support is sufficient and the consumer still fails | Inspect input organization, consumer capability, or inference. |

Pass on the required items, selected content, retained relationships, gaps, and source locations. State which judgment each choice serves. Section 11 determines how the selected evidence enters computation.

## 11. Organize long contexts, structured records, and multimodal inputs

Choose the granularity, structure, order, and modality in which the selected material reaches its consumer. Check that the consumer receives the relationships needed for its decision.

### 11.1 Choose the input form from the operation the consumer must perform

The consumer may need to read an exact value, extract fields, link objects, compare conditions, trace changes, aggregate all members, or interpret several modalities together. A model for structured inputs needs consistent deployment fields and types. A solver needs parameters, units, ranges, and constraints. A text or multimodal reader needs interpretable relationships and a supported modality, granularity, and input interface.

Consider original content, typed fields, views at several levels of detail, or an agreed learned representation. An overview can help locate material, the original can supply detail, and typed fields can support exact calculations. Specify what each view preserves, which operation it serves, and how it maps to the source. Use the original directly if the consumer can process it at acceptable cost. Compare conversions when format, length, or structure limits use, accounting for both cost and information change.

### 11.2 Match reading scope to the distribution of necessary evidence

Determine whether evidence is local or dispersed, whether dependencies cross passages, and how reliably selection can locate them.

| Information need | Candidate input | Main tradeoff |
| --- | --- | --- |
| A small known scope where context affects interpretation | Read the original or a large natural unit in full | Preserves detail and cross-passage relationships, with increasing cost and distraction |
| A large corpus with a few relevant local items | Locate the items and retain their necessary context | Focuses reading and supports traceability, subject to omission and fragmentation |
| Dispersed items that require joint comparison | Retrieve the evidence, then read it together in a long context | Limits corpus-wide reading if retrieval covers the whole support set |
| Both global orientation and precise local information | Supply structure or a summary plus original passages at appropriate levels | Requires correspondence and coverage across levels |
| A long source with changing downstream detail requirements | Supply a navigable summary and access to the original | Supports multiple granularities if originals and access conditions are maintained |

On the models and public tasks they tested, Li et al. reported better average performance with long context given sufficient resources and lower cost with retrieval-augmented generation. Compare routes using source scope, the difficulty of locating local evidence, dependencies between items, and the actual reader. The approaches can also be combined by retrieving from a large library and reading relatively complete context within the selected material. Use [Chapter X](../system/interfaces.md) for component responsibilities and XIII for computation. [Li et al. (2024)](https://aclanthology.org/2024.emnlp-industry.66/).

### 11.3 Preserve task relationships when arranging content

Organize by subproblem, object, comparison dimension, time, document hierarchy, or dependency. Group evidence that must be interpreted together. Preserve temporal relationships and use consistent fields for comparisons. Headings and definitions specify scope, page and document identifiers enable source checks, object keys connect records, and version and time explain change. Retain the metadata that affects interpretation, association, or traceability.

Reordering can ease access to a key fact. Original order may convey an argument or event sequence, and grouping by condition can clarify applicability. Keep a claim with its qualifications and evidence. In *Lost in the Middle*, placement affected the tested readers on multi-document question answering and key–value retrieval. Results were often strongest near the beginning or end and weaker in the middle, including for long-context readers. LongLLMLingua combines question-aware compression with document reordering. These results motivate checking position with the actual task and reader. [Liu et al. (2024)](https://aclanthology.org/2024.tacl-1.9/), [H. Jiang et al. (2024)](https://aclanthology.org/2024.acl-long.91/).

### 11.4 Preserve types, relationships, and calculation conventions

Supply typed records, tables with intact row and column relationships, relationship records, or verified calculations when exact fields matter. Specify field names, object keys, units, periods, missingness states, and required precision. A table cell may depend on hierarchical headers, merged cells, footnotes, and aggregation scope. Retain the headers and qualifications needed to interpret the cell and trace extracted fields to their original locations.

Keep filters, denominators, counting units, and coverage with query results and aggregates. Align objects, scales, and times before combining sources. Preserve discrepancies until a component can resolve them. Prose summaries help readers navigate a collection. Retain explicit values and their calculation conventions for exact arithmetic. [Chapter X](../system/interfaces.md) assigns operations to models, databases, formulas, or solvers. This section specifies what those components receive.

### 11.5 Choose views for document images and visual evidence

Compare parsed text, layout-aware structure, whole-page images, regions, or combinations according to whether the judgment depends on text, layout, tables, images, or their relationships. Optical character recognition and structural parsing can extract fields. Legends, coordinates, color, marks, and chart shape may require visual content or a structured representation that explicitly preserves them. Associate a crop with its page and enough surrounding context to interpret it.

ColPali represents page images with multiple vectors and uses late interaction for retrieval. Compare text and visual retrieval when layout, tables, or graphics carry the relevant distinction. M3DocRAG illustrates the separate reader interface: a visual retriever locates pages and a multimodal reader processes the returned page images through its own visual encoder. Specify whether retrieval delivers a page, region, structured table, or agreed representation, and how the reader receives it. Check resolution, text legibility, region-to-page alignment, and relationships across pages. If conversion lost a visual detail, use a more suitable original-quality region or add a structured view. [Faysse et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/99e9e141aafc314f76b0ca3dd66898b3-Abstract-Conference.html), [Cho et al. (2024)](https://arxiv.org/abs/2411.04952).

### 11.6 Align audio, video, sequence, and cross-modal observations

For audio, decide whether language content suffices or the task also needs speaker identity, prosody, pauses, or sound events. Options include a transcript, time and speaker annotations, acoustic features, and original audio. Map transcripts to time intervals so original detail remains accessible.

For video, distinguish static appearance from motion, duration, sequence, and audiovisual correspondence. Frames, continuous clips, captions, sound, and structured events each cover an interval at a particular sampling granularity. Preserve continuous change when it matters. For time series and multiple sensors, retain object, units, sampling frequency, timestamps, alignment, and missingness as relevant. Link sources at different granularities through intervals or aggregates with documented coverage and meaning.

Specify whether modalities correspond to the same object, event, region, or time interval. Preserve links among text entities, page regions, frames, and measurement windows. Learned cross-modal representations can help matching. The final input must also meet the reader's interface. Compare the cost of original modalities with the distinctions that transcription, frame sampling, or aggregation would remove.

### 11.7 Verify that the actual consumer can perform the required operation

Advertised context length, supported formats, and accepted modalities describe interface capacity. Test whether the consumer can locate facts, read all required members, preserve correspondence, combine evidence, apply conditions, and aggregate correctly in project inputs with realistic distractors.

RULER evaluates retrieval, multistep tracing, aggregation, and question answering. Of 17 long-context models rated for at least 32K tokens, 10 exceeded the reference accuracy at 32K. The reference was the 85.6% average that Llama 2 7B achieved at 4K across 13 tasks. Both task complexity and length affected results. Check the operation the project requires. If evidence is present but lost through placement, boundaries, or format, change the organization. If a conversion erased visual or acoustic distinctions, change the view. If individual items are readable but cross-object relations fail, strengthen alignment. Once the input is adequate, inspect the consumer or inference design. [Hsieh et al. (2024)](https://arxiv.org/abs/2404.06654).

Specify reading scope, input form, order, necessary relationships, modalities, granularity, and correspondence to source material. Section 12 addresses further compression.

## 12. Choose what to compress and how to recover omitted detail

Determine which information can be omitted, merged, or represented differently, which original evidence must remain accessible, and when to retrieve it.

### 12.1 Define compression by the judgments the consumer must still make

Consider compression when redundant templates or background dominate the input, volume impairs reading, or complete material exceeds the consumer's capacity. Name the burden to reduce and the facts, relationships, and operations to preserve. [Chapter X, §6.4](../system/pipelines.md#64-treat-compression-and-context-organization-as-information-choices) defines what the compressor must deliver to the next component.

Preserve exact values, original wording, entity names, units, negation, conditions, exceptions, order, or full membership wherever the task depends on them. Compress repeated background more heavily while keeping decisive qualifications with the facts they govern. A navigational summary can omit accessible detail. Material that directly supports calculation or the final answer must retain the relevant meaning and evidence. Query-specific compression can focus on one question. A reusable representation must retain the broader information its prospective uses require.

### 12.2 Consider structured extraction and original passages first

When fields and relationships are known, extract typed records, remove repeated templates, merge duplicate passages, or retain the necessary columns, paragraphs, or regions. These operations leave a relatively clear path from source to input. Extractive compression preserves original sentences, paragraphs, or contiguous passages and is useful when wording, transcription of numbers, or traceability matters. Large units often retain qualifications. Smaller ones may need headings, antecedents, connectives, and scope restored.

Check coverage, parse accuracy, source locations, and links between fields, objects, and conditions. Preserve material needed to interpret a value or connect evidence. Extraction limits reformulation but its compression ratio depends on unit size, and parsing or filtering can omit evidence. Use this direct interface if it meets length and quality requirements. Compare more extensive transformations when duplication or cross-source organization remains burdensome.

### 12.3 Use generative summaries to organize task-relevant content

A summary can integrate sources, consolidate repeated descriptions, orient the reader, or highlight material relevant to the question. Specify required fields, conditions, relationships, unresolved items, and source locations for consequential statements. Summarizing sources separately preserves their boundaries. A joint summary can expose complementary evidence and cross-source links. Attach sources, dates, and conditions to their respective claims.

RECOMP includes a sentence extractor and an abstractive cross-document compressor trained with downstream performance in view. Selective augmentation can return an empty string. The study also reports errors in summarization and selection. Check actual reader benefit and what the compressor tends to exclude. Record when source material was retrieved but deliberately omitted, along with its scope and a route to the uncompressed input. Distinguish that outcome from no matching source or a compression or parsing failure. Where exact fields, unusual conditions, or rare exceptions matter, pass original text or structured values alongside the summary. [Xu et al. (2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/bda88ed2892f5e61c9a9bf215c566913-Abstract-Conference.html).

### 12.4 Retain global structure and local detail at different levels

For long sources, connect documents, sections, and passages through stable identifiers. An upper level can supply themes, structure, relationships, and coverage while lower levels preserve details. Record covered material, members, relations, and omissions so a consumer can recover exact quotations, complete lists, counts, and exceptions. Keep a verified statistic or membership list separately if an exact population result is required.

ReadAgent creates memory units and a *gist memory* with a route back to the source. The gist supports orientation and lookup, and rereading supplies local detail. This chapter defines the correspondence. [Chapter XVI](../interaction/history.md) covers a decision to seek more information after an intermediate observation. Hierarchies reduce the need to read all details at once, at the cost of maintaining links and risking loss through repeated summarization. Compare full input when most detail is usually needed, retrieval when a few local facts suffice, and a hierarchy when both needs occur. [Lee et al. (2024)](https://proceedings.mlr.press/v235/lee24c.html).

### 12.5 Consider word- or token-level compression for a compatible reader

When sentence selection still leaves substantial redundancy, a word- or token-level selector can use query relevance, information content, a trained retention classifier, or model attention. The original LLMLingua allocated a compression budget across prompt components and pruned tokens iteratively. The authors reported up to 20-fold prompt compression with limited task-performance loss in their experiments. [Jiang et al. (2023)](https://aclanthology.org/2023.emnlp-main.825/).

LLMLingua-2 learns task-independent keep/drop decisions with a bidirectional encoder. LongLLMLingua combines question-aware coarse and fine compression, reordering, and different compression strengths. The former tests reusable compression and the latter question-specific selection. On the MeetingBank latency workload, LLMLingua-2 achieved end-to-end speedups of 1.6, 2.1, and 2.9 times at compression ratios of 2, 3, and 5, respectively. [Pan et al. (2024)](https://aclanthology.org/2024.findings-acl.57/), [H. Jiang et al. (2024)](https://aclanthology.org/2024.acl-long.91/).

AttentionRAG uses a query-focused input and attention signals to select context. Such a design requires access to the compressor's signals and adds computation and maintenance. Attention, retention probability, and similarity provide selection scores. Validate fidelity with the actual task and reader. Fine-grained deletion can impair readability or corrupt names, numbers, negation, and conditions. Preserve critical expressions as units or map them back to the original. LongLLMLingua includes a mechanism to recover entity fragments ([H. Jiang et al., 2024](https://aclanthology.org/2024.acl-long.91/)). Compare across the actual language, reader, document type, and required operations. Prefer an interpretable sentence or field when it already meets the need. [Fang et al. (2025)](https://arxiv.org/abs/2503.10720).

### 12.6 Use learned continuous representations when the interface supports them

A compatible encoder and reader may exchange memory slots, soft prompts, or other learned vectors in place of part of a long input. Check component availability, reader compatibility, and the evidence for learning or adapting that representation. The In-context Autoencoder (ICAE) adapts an encoder to produce continuous memory slots for a fixed language model. Its Llama experiments report approximately fourfold context compression with roughly 1% additional parameters. [Ge et al. (2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/0b276510ec2d3f6613a8b60c41ff0438-Abstract-Conference.html).

Verify encoder and reader versions, representation space, slot layout, insertion point, and adapter compatibility. After a component change, check that stored representations remain readable or re-encode them. After a task or domain change, verify that necessary content survives and can be used. For interfaces accepting only text or supported files, use explicit text, structured records, or a supported modality. Keep source locations separately since continuous representations are difficult to inspect. Chapters VII and XI address learning objectives and the path by which task feedback trains the encoder. Detailed network implementation follows the selected modeling approach. Here the decision concerns interface feasibility, content, total cost, and information loss.

### 12.7 Provide a route back to omitted detail

Retain source identity, version, page or passage, structured key, and links from summary claims to original observations. The reader may receive original and summary together, follow a summary to a passage, or obtain details by key. Specify accessibility, recoverable granularity, retrieval time, and the state returned on failure.

Keep known exact fields directly. When detail needs vary by request, combine an overview with original locations. For mutable, expiring, or deletable sources, specify authorized retention and availability periods. [Chapter X](../system/interfaces.md) handles fixed dependencies and XVI handles subsequent operations chosen from intermediate results. Pass on omissions, recovery paths, and their conditions.

### 12.8 Compare task fidelity, end-to-end cost, and recovery needs

Inspect exact values, conditions and exceptions, complete membership, cross-passage dependencies, and provenance. Compare outcome quality for the actual reader and the cost from acquisition through use.

| Finding | Change to consider first |
| --- | --- |
| Templates, duplicates, or unused fields dominate | Deterministic removal, typed fields, or original excerpts |
| Correct material is scattered and difficult to synthesize | Task-focused summarization or joint organization |
| Global and local judgments both matter | Hierarchical views with source material and required structured results |
| Sentences still occupy too much space and contain fine-grained redundancy | Word or token selection, checked with the actual reader |
| Compatible learned representations are available and benefits justify dependencies | Continuous memory representations |
| Errors cluster around numbers, conditions, or entities | Complete original units or typed fields |
| Multistep relationships break or summaries routinely omit needed detail | Larger units, retained relationship groups, or a summary with source access |
| Compression is expensive and input is already usable | Fuller input or lighter removal |

Specify purpose, consumer, preservation requirements, representation, query dependence, omissions, and recovery. Explain what burden is reduced, what the task can still do, and what finding would change the method or compression strength.

## 13. Preserve provenance, timing, visibility, and acquisition status

After querying, joining, extracting, or compressing information, the consumer must still be able to establish where a value came from, when it applied, and what its acquisition established.

### 13.1 Keep a traceable correspondence from input to source

As needed, keep the source, object identifier, original location, version or snapshot, acquisition time, and transformation. For documents this can be a page, passage, table, or region. For databases it can be a query predicate, primary key, and result range. For measurements it can be a device, object, time, and processing history.

After summarization, extraction, aggregation, or model-based transformation, record the inputs, process, and changes in applicability. This distinguishes original observations, deterministic calculations, and model inferences. The World Wide Web Consortium's PROV Data Model distinguishes entities, activities, agents, derivation, and time. Choose the fields appropriate to the project's traceability needs. [Moreau and Missier (2013)](https://www.w3.org/TR/prov-dm/).

Source access must last long enough for the intended check. A link to mutable content may resolve to a different version later. Where permitted, retain the content version, stable location, or snapshot needed to reconstruct the result. Set retention scope and duration from task and data-use requirements.

### 13.2 Distinguish event time, availability time, and effective version

A fact can occur, enter the system later, and be revised afterward. Determine whether the task needs the latest state, a particular historical state, a complete interval, or the information available for a past decision. A retrospective analysis may use later corrections under its stated convention. Replaying a historical decision requires the versions actually available at the time.

A query may return a current service value, an as-of value, the last observation, or an interval aggregate. Check these meanings before pooling sources. Use compatible snapshots or a specified time tolerance for common-state calculations, accounting for intervening updates. Event time describes what period a record concerns. Validity periods and versions identify which assertion applies. Publication, ingestion, and serving times establish when that assertion became usable. Apply these distinctions to corrections, backfills, and late events.

### 13.3 Link each material claim to the evidence that supports it

Where factual sourcing is required, identify the exact supporting location and what it establishes, including the conditions required for the conclusion. Topic relevance, support for a claim, and coverage of all material claims are separate judgments. ALCE evaluates answer correctness and citation quality separately. [T. Gao et al. (2023)](https://aclanthology.org/2023.emnlp-main.398/).

When combining sources, identify direct statements, joins, computations, and inferences. Retain inputs and the calculation for derived results, and assumptions and uncertainty for inferences. Use locations precise enough for another reader to recover the evidence. For a prediction, ranking, or decision, explain the input records, meaning of the estimate, and validation evidence at the level the delivery and review require.

### 13.4 Preserve the meaning of each acquisition outcome

| Return state | What is known | Information needed downstream |
| --- | --- | --- |
| Interface completed under its declared conditions | The request returned what the interface defines | Search and ranking scope, completion, source coverage, and whether task-level completeness holds |
| Completed with no match in scope | The query found no matching record within that scope | Source completeness, filters, and what the empty result supports |
| Partial result | A known subset arrived, with pagination, truncation, or coverage limits | Returned content and qualifications, unreturned range, cap, and continuation |
| Record pending or not yet received | The required result is unavailable at this time | Availability conditions, known delay, and alternatives |
| Restricted access or unsupported interface | This route cannot supply the requested content | Accessible range and other permitted routes |
| Failure or deadline exceeded | Acquisition did not complete | Failed step, successful partial results, and alternatives |
| Stale, ambiguous, or conflicting content | Applicability requires review | Time, object identity or source of conflict, and original evidence for each account |
| Retrieved content insufficient for the decision | Reading succeeded but an information gap remains | Missing conditions and the next potentially useful observation |

An interface can complete without covering the population or supplying sufficient evidence. Use completion status, source coverage, and task requirements to establish these properties separately. Preserve meaningful distinctions between no record, no observation, restricted access, extraction failure, a database null, empty search results, and model uncertainty. Task requirements and Chapters XIV and XVI govern whether to deliver, use older material, defer, or query again. Pass the actual material, scope, and state to those decisions.

### 13.5 Keep source material and execution instructions distinguishable

Treat internet content, attachments, and external records according to their role as evidence or material to parse. Task objectives, permitted tools, and executable operations come from the trusted task interface. Interpret imperative language in a retrieved passage according to its provenance. Research on indirect prompt injection shows that instructions embedded in retrieved content can influence a language-model application. Enforce tool permissions, parameter constraints, and execution checks at the relevant interface. Source labels, delimiters, and structured extraction can assist interpretation. Verify the behavior of the integrated system. [Greshake et al. (2023)](https://arxiv.org/abs/2302.12173).

Specify which source can affect each input. If acquisition or action needs broader permissions, describe the access required and obtain authorization from the task owner. Existing authorized reads can proceed under their established conditions.

### 13.6 Apply visibility rules across users, objects, and tasks

Apply the current request's access scope to queries, joins, memory reads, and cache reuse. Trace summaries, extracted facts, aggregates, and learned representations to the visibility, time, and version of their inputs. When a derivative combines scopes or times, establish which part the request can use. Historical replay requires constructing the derivative from records available at the relevant time under the agreed transformation version. If restricted contributions cannot reliably be separated, recompute from permitted records.

Teacher explanations, full trajectories, and later outcomes can support learning under Chapters V–VII. Reading these materials at deployment requires separate evidence that they are available and permitted for this request. Record what the model learned during training separately from what it reads at inference. When identities merge, split, or change mapping, revisit history, derived memories, and current inputs. [Chapter XV](../deployment/sharing.md) covers sharing and individual adaptation.

### 13.7 Propagate source updates through to the input actually consumed

When a record, object state, rule, or interface changes, identify the layer each request reads: source, index, aggregate, summary, memory, or cache. Each can retain an earlier version. For freshness-sensitive tasks, specify acceptable age, how version changes are detected, and the status returned while sources are out of sync. Pass dependencies for recomputing learned representations, summaries, and extracts to the implementation and computation design. This chapter specifies freshness requirements and dependencies. [Chapter XIII](reuse.md) and implementation planning cover index maintenance, invalidation, precomputation frequency, and resource allocation.

## 14. Choose an information route by end-to-end quality and cost

Establish what additional information improves, where the benefit comes from, what it costs to use, and under what conditions an alternative would be preferable.

### 14.1 Specify the outcome additional information should improve

A source can improve factual accuracy, estimation, discrimination among candidates, constraint satisfaction, citation coverage, or the fraction of requests that can be served. Relate its contribution to the final use. Authority, freshness, fuller coverage, or finer granularity can justify trying a source first. Explain also why the receiving component can use that advantage.

Information may be valuable solely for checking a result. Identify the errors the check can detect, the action allowed upon detection, and whether cost and waiting time meet the delivery requirement. Chapters XIII, XIV, and XVI address the consequences for computation, delivery, and subsequent actions.

### 14.2 Separate information potential, acquisition performance, and realized benefit

Does the source contain useful evidence? How much does the acquisition route actually return? How much does the consumer gain from what is returned? These questions identify different changes. With a fuller reference input, establish what it adds, when that material arises, and whether deployment permits access. If a key fact has a viable pre-decision source, improve source coverage or acquisition. If it exists only in hindsight or in a completed trajectory, Chapters V–VII can use it for learning or diagnosis. Deployment must still account for uncertainty about it. If deployable evidence already contains the fact, examine location, representation, reading, and inference.

Where comparisons permit, distinguish gains from adding a source, changing the means of acquisition, and changing input organization. A comparison changing several components together can still support selection of the complete solution.

### 14.3 Count acquisition, processing, and reading costs

| Stage | Work to measure | Conditions that may change the choice |
| --- | --- | --- |
| Source acquisition | Search, database or service calls, measurements, waiting, and data charges | Freshness, charges per request or per returned unit |
| Location and parsing | Query construction, schema reading, page or file parsing, optical character recognition, and record linkage | Structural stability and accessibility of required details |
| Selection and checking | Ranking, deduplication, version matching, evidence checks, conflict resolution | Noise, duplication, error cost, and required completeness |
| Organization and compression | Structuring, summarization, conversion, encoding, and rereading originals | Reading saved and distortion introduced |
| Consumer use | Input processing, context occupancy, multimodal computation, subsequent inference | Length, interface, effective use, and concurrency |
| Maintenance and recovery | Index and memory refresh, interface changes, failure recovery, version retention | Update frequency, availability, and dependencies |

Serial dependencies increase waiting time. Concurrent sources consume capacity and requests. Check both average cost and deadline compliance. Include compressor execution, original-source rereads, and derivative maintenance. Ten retrieved passages of about 500 tokens each total about 5,000 tokens. Reading an entire 100,000-token collection uses about 20 times as many input tokens per request. Multiply by request volume and include retrieval and index maintenance to compare actual costs. Reuse across requests also matters. Specify validity and refresh dependencies here. [Chapter XIII](reuse.md) chooses precomputation, caching, or per-request execution.

### 14.4 Keep distinct configurations where requests justify them

Requests can differ in freshness, history, precision, and tolerance for delay. Use an identifiable condition for each configuration, such as sufficient existing input, a need for updated facts, or a requirement for the original record. Keep common source and status interfaces so different results remain interpretable. If choosing a configuration requires learning or reading partial evidence first, pass the selection inputs, consequences of a wrong choice, and available routes to the relevant chapter. Each route needs a recognizable entry condition and a maintainable access path. When the condition is unknown at request time, use a route that meets the common requirements or identify the additional observation required to choose.

### 14.5 Assess what each source adds for the actual consumer

A source overlapping with existing inputs may still be fresher, more accurate, or easier to verify. A different observation may separate cases previously indistinguishable. Specify which contribution is expected. More material can introduce duplicates, conflicts, and reading costs. Keep the simpler adequate route when existing input suffices. Add a source where coverage, detail, or independent observation is missing and verify whether the consumer benefits. Several summaries, memories, or republished pages may derive from the same original. Trace that dependency before counting independent observations. How much independence matters depends on the estimand or decision.

### 14.6 State the preferred route and the conditions for changing it

Document the source, input form, consumer, freshness, missingness states, expected gain, and full cost. A conditional alternative should respond to an identifiable change: source outage, catalog or history growth, greater precision, a tighter deadline, or evidence that the consumer cannot use the added material. State its entry condition and missing evidence. Research can establish a mechanism or justify a candidate. Project data, actual interfaces, consumer capability, and delivery costs determine adoption. If a consequential gap remains, identify the next specific question whose answer could change the decision.

## 15. Change the source, input, or delivery route in response to a specific finding

Locate the stage responsible for a quality gap and determine which evidence warrants repairing the current route or choosing another.

### 15.1 Trace the evidence through the stages of use

Check whether the permitted source contains the information, the interface can access it, the query returns it, extraction and organization preserve it, the consumer reads and interprets it, and the delivered result uses it correctly. An error can involve several stages. Locate the earliest point the evidence establishes.

Missing source content calls for another source or observation. An item outside the query scope calls for a different acquisition method. Evidence that reaches the input but goes unused calls for changes to representation, consumer, or inference. Use logs, original records, reference inputs, and component outputs to distinguish these cases. When the final answer alone cannot identify the cause, specify the next intermediate result to inspect.

### 15.2 Connect each finding to a check and a candidate change

| Finding | First check | Candidate change |
| --- | --- | --- |
| Results frequently depend on recent facts absent from the input | Publication or record availability, time of availability, update rate | Add a current source with versions and freshness |
| Supporting evidence exists in the corpus but queries miss it | Query wording, index coverage, filters, retrieval unit and matching | Revise the query, representation, filtering, or retrieval granularity |
| Semantic retrieval confuses exact names, identifiers, or conditions | Original values, index handling, structured criteria | Exact or lexical matching, typed filters, or hybrid retrieval |
| Individually relevant passages jointly omit a necessary condition | Relations, prerequisite definitions, exceptions, shared object | Retrieve context or a support set, or change reading granularity |
| Query covers many records but the return is partial | Pagination, limits, filtering, partitions, population size | Aggregate at source, retrieve partitions, or report a partial result |
| Implausible numbers despite successful query and tool execution | Units, deduplication, join cardinality, period, aggregation convention | Correct query semantics or input contract and retain inspectable intermediate quantities |
| History exists offline and is often missing online | Event time, actual availability, backfills, serving coverage | Revise window, source, missingness state, or deployment input |
| Growing history interferes with current requirements | Versions, invalidation conditions, object identity, task relevance | Separate current state from historical evidence and change memory access or retention granularity |
| Summary locates the topic and omits an exact condition | Numbers, negation, exceptions, source relationships | Use the summary to locate source text and add fields or supporting passages |
| Correct material is retrieved but the consumer cannot use it | Format, placement, effective long-context capability, inference required | Change organization, granularity, interface, or consumer |
| Text extraction distorts complex pages or tables | Headers, regions, cross-page relations, visual cues | Preserve visual or structured input and map between views |
| External sources conflict | Original provenance, times, definitions, objects, scope | Consolidate copies, identify versions, retain disagreement, and limit the claim |
| Citations exist but important claims lack support | Exact supporting passage, conditions, coverage of claims | Revise evidence organization, distinguish fact from inference, and check the result |
| Additional calls are costly with little end-to-end gain | Independent contribution, reading cost, relevant request subset | Narrow use conditions, change the input form, or keep the direct route |
| Current observations cannot distinguish consequential cases | Whether an allowed measurement supplies new information | Add the observation and hand off subsequent selection or action design |
| A source or tool is frequently unavailable | Status, recoverability, deadline, alternate sources | Define missingness handling, an alternative input, or another delivery route |

These changes are candidates suggested by the finding. Where cause and benefit are established, make the local change directly.

### 15.3 Design the comparison around the outstanding decision

For a proposed source, assess the gap it fills and how much the consumer uses. For retrieval, assess how often the necessary evidence arrives. For compression, compare delivered quality, full cost, and the conditions lost. Compare the existing complete route with the new route as it would actually be deployed. Retrieval relevance, summary similarity, and input length characterize individual components. Adoption also requires evidence about delivery quality and total cost. Specify the hypotheses to distinguish, actual information conditions, and outcomes that would change the choice.

### 15.4 Refer a capability limit to the chapter that can resolve it

If information is accessible and the consumer uses it unreliably, use [Chapter VIII](../models/families.md) for model family and representation, IX for reuse or adaptation of an existing capability, and X for component responsibilities and interfaces. Use XI if downstream feedback should guide what an upstream component learns to supply.

Additional per-request reading, search, or checks belong in XIII. Choosing another responder, deferring to an expert, or changing delivery belongs in XIV. [Chapter XV](../deployment/sharing.md) handles changes in sharing and adaptation as object history accumulates. [Chapter XVI](../interaction/history.md) handles the next query, measurement, or environment-changing action chosen from current results. Pass the specific gap, current information, and available observation interfaces to that decision.

### 15.5 Close the decision when the available evidence supports it

The solution can be as small as adding one field or can combine several sources and representations. It is ready when it identifies an actionable choice, conditions of use, supporting evidence, necessary alternatives, and a way to resolve the consequential uncertainties. Keep evidence for availability, readability, and realized benefit distinct. Identify what an unconfirmed condition would change and where to establish it. Reopen the affected choice when source volume, consumer capability, or freshness requirements materially change.

## 16. Specify the information design and its interfaces

Deliver a design that identifies what to obtain for the current request, how it will be used, and which findings should reopen the decision.

### 16.1 Organize the design by the role of each input

For each information need, document the gap, source, acquisition route, transformation, consumer, and contribution to the result. Combine shared sources and interfaces while retaining conditions specific to the object, time, or purpose. Include the part supplied directly by current inputs and the quantities that remain for the model to estimate or a rule to calculate. For external content, state its incremental value and which judgment becomes weaker if the source fails. Across transformations, retain required relationships, source locations, and execution states. Provide enough detail to assess feasibility and cost before handing off implementation.

### 16.2 Specify the conditions for each source and input

| Design field | What the recipient needs to know |
| --- | --- |
| Judgment served | Which information gap does this fill, and which result does it affect? |
| Source and evidential role | Is this an existing input, observation, external record, derived calculation, or model inference? |
| Acquisition route | Which query, read, join, or measurement supplies it, and which prerequisites hold? |
| Object and scope | Which objects, relationships, record population, and access permissions apply? |
| Time and version | When did it occur, when was it available, when does it apply, and which version is read? |
| Form and granularity | Does the consumer receive fields, originals, related passages, structured content, summaries, or learned representations? |
| Relations and precision | Which units, order, conditions, exceptions, provenance, and details must survive? |
| Consumer | Which component reads it, and how do its interface and capabilities support use? |
| Traceability | How can a reviewer find the original, supporting location, and derivation? |
| Acquisition and missingness | How are complete, partial, unmatched, pending, failed, and conflicting results represented? |
| Latency, cost, and refresh | What does acquisition through use cost, and when should derivatives be refreshed? |
| Grounds for adoption | Which facts and benefits have been established, and which remain hypotheses? |
| Alternatives and triggers | What would justify changing the source, form, consumer, or delivery route? |

A short specification may suffice for one new field. Multiple sources require clearer interfaces and dependency records.

### 16.3 Record versions and the changes that would warrant redesign

Record corresponding source versions, query scope, consumer interface, and derived inputs. When one stage changes, identify the affected conditions and supporting evidence. Changes in update procedures, covered objects, record delays, consumer, context or modality interface, or requirements for precision, freshness, or evidence can warrant reconsideration. Routine refreshes can follow the established design. Reassess the choice when a change affects availability, meaning, usability, or overall benefit.

### 16.4 Hand off an information design that can support delivery

The design should explain what the result needs, what the source adds, how a live request obtains it, and how the next component uses the return. Specify how failures, insufficient content, and version changes are represented and handled. Tie changes in sources or organization to a task-relevant distinction, an available capability, and delivery quality and cost. This gives data preparation, component implementation, and validation a usable specification, and supplies the conditions for later computation, routing, adaptation, and sequential action.

## References

- Carbonell, J., & Goldstein, J. (1998). [The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf). SIGIR 1998.
- Chhikara, P., Khant, D., Aryan, S., Singh, T., & Yadav, D. (2025). [Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/abs/2504.19413). arXiv:2504.19413.
- Cho, J., Mahata, D., Irsoy, O., He, Y., & Bansal, M. (2024). [M3DocRAG: Multi-modal Retrieval is What You Need for Multi-page Multi-document Understanding](https://arxiv.org/abs/2411.04952). arXiv:2411.04952. Subsequently published as [M3DocVQA: Multi-modal Multi-page Multi-document Understanding](https://openaccess.thecvf.com/content/ICCV2025W/Findings/html/Cho_M3DocVQA_Multi-modal_Multi-page_Multi-document_Understanding_ICCVW_2025_paper.html) at ICCV Workshops 2025, pp. 6237–6247.
- Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A., Mody, A., Truitt, S., Metropolitansky, D., Ness, R. O., & Larson, J. (2024). [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130). arXiv:2404.16130 (v2, revised 2025).
- Fang, Y., Sun, T., Shi, Y., & Gu, X. (2025). [AttentionRAG: Attention-Guided Context Pruning in Retrieval-Augmented Generation](https://arxiv.org/abs/2503.10720). arXiv:2503.10720.
- Faysse, M., Sibille, H., Wu, T., Omrani, B., Viaud, G., Hudelot, C., & Colombo, P. (2025). [ColPali: Efficient Document Retrieval with Vision Language Models](https://proceedings.iclr.cc/paper_files/paper/2025/hash/99e9e141aafc314f76b0ca3dd66898b3-Abstract-Conference.html). ICLR 2025.
- Feast Developers (2026a). [Point-in-time joins](https://raw.githubusercontent.com/feast-dev/feast/master/docs/getting-started/concepts/point-in-time-joins.md). Feast main-branch documentation, consulted 2026-12-02.
- Feast Developers (2026b). [Feature retrieval](https://docs.feast.dev/getting-started/concepts/feature-retrieval). Feast documentation, consulted 2026-12-02.
- Feast Developers (2026c). [Online store](https://docs.feast.dev/getting-started/components/online-store). Feast documentation, consulted 2026-12-02.
- Formal, T., Piwowarski, B., & Clinchant, S. (2021). [SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking](https://doi.org/10.1145/3404835.3463098). SIGIR 2021, pp. 2288–2292. See the [author manuscript](https://arxiv.org/abs/2107.05720).
- Gao, L., Ma, X., Lin, J., & Callan, J. (2023). [Precise Zero-Shot Dense Retrieval without Relevance Labels](https://aclanthology.org/2023.acl-long.99/). ACL 2023, Long Papers, pp. 1762–1777.
- Gao, T., Yen, H., Yu, J., & Chen, D. (2023). [Enabling Large Language Models to Generate Text with Citations](https://aclanthology.org/2023.emnlp-main.398/). EMNLP 2023, pp. 6465–6488.
- Ge, T., Hu, J., Wang, L., Wang, X., Chen, S.-Q., & Wei, F. (2024). [In-context Autoencoder for Context Compression in a Large Language Model](https://proceedings.iclr.cc/paper_files/paper/2024/hash/0b276510ec2d3f6613a8b60c41ff0438-Abstract-Conference.html). ICLR 2024.
- Google Search Central (2026a). [Control your snippets in search results](https://developers.google.com/search/docs/appearance/snippet). Google documentation, consulted 2026-12-02.
- Google Search Central (2026b). [Ask Google to recrawl your URLs](https://developers.google.com/search/docs/crawling-indexing/ask-google-to-recrawl). Google documentation, consulted 2026-12-02.
- Gorishniy, Y., Rubachev, I., Kartashev, N., Shlenskii, D., Kotelnikov, A., & Babenko, A. (2024). [TabR: Tabular Deep Learning Meets Nearest Neighbors](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4ef594af0d9a519db8fb292452c461fa-Abstract-Conference.html). ICLR 2024.
- Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., & Fritz, M. (2023). [Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection](https://arxiv.org/abs/2302.12173). arXiv:2302.12173.
- Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., & Ginsburg, B. (2024). [RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654). COLM 2024.
- Jiang, H., Wu, Q., Lin, C.-Y., Yang, Y., & Qiu, L. (2023). [LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models](https://aclanthology.org/2023.emnlp-main.825/). EMNLP 2023, pages 13358–13376.
- Jiang, H., Wu, Q., Luo, X., Li, D., Lin, C.-Y., Yang, Y., & Qiu, L. (2024). [LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression](https://aclanthology.org/2024.acl-long.91/). ACL 2024, Volume 1: Long Papers, pages 1658–1677.
- Jiang, Z., Ma, X., & Chen, W. (2024). [LongRAG: Enhancing Retrieval-Augmented Generation with Long-context LLMs](https://arxiv.org/abs/2406.15319). arXiv:2406.15319.
- Joren, H., Zhang, J., Ferng, C.-S., Juan, D.-C., Taly, A., & Rashtchian, C. (2025). [Sufficient Context: A New Lens on Retrieval Augmented Generation Systems](https://proceedings.iclr.cc/paper_files/paper/2025/hash/33dffa2e3d2ab74a783d1a8c292f66d9-Abstract-Conference.html). ICLR 2025.
- Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., & Lewis, M. (2020). [Generalization through Memorization: Nearest Neighbor Language Models](https://iclr.cc/virtual_2020/poster_HklBjCEKvH.html). ICLR 2020. Author manuscript arXiv:1911.00172.
- Lee, K.-H., Chen, X., Furuta, H., Canny, J., & Fischer, I. (2024). [A Human-Inspired Reading Agent with Gist Memory of Very Long Contexts](https://proceedings.mlr.press/v235/lee24c.html). ICML 2024, PMLR 235:26396–26415.
- Lei, F., Chen, J., Ye, Y., Cao, R., Shin, D., Su, H., Suo, Z., Gao, H., Hu, W., Yin, P., Zhong, V., Xiong, C., Sun, R., Liu, Q., Wang, S. I., & Yu, T. (2025). [Spider 2.0: Evaluating Language Models on Real-World Enterprise Text-to-SQL Workflows](https://proceedings.iclr.cc/paper_files/paper/2025/hash/46c10f6c8ea5aa6f267bcdabcb123f97-Abstract-Conference.html). ICLR 2025.
- Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://papers.nips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html). NeurIPS 2020.
- Li, J., Hui, B., Qu, G., Yang, J., Li, B., Li, B., Wang, B., Qin, B., Geng, R., Huo, N., Zhou, X., Ma, C., Li, G., Chang, K. C. C., Huang, F., Cheng, R., & Li, Y. (2023). [Can LLM Already Serve as A Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs](https://papers.neurips.cc/paper_files/paper/2023/hash/83fc8fab1710363050bbd1d4b8cc0021-Abstract-Datasets_and_Benchmarks.html). NeurIPS 2023 Datasets and Benchmarks Track.
- Li, Z., Li, C., Zhang, M., Mei, Q., & Bendersky, M. (2024). [Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach](https://aclanthology.org/2024.emnlp-industry.66/). EMNLP 2024 Industry Track, pages 881–893.
- Liu, J., Shen, D., Zhang, Y., Dolan, B., Carin, L., & Chen, W. (2022). [What Makes Good In-Context Examples for GPT-3?](https://aclanthology.org/2022.deelio-1.10/). DeeLIO 2022: 3rd Workshop on Knowledge Extraction and Integration for Deep Learning Architectures, pages 100–114.
- Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). [Lost in the Middle: How Language Models Use Long Contexts](https://aclanthology.org/2024.tacl-1.9/). Transactions of the Association for Computational Linguistics, Volume 12, pages 157–173.
- Moreau, L., & Missier, P. (Eds.). (2013). [PROV-DM: The PROV Data Model](https://www.w3.org/TR/prov-dm/). W3C Recommendation, 2013-04-30.
- Nakano, R., Hilton, J., Balaji, S., Wu, J., Ouyang, L., Kim, C., Hesse, C., Jain, S., Kosaraju, V., Saunders, W., Jiang, X., Cobbe, K., Eloundou, T., Krueger, G., Button, K., Knight, M., Chess, B., & Schulman, J. (2021). [WebGPT: Browser-assisted question-answering with human feedback](https://arxiv.org/abs/2112.09332). arXiv:2112.09332 (v3, revised 2022).
- Packer, C., Wooders, S., Lin, K., Fang, V., Patil, S. G., Stoica, I., & Gonzalez, J. E. (2023). [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560). arXiv:2310.08560.
- Pan, Z., Wu, Q., Jiang, H., Xia, M., Luo, X., Zhang, J., Lin, Q., Rühle, V., Yang, Y., Lin, C.-Y., Zhao, H. V., Qiu, L., & Zhang, D. (2024). [LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression](https://aclanthology.org/2024.findings-acl.57/). Findings of ACL 2024, pages 963–981.
- Park, J. S., O’Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., & Bernstein, M. S. (2023). [Generative Agents: Interactive Simulacra of Human Behavior](https://doi.org/10.1145/3586183.3606763). UIST 2023. Author manuscript arXiv:2304.03442.
- Patil, S. G., Zhang, T., Wang, X., & Gonzalez, J. E. (2024). [Gorilla: Large Language Model Connected with Massive APIs](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e4c61f578ff07830f5c37378dd3ecb0d-Abstract-Conference.html). NeurIPS 2024, volume 37.
- PostgreSQL Global Development Group (2026). [PostgreSQL 18 Documentation: 13.2 Transaction Isolation](https://www.postgresql.org/docs/18/transaction-iso.html). PostgreSQL 18 documentation, consulted 2026-12-02.
- Robertson, S., & Zaragoza, H. (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019). *Foundations and Trends in Information Retrieval*.
- Rubin, O., Herzig, J., & Berant, J. (2022). [Learning To Retrieve Prompts for In-Context Learning](https://aclanthology.org/2022.naacl-main.191/). NAACL 2022, pages 2655–2671.
- Salemi, A., Mysore, S., Bendersky, M., & Zamani, H. (2024). [LaMP: When Large Language Models Meet Personalization](https://aclanthology.org/2024.acl-long.399/). ACL 2024, Volume 1: Long Papers, pages 7370–7392.
- Santhanam, K., Khattab, O., Saad-Falcon, J., Potts, C., & Zaharia, M. (2022). [ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction](https://aclanthology.org/2022.naacl-main.272/). NAACL 2022, pp. 3715–3734.
- Sarthi, P., Abdullah, S., Tuli, A., Khanna, S., Goldie, A., & Manning, C. D. (2024). [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8a2acd174940dbca361a6398a4f9df91-Abstract-Conference.html). ICLR 2024.
- Schick, T., Dwivedi-Yu, J., Dessi, R., Raileanu, R., Lomeli, M., Hambro, E., Zettlemoyer, L., Cancedda, N., & Scialom, T. (2023). [Toolformer: Language Models Can Teach Themselves to Use Tools](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html). NeurIPS 2023, volume 36.
- Taylor, B. N., & Kuyatt, C. E. (1994). [Guidelines for Evaluating and Expressing the Uncertainty of NIST Measurement Results](https://www.nist.gov/pml/nist-technical-note-1297/nist-guidelines-evaluating-and-expressing-uncertainty-nist-measurement). NIST Technical Note 1297, 1994 edition. NIST online documentation, consulted 2026-12-02.
- Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). [BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html). NeurIPS 2021 Datasets and Benchmarks Track.
- Wang, W., Dong, L., Cheng, H., Liu, X., Yan, X., Gao, J., & Wei, F. (2023). [Augmenting Language Models with Long-Term Memory](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ebd82705f44793b6f9ade5a669d0f0bf-Abstract-Conference.html). NeurIPS 2023, volume 36.
- Wu, D., Wang, H., Yu, W., Zhang, Y., Chang, K.-W., & Yu, D. (2025). [LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html). ICLR 2025.
- Xu, F., Shi, W., & Choi, E. (2024). [RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation](https://proceedings.iclr.cc/paper_files/paper/2024/hash/bda88ed2892f5e61c9a9bf215c566913-Abstract-Conference.html). ICLR 2024. Title follows the published PDF. The abstract page includes the additional word “Context.”
- Xu, W., Liang, Z., Mei, K., Gao, H., Tan, J., & Zhang, Y. (2025). [A-Mem: Agentic Memory for LLM Agents](https://proceedings.neurips.cc/paper_files/paper/2025/hash/19909c36f51abc4856b4560aff3d36d6-Abstract-Conference.html). NeurIPS 2025, volume 38.
- Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). ICLR 2023.
