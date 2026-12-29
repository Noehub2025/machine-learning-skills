# External, measured and generated observations

Chapter IV · [§§1–6](observations.md) · §§7–11 · [§§12–15](acquisition.md)

## 7. Discover, acquire, and link external information

Web resources provide channels for discovery and access. A language model can interpret source material, draw on prior knowledge, or suggest a new lead. An agent can conduct a sequence of searches, queries, and tool calls. These mechanisms can work alongside internal systems, partners, human collection, and fixed programs. Decide what information is needed, how to obtain it, and which use it supports.

### 7.1 Choose external sources according to what they contribute

| Intended use | What to obtain | Principal conditions |
|---|---|---|
| **Training cases from additional objects** | Compatible inputs and usable outcomes, or records explicitly intended for auxiliary learning | Population, task meaning, and measurement process suit the proposed use |
| **Inputs or histories for a current object** | External records at object, event, or time level | Reliable correspondence, availability before prediction, and incremental information |
| **Outcomes for a current object** | Traceable events, results, or later states | Identity, recording mechanism, and outcome window support supervision |
| **Shared environmental context** | Source-, group-, time-, or location-specific information | The applicable unit and scope are known, and the information is available by the required time and in the version applicable then |
| **Semantics, relations, or domain knowledge** | Definitions, descriptions, attribute relationships, mechanisms, or model estimates | Established provenance and scope, with distinct uses for documented content and estimates |
| **Reference and calibration** | Reliable measurements, reviewed samples, overlapping objects, or population statistics | Meaning, precision, and coverage suit the comparison |
| **Unlabeled or paired material** | Documents, images, audio, code, trajectories, and their correspondences | Coverage relevant to the target capability and a defined learning use |
| **An account of how records arose** | Data dictionaries, collection and processing rules, source boundaries, and revisions | Matches the source, version, and period actually used |

Possible sources include other internal systems, partners, public data, commercial interfaces, archives, knowledge bases, existing models, and measurement channels. A single source can provide object records, documentation explaining them, and leads to other sources. Compare sources on the content and terms they can actually supply.

### 7.2 Turn an information need into a search and acquisition trial

Search online when others may already have recorded the target information, when documentation can supply missing context, or when there may be a cheaper way to acquire it. The task mechanism can guide initial searches. Model results and error analysis can narrow them later. Specify objects, variables, relations, time, and applicable environment before choosing an entry point.

| Information sought | Where to look | What to test |
|---|---|---|
| **Linkable facts and records** | Open data catalogs, public databases, knowledge bases or graphs, and accessible application programming interfaces | Definitions, identifiers, coverage, historical versions, and updates |
| **Object information in unstructured material** | Pages, tables, documents, images, audio, and accompanying descriptions | Presence of the required content and whether extraction preserves distinctions |
| **Past states and change processes** | Snapshots, archives, version histories, public events, and time series | Reconstruction of the required time and the effects of delays and revisions |
| **Knowledge needed to interpret observations** | Publisher documentation, specifications, research, code repositories, and dataset descriptions | Applicability of definitions, rules, and mechanisms to the actual objects, versions, and recording process |
| **Domain-relevant learning material** | Specialist corpora, public datasets, documents, code, paired records, and multimodal material | Composition, coverage, correspondence, and subsequent learning use |

Combine keywords, structured filters, semantic retrieval, and multilingual terms where appropriate. Inspect a few records from the most promising source, then follow its documentation, citations, and shared identifiers. A large language model (LLM) can suggest synonyms, reformulate queries, or identify publishers. Revise the search using what those queries actually return.

Follow leads to the original page, file, or interface. Retain the content, source, publication time, or version. For historical use, first try obtaining the version from the required period. WebTables illustrates discovery and extraction of relational data from web tables for search and integration ([Cafarella et al., 2008](https://turing.cs.washington.edu/papers/webtables_vldb08.pdf)). Evaluate actual content, target-object coverage, extraction and linkage effort, and continued availability. Limited results may warrant different terms, languages, entry points, or levels of source detail. A search describes what was found within its scope.

### 7.3 Use a language model to extract observations from existing material

Model-assisted extraction is a candidate when relevant material exists in prose, tables, or heterogeneous formats. Specify the attributes, relationships, events, numbers, units, times, objects, and qualifications that must survive. A model can extract named fields and return supporting passages, or first identify entities, events, and relationships for later linkage. ExtractGPT studied attribute-value extraction from unstructured product descriptions and the roles of task instructions and examples ([Brinkmann et al., 2025](https://link.springer.com/chapter/10.1007/978-3-031-78090-5_4)).

Models can also interpret fields, propose schema correspondences, match entities, transform records, or estimate missing values ([Narayan et al., 2022](https://www.vldb.org/pvldb/vol16/p738-narayan.pdf)). Here the decision is whether extraction makes a source usable. Data preparation determines the extraction and linkage implementation.

Compare the information actually present, the distinctions retained after extraction, and the review effort required for acceptable quality. Stable formats and clear rules favor testing a fixed parser. Diverse language, changing formats, or limited labeled examples can favor testing a model. Possible gains include broader coverage, lower setup costs, and faster integration. Recurring costs include calls, quality checks, updates, and correction. Compare any existing specialist extractor with a general model. For stable high-volume work, also assess the setup cost and per-record cost of adapting a specialist model.

Scans, audio, and video may require recognition, localization, and multimodal interpretation. Retain the source position or time span. Link original passages to extracted values. Distinguish absence from ambiguity, failed extraction, and model-supplied estimates. Check that negation, conditions, and time limits survive structuring. Values inferred across passages or inferred despite missing source information require a record of their evidence and derivation ([§7.4](#74-use-model-knowledge-for-descriptions-estimates-and-acquisition-hypotheses)).

### 7.4 Use model knowledge for descriptions, estimates, and acquisition hypotheses

A pretrained language model can supply some relational knowledge in response to a query. The extent varies by relation and prompt ([Petroni et al., 2019](https://aclanthology.org/D19-1250/)). Assess the actual model for the intended use.

- **Semantic or domain description.** Add meanings, relationships, or background that connect an observation to task-relevant distinctions.
- **Candidate attributes, relationships, or latent-state estimates.** When direct material is scarce, retain the inputs, prior knowledge, and conditions behind the estimate.
- **Guidance for further observation.** Suggest a variable, source, mechanism, or measurement that could reveal missing information.

Judge a search lead by whether it locates useful material, a description or estimate by its meaning, stability, and incremental task value, and a proposed measurement by whether it reveals the missing distinction. For time-sensitive facts, favor a dated or versioned external source. For stable definitions and relations, compare direct documentation, model knowledge, and their combination.

Preserve the original missingness indicator, generation conditions, and available supporting material. Use known attributes, paired observations, or task comparisons to identify where estimates are useful. A claim about a current object can motivate a search or measurement of that object. Gains can come from external pretrained knowledge or from expressing the original inputs more usefully. Compare external access, model-supplied information, revised representation, and their combinations, including continuing call and update costs. If the model output is an answer, judgment, or rating to be learned, use the teacher definition in [Chapter I](../formulation/targets.md) and the supervision design in [Chapter V](supervision.md). Training-only material has its own handoff.

### 7.5 Use agents for acquisition that depends on intermediate results

An agent here is a system that chooses its next search, reading, query, or execution step using earlier results and an allowed set of tools. A fixed workflow can handle multistep querying and linkage when the sources and steps are known. Consider an agent when the next action depends on interpreting open-ended content, an unfamiliar source, or a response whose cases are expensive to anticipate and maintain in rules. ReAct demonstrates how interleaving model reasoning with external actions can acquire information from a knowledge base or environment ([Yao et al., 2023](https://arxiv.org/abs/2210.03629)).

A workflow may discover a source, locate its original material, choose query parameters, read the response, link objects, identify a gap, and search again. A model can propose a program, query, or configuration for an approved database, tool, simulator, or environment. Record the actual response. An identifier, state, or error returned by one step can determine the next.

Specify whether the agent supplies a source list, attributed records, object matches, execution results, failure states, or an interaction trace for learning. Preserve actual calls, parameters, raw responses, and return times, with links from processed records to their sources. [Section 11.6](#116-distinguish-authored-trajectories-executed-interactions-and-judgments-of-success) distinguishes a model-written account, real execution, simulated execution, and a quality judgment. Compare usable yield, source coverage, human effort, and end-to-end cost against the calls, variable latency, access failures, error propagation, and maintenance the agent introduces. Automate stable, repeatable steps with a fixed program where economical. Reserve adaptive steps for decisions that benefit from semantic interpretation or a change of path.

Establish what the source can supply, which tools may access it, and what acquisition costs. For offline collection, these findings determine whether the source can supply the dataset. For a prediction that needs the source at deployment, use [Chapter XII, §2](../inference/retrieval.md#2-choose-a-source-and-an-input-form-for-the-specific-gap) to choose what to request and how to present it to the model. If the first response determines whether another observation is worth its cost, use [Chapter XVI, §5](../interaction/information.md#5-decide-whether-one-additional-observation-is-worthwhile). If it determines which query or measurement to try next, use [Chapter XVI, §6](../interaction/information.md#6-select-further-queries-and-measurements-using-feedback).

### 7.6 Compare human, programmed, model-assisted, and adaptive acquisition

| Arrangement | When to consider it | Benefits and costs |
|---|---|---|
| **Human search and organization** | Few cases, expert interpretation, or an information need still being defined | Flexible interpretation and revision of the question. Account for recurring labor and throughput. |
| **Fixed interfaces, queries, and parsers** | Stable source, fields, and access path at high volume | Reusable, batchable, and cost-controllable. Requires setup and adaptation to source changes. |
| **Model-assisted reading or enrichment in a fixed workflow** | Variable expression but a known goal and sequence of steps | Reuses language and domain capabilities. Requires calls, verification, and version maintenance. |
| **An agent that adapts its next step** | Open-ended responses change the source, path, or subsequent action and fixed rules are costly | Extends the range of processes handled and reduces stepwise human effort. Adds failures, calls, and variable delays. |
| **A combination** | Stable operations, semantic judgments, and exceptional cases have different requirements | Program batch operations and assign necessary judgments to models or people. Specify each step's output and correspondence. |

Compare usable content, target coverage, completion rate, cost, and delay on a small trial. Cheap calls with expensive review or wider agent coverage with excessive latency may favor another division of work, offline prefetching, or a different use. Once value is established and operations stabilize, compare fixed procedures, caching, and batching.

### 7.7 Verify measurements and populations behind shared field names

Compare definitions, units, devices, workflows, inclusion rules, outcome definitions, time windows, and versions. A shared name suggests a correspondence to verify. Paired measurements on common objects, target samples with known coverage, source documentation, and raw records can reveal differences. If overlap occurs only under certain conditions, restrict calibration claims to that range.

Small, well-characterized differences can support direct pooling. When differences depend on known conditions, retain those conditions. Different outcome meanings or task relationships require a justified conversion or a different use. Selecting a source and choosing a domain-adaptation method are separate decisions.

### 7.8 Include linkage quality in the value of a source

Linkage may use a persistent identifier, controlled crosswalk, deterministic rules, probabilistic matching, or human verification. The Fellegi–Sunter framework scores a comparison pattern by its likelihood under a true match relative to a nonmatch. With conditionally independent comparison fields given match status, field-level log likelihood ratios add. For binary agreement, a field contributes $\log(m/u)$ when it agrees and $\log[(1-m)/(1-u)]$ when it disagrees. Here $m$ and $u$ denote its agreement probabilities for matched and unmatched pairs. Two thresholds can separate matches, nonmatches, and cases for review ([Fellegi and Sunter, 1969](https://doi.org/10.1080/01621459.1969.10501049)). Specify the correspondence the task requires. Data preparation owns the matching implementation.

Examine false matches, missed matches, duplicate mappings, and the distribution of unmatched objects. A query may return nothing because the source never recorded the event or because linkage failed. Preserve the process information that distinguishes those states. The consequences of linkage error depend on both the linkage mechanism and the analysis ([Harron et al., 2017](https://doi.org/10.1093/ije/dyx177)). For hard-to-match objects, compare collecting more linkage fields, acquiring a reference, changing sources, linking at a coarser level, or preserving uncertainty about the match.

### 7.9 Retain provenance for overlap and shared upstream sources

Different datasets or services can reuse objects, documents, measurements, generators, or annotators. Track these relationships to distinguish incremental coverage from repackaging and shared bias. Compare unique content, original sources, and generation mechanisms. Make the dependencies relevant to independent verification available to validation design.

For model-assisted acquisition, retain original retrieved material and the reading or generation model and processing versions. Pages may quote the same primary source. Repeated model calls can draw on the same knowledge under similar conditions. Determine what genuinely new coverage, interpretation, or estimate each adds. DataComp compared ways of constructing multimodal training data within controlled training settings, illustrating the importance of sources, filtering, and pairing quality ([Gadre et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/56332d41d55ad7ad8024aac625881be7-Abstract-Datasets_and_Benchmarks.html)). Choose source, content, and acquisition conditions here. Later chapters handle filtering, allocation, and training mixtures.

### 7.10 Choose among local copies, queries, and computation at the source

Bulk acquisition and local copies support repeatability and frequent access but require storage, versioning, and updates. Queries at the point of use suit current information or selective access but introduce latency, availability, coverage, and response-version dependencies. Computation at the source is an option when raw records cannot be pooled but aggregation or joint learning is allowed. Establish compatible tasks, participant access, compute, communication, and coverage among actual participants.

Federated learning provides a mechanism for learning from decentralized data ([McMahan et al., 2017](https://proceedings.mlr.press/v54/mcmahan17a.html)). If records need object-level linkage or features from multiple participants, define the matching and computation interfaces as well. Specialist design handles federated, distributed, and privacy-preserving implementations.

### 7.11 Compare usable yield after retrieval, extraction, and linkage

Estimate the share of nominal records that can be found and obtained, read or extracted, interpreted compatibly, linked, placed at the right time, and used for the target purpose. Multiply **conditional** pass rates along the actual path. If 80% are obtained, 90% of those are readable, 60% of the readable records link, and 70% of those meet the time requirement, about 30% of the original records remain. Concentrated losses in one group can make its coverage much poorer than the overall yield suggests. Distinguish a missed retrieval, denied or failed access, an unrecorded event, extraction failure, and linkage failure.

A source may add a small but decisive piece of information or many compatible cases. Count purchase or setup, interpretation, linkage, versions, continuing service, and replacement if access ends. If discovery limits yield, change queries or sources. If interpretation limits it, compare parsers, models, and human review. If identity or timing prevents use, improve correspondence or revise the granularity. When the available source provides context or an estimate but the task requires a measurement of the current object, include a source capable of that measurement.

Refer training outcomes or feedback to [Chapter V](supervision.md) and auxiliary material to [Chapter VII](pretext.md). Compatible examples that meet the primary-task definition can enter its modeling procedure directly. A dependable source with sufficient benefit can become a runtime input. Uncertain correspondence or semantics may instead justify obtaining a diagnostic reference first.

## 8. Add or improve measurements to obtain complementary information

Decide whether to add information or improve the precision, timing, or reliability of information already measured. Specify how it will be obtained.

### 8.1 Work back from the states the decision must distinguish

A new measurement can separate states the current inputs merge, measure the target quantity more directly, fill a temporal, spatial, or modality gap, correct error, or provide a fallback when a source fails. Compare expansion with existing observations, another variable or modality, better single-measurement precision, synchronization, repeated measurements, reference observations, and selective acquisition of costly information. A direct measure often has a clearer interpretation but may be expensive, slow, or available for only some cases. A proxy may be cheaper, faster, or more scalable. Establish when it tracks the intended quantity. Compare task information, reliability, timing, and continuing cost.

### 8.2 Assess the conditional value of information for the final decision

Evaluate an additional measurement relative to what is already observed. Predictive association, reduced uncertainty, or correlation with another field becomes meaningful for acquisition through its effect on the task. Let $X=x$ denote current information, $Y$ the unknown outcome, $a$ an admissible answer or decision, and $L(a,Y)$ the task loss. Suppose that measuring $Z$ reveals information while leaving the outcome-generating process and feasible action set unchanged. Before charging for acquisition, its ideal expected value is

$$
V(Z\mid x)=\inf_a\mathbb E[L(a,Y)\mid X=x]
-\mathbb E_{Z\mid x}\left[\inf_a\mathbb E[L(a,Y)\mid X=x,Z]\right].
$$

The first term is the best expected loss before measuring. The second allows the action to depend on the result. The difference is nonnegative whenever the risks are well-defined, since a decision maker can ignore the measurement. It is zero if an action optimal before measurement remains optimal for almost every possible result. Even a strong association with the outcome can have no decision value under that loss. Assess distinctions that affect the loss, condition on the information already available, and average over the measurement outcomes that could occur.

A practical system must estimate and use the information and bear the cost of acquisition, failures, and delay. Compare achievable outcomes. If quality, latency, energy, and other costs cannot reasonably be expressed in the same unit, compare candidates within the relevant constraints. If measuring or waiting changes the state, feasible actions, or outcomes, model the whole process ([§9](#9-obtain-observations-through-permitted-experiments-and-interaction)). Entropy measures can help screen candidates. The adoption decision rests on task loss.

### 8.3 Compare complementary, redundant, synergistic, and substitute observations

| Relationship | Candidate design | Main trade-off |
|---|---|---|
| **An observation adds task information beyond current inputs** | Add a variable, modality, view, or history and preserve correspondence | Better discrimination at the cost of acquisition, linkage, synchronization, and use |
| **Sources measure similar content but fail or err differently** | Measure jointly, cross-calibrate, or substitute conditionally | Greater reliability if errors and failures do not share a dominant cause |
| **A distinction arises only when several observations are present** | Acquire and compare feasible combinations | Exploits synergy but requires joint coverage, pairing, and a budget for the combination |
| **The new feature mainly reexpresses current information** | Compare original inputs, derived representations, and estimates | Can make information easier to use, with processing and modeling costs |
| **A high-quality observation is affordable or available only in certain conditions** | Use it selectively, for reference, or only during training | Limits average cost but requires a way to identify eligible cases and operate without it |

Multimodal information decomposition distinguishes redundant, unique, and synergistic information about a target and distinguishes interactions present in the data from those exploited by a model ([Liang et al., 2023](https://arxiv.org/abs/2302.12247)). Compare individual inputs and combinations. Estimates of these quantities depend on data and model assumptions.

A deterministic transformation of current inputs changes representation or ease of computation. A model estimate can introduce a learned prior and its uncertainty. If the computation queries external records, list those responses as an additional source. This distinction identifies whether to improve the use of current data or obtain new observations of the instance.

### 8.4 Establish pairing and availability for each modality combination

For text, images, audio, sensors, or another modality, establish which object, time, or state it describes and how it aligns with existing inputs. Exact synchronization, loose object-level pairing, common environmental context, and unpaired samples support different learning tasks. Compare improving one modality, using several together at deployment, acquiring an extra modality selectively, and using it for training or reference only. Record actual availability and cost for each.

Capacity, overfitting, and differences in learning dynamics between modalities affected fusion in the classification settings studied by [Wang et al. (2020)](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_What_Makes_Training_Multi-Modal_Classification_Networks_Hard_CVPR_2020_paper.html). If a modality brings no measured gain, examine complementarity, pairing, acquisition rate, sample composition, and the model's ability to use it before changing sources, interfaces, or models.

### 8.5 Choose history length, sampling rate, resolution, and synchronization separately

History length determines how far back the system can look. Sampling rate limits how rapidly changing signals can be resolved. Aggregation windows govern retained process detail, spatial resolution limits local distinctions, numerical precision limits representable differences, and synchronization determines whether sources describe the same state.

Use relevant time and length scales to propose alternatives. Slowly varying quantities may favor longer histories at coarse resolution. Fast or local changes may require denser sampling, finer resolution, or more precise synchronization. Multiple scales can justify distant summaries and recent detail. Finer records allow later aggregation and diagnosis but add volume, processing, and potentially irrelevant variation. Evaluate noise under the actual device, sampling, and aggregation procedure. Interpolation, upsampling, and reconstruction from coarse data produce estimates. If finer detail requires new observational evidence, change the measurement.

For reconstruction arguments, state the bandwidth, sensor response, and assumptions. For an ideally band-limited signal with no frequency component at or above $W$, uniform spacing of $1/(2W)$ suffices for exact reconstruction from the full sample sequence. A sinusoid exactly at the band edge can give identical samples at different phases. Noise, finite windows, and the distinctions a prediction needs determine practical granularity ([Shannon, 1949](https://doi.org/10.1109/JRPROC.1949.232969)).

### 8.6 Choose among repetition, precision, and calibration

Repeated measurements can estimate variability or improve precision if the underlying quantity remains stable. When the state changes materially, treat measurements as observations of distinct states. For unbiased measurements of a stable value with independent, equal-variance errors, the mean of $n$ measurements has error variance $\sigma^2/n$. With equal pairwise error correlation $\rho$, it is $\sigma^2[1/n+(1-1/n)\rho]$. For fixed positive $\rho$, the limiting variance is $\rho\sigma^2$. At $\rho=0.3$, increasing repetitions cannot reduce variance below 30% of the single-measurement variance. Averaging also leaves a shared bias intact.

When precision differs across sources or batches, compare selecting a higher-quality source, combining according to reliability, or improving lower-quality measurements before repeating them. Correlated error, drift, and common bias can justify a different method, an independent view, or a reliable reference for calibration. Measurement uncertainty depends on random variation, systematic effects, and correlations ([JCGM, 2008](https://www.bipm.org/en/doi/10.59161/jcgm100-2008e)).

Retain raw or calibrated values as needed, with instrument or source, calibration version, validity range, quality indicators, and justified measurement uncertainty. Distinguish this uncertainty from uncertainty in the final prediction. Saturation, detection limits, truncation, and interval measurements convey information. Retain their bounds and status for input or supervision design.

### 8.7 Design for missing, late, and failed measurements

Where evidence permits, distinguish a measurement never requested, failed, pending, inapplicable, out of range, outside source coverage, or lost. Record request and response times, last observation, failure reason, and source version. Missingness indicators and time since observation can carry predictive information, as in [Che et al. (2018)](https://www.nature.com/articles/s41598-018-24271-9). Document the measurement policy they reflect and reassess them after changes to requests or equipment.

Compare improving acquisition success, supporting variable input combinations, adding fallback sources, and conditionally remeasuring. Assess quality and end-to-end cost where each combination actually occurs. Keeping only complete records can change the population covered. If observation depends on an unobserved value or outcome, determine which unmeasured cases can be characterized from the measured cases. Obtain reference observations, recover request and failure mechanisms, or restrict use to supported conditions. Predicting under the current missingness pattern and predicting the effect of changing the measurement policy require different evidence.

### 8.8 Compare fixed, bundled, and sequential acquisition

Selective acquisition is worth considering when identifiable conditions concentrate the benefit, measurements are costly or slow, and deadlines permit further observation.

| Arrangement | Conditions favoring it | Benefit and cost |
|---|---|---|
| **Fixed basic measurements** | Stable information needs and a predictable deadline | A simple interface, possibly excessive acquisition for some cases |
| **Basic measurements plus predefined bundles** | Additional observations share acquisition procedures or setup costs | Controllable conditions and cost, with possible redundancy within bundles |
| **Parallel requests** | Serial waiting is costly and several measurements may be useful | Shorter elapsed time but more measurements and higher average cost |
| **Sequential acquisition conditional on results** | A result changes the value of the next measurement and round-trip times are acceptable | Can reduce average volume but requires a selection policy and state management |
| **Prefetching and caching** | Demand can be anticipated and observations remain valid | Reduces response time. Maintaining freshness and acquiring unused records incur cost. |

EDDI selects the next variable using expected information gain about the target ([Ma et al., 2019](https://proceedings.mlr.press/v97/ma19c.html)). Other methods combine prediction loss and acquisition cost in the objective ([Janisch et al., 2019](https://ojs.aaai.org/index.php/AAAI/article/view/4287)). Establish the acquisition capability and evidence here. Per-instance selection, policy learning, and stopping belong to runtime interaction design.

Specify what can be requested and in which bundles, the cost structure, return times, measurement quality, failure states, and the information remaining without the result. An information-gain calculation requires a credible conditional distribution for candidate measurements. Nonrandom missingness or evolving states require an account of their mechanisms in the model and its reference comparison. If historical records lack particular combinations or their feedback, arrange new measurements or justify the assumptions used to infer their value.

### 8.9 Define the use of training-only information

Expensive measurements, full states, and expert judgments may be acquired only for training or reference. Learning using privileged information studies settings in which a learner receives richer information during training than at deployment ([Vapnik and Izmailov, 2015](https://www.jmlr.org/papers/v16/vapnik15b.html)). This can improve how the model learns relationships supported by deployment inputs. If a state can be identified only by measuring each new object, specify how deployment will measure it or how the system will act under residual uncertainty. Decide here whether the extra material is worth acquiring and how to pair and retain it. Chapters I and VII determine the teacher, auxiliary task, transfer mechanism, and learning target.

### 8.10 Decide whether to adopt a measurement

Compare candidates on common objects, target conditions, and prediction deadlines. Separate additional information from changes in sample composition or measurement quality. When few objects receive the new observation, state which conditions the evidence covers and what expansion would require.

Adoption depends on task loss, benefits in important conditions, reliable model use, acquisition success, latency, and total cost. If a high-quality reference suggests potential but actual measurements underperform, inspect precision, synchronization, availability, and the interface. If useful information reaches the model but is underused, revisit model design. If benefit remains low under appropriate conditions and a credible implementation, pursue a more valuable observation.

## 9. Obtain observations through permitted experiments and interaction

Consider changing how data arise when passive recording cannot supply a necessary distinction. Choose an executable design whose observations have an interpretable relationship to the comparison.

### 9.1 Choose an acquisition mechanism for the missing comparison

An experiment may help when key factors always vary together in natural records, alternative actions have unknown consequences, critical states rarely occur, measurement or mechanism accuracy needs a controlled comparison, or the system reaches states absent from previous logs. Identify what is presently indistinguishable. Reuse existing data where they already support the comparison.

| Acquisition method | Suitable conditions | Benefit and cost |
|---|---|---|
| **Add measurements to the existing process** | Relevant states already occur but are poorly observed | More process information, with measurement and synchronization costs and possible effects of observation |
| **Begin prospective recording of actual behavior** | Pre-action conditions, execution, and follow-up can be recorded consistently | More interpretable logs and additional future uses. Requires waiting, and action coverage still follows the operating policy. |
| **Change designated conditions under control** | Relevant factors can be manipulated and other conditions and outcomes recorded | Direct comparison of responses, with execution costs and possible differences from ordinary use |
| **Randomly assign permitted conditions or actions** | Assignment is allowed and assignment and outcomes can be recorded | A basis for comparing assigned conditions. Account for deviations, missing outcomes, and interference. |
| **Use a test bench, sandbox, or resettable environment** | Its relation to the intended task is defined | Repetition, branching, and failure traces become accessible. Establish what transfers to the real environment. |

### 9.2 Specify eligibility, intervention, and outcome window

Specify eligibility, time zero, conditions or strategies compared, assignment, what was executed, outcome definition, follow-up duration, and criteria for withdrawal. The target trial framework separates these elements and helps align the intended comparison with the observations available ([Hernán and Robins, 2016](https://doi.org/10.1093/aje/kwv254)).

Changing one factor, changing several together, and estimating interactions require different combinations. Use the response of interest to decide which variables to record, which conditions to hold fixed, and which to vary. Validation design determines experimental design, sample size, and evidentiary strength. [Chapter VI](allocation.md) prioritizes experiments by round. If an experiment alters behavior, available actions, or subsequent states, record the intervening process. Set the outcome window according to onset, maturity, and possible delayed effects.

### 9.3 Choose individual, group, and temporal arrangements according to the scope of effects

Objects may share resources or affect one another. An action in one period may affect the next. Reuse the scope established in [Chapter III](../formulation/joint.md) and record shared conditions and other relevant actors' actions. Compare intervention by individual, group, site, batch, or time period. When switching conditions, record state recovery, carryover, and environmental change. Larger intervention units alter the number of independent comparisons, cost, and time required. Match the unit to the scope of the effect.

In multistep tasks, early actions change the states subsequently observed. Record histories, actions, transitions, termination, and which conditions made a state reachable. Initial inputs alone cannot explain the later observation process.

### 9.4 Preserve support for action comparisons in the logs

A deterministic policy supplies experience on its executed path. Known exploration can cover alternatives. Logs from several policies may add states and actions if their conditions and versions remain identifiable. Assess support jointly by context and action. For discrete actions, establish whether the action could actually be taken in the relevant conditions. For continuous actions, inspect local support around the actions of interest. For multistep policies, also inspect later histories and states. Very low selection probabilities offer little empirical precision even when theoretical support exists.

Offline evaluation and learning from logged bandit feedback depend on the logging mechanism and the feedback obtained ([Li et al., 2011](https://arxiv.org/abs/1003.5956); [Swaminathan and Joachims, 2015](https://proceedings.mlr.press/v37/swaminathan15.html)). In Li et al.'s replay evaluation with uniform random logging among $K$ available actions, an event is retained when its logged action agrees with the evaluated policy's choice. With constant $K$, roughly $1/K$ of events match on average. Establish which logs or new observations can support the intended comparison. Chapters I and V cover estimation and learning from them.

For a list or joint action, distinguish the probability of the whole action from probabilities for individual components. If filters, human overrides, rejected tool calls, or retries affect execution, retain the original assignment and the actual process.

### 9.5 Distinguish comparability, random assignment, and actual execution

Historical action choice can depend on unrecorded conditions. Compare measuring them, obtaining another source with defensible comparability, and introducing a permitted controlled comparison. Randomization supports comparison by assignment. Deviations from assignment, selective withdrawal, and missing outcomes still need to be recorded and addressed. A natural experiment or another identification strategy can supply evidence within its stated scope. [Chapter I](../formulation/targets.md) and specialist research address the identification assumptions. Specify whether the source is intended for description, prediction, policy comparison, or the effect of an action. The intended claim determines when additional observations are necessary.

### 9.6 Distinguish historical replay, new execution, and simulated branches

Historical replay reuses realized states, actions, and feedback. Its scope for comparing new behavior depends on the logging mechanism and the task. Re-execution in a real environment generates a new observation. Record the environment version, current conditions, and actual response. A simulated replay or branch yields outcomes under the simulator's mechanism, whose applicability is assessed in [§10](#10-obtain-observations-from-simulators-and-mechanistic-models).

These approaches can form successive stages. Historical evidence locates the gap, a controllable environment supplies relevant states, and real observations test consequential discrepancies. Identify what each stage adds and include reset, execution, failure, and feedback delays in its cost.

### 9.7 Collect the processes the system actually encounters

People, earlier models, policies, or agents can generate interaction records in permitted environments. Choose according to reachable states, available actions, and whether the record captures failures, recoveries, refusals, and early termination. Retaining only successful traces changes the range of states available for learning. Preserve raw traces and selection reasons where needed, then construct supervision or allocate training exposure for the intended use. Chapters V and VI address expert judgments and state prioritization.

If system actions change the future data source, document collection conditions before and after each policy update. Design new interactions for a specific task capability, accounting for execution cost, feedback delay, and permitted scope.

## 10. Obtain observations from simulators and mechanistic models

Identify which observations a mechanism or controlled environment can usefully supplement, what the simulation must preserve for that use, and how real evidence will establish its domain of validity.

### 10.1 Specify the simulator's contribution

Analytical models, physical or numerical solvers, discrete-event systems, renderers, rule-based environments, and learned surrogates can all serve as sources, individually or together.

| Simulation use | What it must preserve | Benefit and cost |
|---|---|---|
| **Generate inputs or observation variation** | Task-relevant content, measurement process, and admissible variation | Controllable observations at scale. Check observation discrepancy and real-world coverage. |
| **Expose internal state or dense information** | Correspondence of internal state with visible inputs | Access to expensive auxiliary evidence. Establish its meaning and correspondence to the real system. |
| **Generate trajectories** | Transitions, action interface, delay, partial observability, and termination | Repeatable practice and broader state coverage. Check accumulating errors and long-horizon consistency. |
| **Compare actions or designs** | Consequence-generating mechanisms, constraints, and target quantities | Lower real experimentation cost. Consequential rankings, costs, and risks require real-world evidence. |
| **Construct failures or extreme conditions** | Failure mechanism, joint conditions, and feedback | Rare-state coverage. Distinguish training exposure from real frequency. |
| **Replace expensive computation** | The target definition, input domain, and required accuracy | Less computation, with high-fidelity reference and error-control requirements |

Choose fidelity by use. Appearance learning may warrant investment in the observation process. Action evaluation requires the dynamics responsible for consequences. Long-running behavior needs credible transitions and bounded error over the relevant horizon.

### 10.2 Design the mechanism, scenarios, and observation interface separately

Specify the equations or rules, object composition, responses, unknown parameters, and approximations. Then specify the initial conditions, disturbances, actions, noise, rare cases, and joint variation in the scenario distribution. Finally, specify what the deployed model would see, including measurements, images, histories, delays, missing values, and processing.

An observation mismatch can call for better sensing or rendering. A response mismatch calls for examination of the mechanism and parameters. Missing conditions call for wider scenario coverage. Store full internal state separately from deployment-visible inputs. Internal state may serve as a reference, supervision, or training-only information under Chapters V and VII.

### 10.3 Distinguish implementation verification, calibration, and real-world validation

Verification establishes whether the program implements the intended mechanism. Calibration uses real observations to estimate parameters or discrepancy. Validation asks whether predictions, action comparisons, or generated inputs are sufficiently accurate in the conditions of interest.

Distinguish parameter uncertainty, missing mechanisms, and measurement error. Parameter changes and model discrepancy can produce similar fits yet imply different physical interpretations and extrapolations ([Brynjarsdóttir and O’Hagan, 2014](https://www.tonyohagan.co.uk/academic/pdf/simmach.pdf)). Compare taking more discriminating real measurements, adding a mechanism, calibrating parameters, estimating an explicit discrepancy term, or narrowing the domain of use. A project requiring interpretable physical parameters needs stronger evidence about identifiability than one requiring only task predictions.

### 10.4 Compare calibration, domain randomization, and target adaptation

| Approach | When it is appropriate | Benefit and cost |
|---|---|---|
| **Calibrate near the target conditions** | Corresponding real observations exist and the target range is well defined | Better local agreement. Check correspondence, parameter uncertainty, and discrepancy. Parameter interpretation also requires identifiability. |
| **Randomize important factors** | Relevant factors and plausible ranges are known and adaptation to variation matters | Wider training coverage. Excessive ranges add learning burden. Omitted factors need other evidence. |
| **Update the simulation distribution from real executions** | Some real trajectories are affordable and simulation conditions are adjustable | Actual discrepancies guide improvement. Requires execution and behavioral coverage. |
| **Reuse simulation and adapt with target data** | Simulation provides relevant capabilities and target inputs or feedback are available | Reuses simulation investment, with target-data and adaptation requirements |
| **Combine complementary mechanisms** | Different sources are reliable for different conditions or variables | Broader information, with interface, discrepancy, and shared-bias checks |

[Tobin et al. (2017)](https://arxiv.org/abs/1703.06907) studied transfer through visual domain randomization. [Chebotar et al. (2019)](https://arxiv.org/abs/1810.05687) adjusted simulation parameter distributions using real executions. Specify the randomized factors, evidence for their ranges, their dependence, and the real conditions used to check the result.

### 10.5 Interpret scenario frequencies and joint variation

Some scenario distributions approximate real frequencies. Others deliberately oversample difficult, extreme, or discriminating conditions. Probability and population-risk claims need evidence for the real distribution. Training and stress-test frequencies retain their designed meaning. Objects, environments, actions, and measurements may depend on one another. Independent randomization can create infeasible combinations or change the task. Preserve dependencies and feasibility requirements established in [Chapter III](../formulation/joint.md). Visual realism, structural validity, correct dynamics, long-horizon consistency, and agreement with the task distribution each require evidence appropriate to the intended use.

### 10.6 Combine fidelity levels to obtain coverage and precision

Cheap approximations, detailed simulations, test benches, and real measurements may target the same quantity at different costs. Align object, condition, variable, and time definitions first. Determine which relevant variations lower-cost sources retain. Use them for broad coverage, pair them with higher-quality sources to calibrate important differences, or use cheaper models to reduce expensive calls.

Multifidelity Monte Carlo estimation exploits correlated variation across models to estimate a quantity defined by a designated high-fidelity model with less computation ([Peherstorfer et al., 2016](https://doi.org/10.1137/15M1046472)). Its relation to reality still depends on the high-fidelity model. Compare saved resources with the cost of establishing, pairing, assessing, and maintaining the sources. Reconsider a cheap source whose outputs track important variations in the reference poorly, whose systematic discrepancy is unstable, or whose price approaches that of the reference. [Chapter VI](allocation.md) determines call counts and proportions.

### 10.7 Preserve the provenance of surrogates, learned dynamics, and digital twins

For a surrogate of an expensive solver, record training conditions, target outputs, approximation error, and high-fidelity reference. For dynamics learned from historical trajectories, record state and action coverage under the original policies. New actions or long horizons require corresponding support and mechanistic evidence.

For a model linked continuously to a real object, specify which observations synchronize current state, update parameters, or revise the mechanism. Record update delays and which states remain inferred. These connections determine what a digital twin can actually observe. Updating state, correcting stable errors, and changing a mechanism require different real data. Preserve model and source versions. [Section 11](#11-construct-observations-through-augmentation-programs-and-generative-models) considers generative interactive environments.

### 10.8 Decide where to expand simulation

Establish that simulation supports the intended use in consequential real conditions. Compare the marginal benefit of more runs, improved mechanisms, and additional real observations. Errors tied to observation conditions suggest changing the observation interface. Errors after actions suggest revisiting the mechanism or calibration. Deterioration only on long trajectories suggests checking state coverage and accumulated error. Gains confined to simulation warrant reassessment of the task correspondence, source, and learning method.

Include development, assets, calibration, real execution, computation, and verification in the budget. A simulator may be adopted for a reliable subset of uses or for auxiliary practice, candidate scenarios, or pretraining while real evidence supports the final result.

## 11. Construct observations through augmentation, programs, and generative models

Choose how existing observations, rules, pretrained generators, and execution environments can supply useful inputs and scenarios. Make the origin of each part identifiable.

### 11.1 Choose the construction mechanism for the required variation

| Mechanism | When to consider it | Benefit and cost |
|---|---|---|
| **Known transformations or perturbations** | The admissible variation, measurement noise, or failure mechanism is understood | Low cost and clear effect. Preserve meaning and domain of validity. |
| **Recombination, reordering, or substitution** | Components and valid composition rules are known and combinations lack coverage | Broader structural coverage. Check compatibility and the resulting joint outcome. |
| **Grammar, rules, or procedural generation** | Input structure and execution rules can be specified | Control over scale, boundaries, and difficulty. Coverage depends on rules and templates. |
| **Scene generation and rendering** | Objects, geometry, materials, and observations can be constructed | Multiple views and internal states. Requires assets and evidence about observation discrepancy. |
| **Pretrained generation** | Existing models express the required semantics and variation | External priors and complex inputs, with generation, filtering, and checking costs |
| **Model-proposed configurations followed by execution** | The task maps to an allowed program, tool, or environment | Combines proposals with actual responses. Requires an execution interface and validity checks. |

Specify whether the missing variation concerns appearance, expression, structure, count, noise, missingness, failure, or combinations of conditions. This helps decide whether a simple transform suffices or stronger generation is valuable.

### 11.2 Align augmentation with task properties

A transformation can preserve task meaning, change the target by a known rule, or create an input requiring fresh judgment. Store source observations, transformations, parameters, and changed conditions so that [Chapter V](supervision.md) can construct appropriate supervision. Group-theoretic analyses establish conditions under which exploiting invariance through augmentation can improve learning ([S. Chen et al., 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/f4573fc71c731d5c362f0d7860945b88-Abstract.html)). Reuse the equivalence, equivariance, and consistency requirements established in [Chapter III](../formulation/joint.md).

For fault injection and artificial missingness, specify the real process being represented. Randomly dropping fields, varying brightness, or adding noise tests those constructed conditions. Selective recording, a particular equipment failure, or a compound process may require modeling the corresponding mechanism and obtaining real reference cases.

### 11.3 State what procedural generation covers and what can be verified

Grammars, parameterized templates, renderers, rules, and executable programs can systematically produce admissible inputs, boundaries, and structural combinations. Kubric uses physics and rendering to generate observations and annotations from internal state ([Greff et al., 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Greff_Kubric_A_Scalable_Dataset_Generator_CVPR_2022_paper.html)). Such sources offer control, repeatability, and internal state at the cost of developing rules, assets, and mechanisms and assessing the gap to actual inputs.

Specify the claims each generator, executor, and checker can establish, such as format, executability, an encoded constraint, a result inside the program, or a real environment response. Shared code and assumptions can check common definitions. Correspondence to reality requires independent material, a different mechanism, or real observations.

### 11.4 Compare editing real inputs, conditional generation, and source-grounded generation

Editing a real input retains much of its structure while changing a designated factor. Verify locality and whether the task-relevant content was preserved. Generating from specified conditions can cover combinations rare in existing records. Check that the conditions are complete, the generator expresses them, and the outputs belong to the task. Source-grounded generation uses a document, code, specification, or other evidence to construct a new request, task, or observation. Preserve the mapping to the source and identify any inference the generator added.

[Trabucco et al. (2024)](https://openreview.net/forum?id=ZWzUA9zeAg) used pretrained diffusion models to create semantic variations of a small set of real observations. Assess preservation of meaning, coverage of real conditions, and gain to the resulting system on the current task.

### 11.5 Use language models and agents to construct inputs and scenarios from sources

[Section 7](#7-discover-acquire-and-link-external-information) covers discovering and reading existing material. Here the decision is how to use it, prior knowledge, and execution capabilities to construct requests, descriptions, documents, code, combinations of conditions, and tasks. Agents can organize transformations, invoke tools, execute tasks, and record the process.

Compare three arrangements. Construct an input around retrieved source material, use model knowledge to propose an expression or scenario, or let a model propose an executable program, query, or configuration and use the environment to produce the observation. These can form successive stages. At each stage retain the inputs, variation introduced, and actual product.

Choose the origin of seeds and facts, inputs to generate, execution environment, and observations to keep. Reuse the data-production workflow in [Chapter I, §8](../formulation/teaching.md#8-produce-labeled-training-data-with-llms-and-agents). For answers, preferences, or judgments about intermediate steps supplied by a teacher, use [Chapter V, §7.2](supervision.md#72-choose-teacher-outputs-for-the-distinction-the-student-must-learn) to determine what they support as supervision. When a rule or execution environment computes a reward, use [Chapter V, §6.5](supervision.md#65-give-computable-rewards-a-clear-interpretation) to specify what the reward measures. Self-Instruct generated tasks, inputs, and outputs from seeds. AgentInstruct organized materials including documents and code into multistep generation workflows ([Y. Wang et al., 2023](https://aclanthology.org/2023.acl-long.754/); [Mitra et al., 2024](https://arxiv.org/abs/2407.03502)). Check target conditions, source coverage, duplication, valid yield, and verification cost.

Grounded construction can retain source facts and constraints. Knowledge-driven generation can widen expression and condition combinations. Execution yields actual responses under the specified environment. Compare direct use of the original material, structuring it as observations, and generating additional learning material. If the source already satisfies its purpose, it can be used directly.

### 11.6 Distinguish authored trajectories, executed interactions, and judgments of success

| Product | Evidence it supplies | What to retain |
|---|---|---|
| **Model-written states, actions, or feedback** | A process proposed from model priors | Generation conditions, model version, assumed mechanism, and claims needing verification |
| **A trajectory executed with a real tool or environment** | Operations, states, and responses that actually occurred | Predecision information, executed actions, raw responses, subsequent states, and termination reasons |
| **A trajectory executed in simulation** | Outcomes under the specified simulation mechanism | Simulator version, states, actions, observation interface, and scope of validity |
| **Human or model assessment of a trajectory** | A judgment of quality, correctness, or success | Criteria, visible information, scope of the judgment, and evidence of reliability |

AgentTrek combined task preparation, web interaction, and model-based evaluation ([Xu et al., 2025](https://arxiv.org/abs/2412.09605)). Distinguish summaries of tool responses, retrospectively written reasoning, and success labels from the original interaction. Log failures, refusals, timeouts, and discarded runs where available. They help account for coverage and inform supervision and selection in Chapters V and VI.

### 11.7 Establish action semantics and a credible horizon for generative environments

A generative world model can learn change from video or trajectories and provide an interactive environment. Genie learned latent actions and dynamics from videos without action annotations ([Bruce et al., 2024](https://proceedings.mlr.press/v235/bruce24a.html)). Specify how internal actions correspond to real actions, where generated states remain consistent, and which horizons and conditions have real-world support. Such an environment may first support broader input variation, verifiable skills practice, or auxiliary learning. Comparing real action consequences, long-term risks, or policies requires relevant action support, a credible mechanism, and real feedback.

### 11.8 Assess input validity, coverage, and outcome evidence separately

Check completeness of the conditions, consistency of objects and times, processable structure, appropriate semantics, and incremental task variation. Identify conditions covered and those systematically excluded by the generator or filtering. New phrasing, visual variety, and high output volume must correspond to distinct task states to count as relevant coverage.

Identify what establishes answers, consequences, and correctness. People, independent measurements, source documents, rules, executors, and model judgments establish different claims. [Chapter V](supervision.md) designs the supervision. Acquisition must make the necessary sources and raw evidence available.

### 11.9 Preserve generation lineage, external priors, and real references

Construction can help finite models by exploiting known structure, existing knowledge, pretrained capabilities, or additional computation. Track original examples, external material, generator, transformation, execution response, and filtering so shared errors and sources of benefit can be examined. A generator's pretraining information is part of the source. Retain known scope and overlap for validation of independence and attribution.

When generated material trains the next generation of models, preserve original material and real references. Track complex structure, tail coverage, and changes in source composition. [Shumailov et al. (2024)](https://www.nature.com/articles/s41586-024-07566-y) analyzed distributional degradation under particular recursive training arrangements. Decide on the basis of actual task benefit under the proposed production and learning regime.

### 11.10 Decide whether to continue generation, change it, or acquire real observations

High valid yield, coverage of a real gap, and improvement in the complete system support continued use. [Chapter VI](allocation.md) determines scale and proportions. If many outputs fail in the same way, change seeds, constraints, or generation. If inputs are valid but outcome evidence is weak, add execution, outcome recording, or another judgment source. Gains confined to generated data call for examination of source differences, generator artifacts, semantics, and supervision.

If the remaining uncertainty concerns a new fact in the real environment or the actual consequence of an action, include real collection or a permitted experiment in the comparison. Computed and real observations can continue to complement each other when each has a defined role.
