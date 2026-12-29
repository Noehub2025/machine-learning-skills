# 2. Specify how many results to deliver and how they relate

## 2.1 Distinguish acceptable answers from answers owed

**Could another answer serve the same purpose? What work would become impossible if one item were omitted?** The first question defines acceptable variation. The second determines quantity. Several wordings can be equally faithful even when there is only one reference text. [14] One usable result suffices if that is all the recipient needs. For comparison, itemwise checks or fallback options, specify what distinct choices or coverage each item must supply. Count reordering, rewording or repeated objects as distinct options only where the difference can change a choice.

A list of labels has two possible meanings. In **set-valued classification**, several classes remain possible for an object belonging to one class. They are candidates for further identification. In **multilabel classification**, several attributes may hold simultaneously. [15] Do not count every candidate as confirmed in the former case. In the latter, specify whether an omitted attribute is absent, unchecked or unresolved.

| Result | Use | Required relationships |
|---|---|---|
| Candidate set | Check or choose among options. | Eligibility, exhaustiveness and whether omission rules out an object |
| Ranked list | Work in order or take a prefix. | Comparison scope, ordering criterion, meaning of ties and permitted cutoffs |
| Joint choice | Allocate, schedule or execute a combination. | Coordination, inseparable items and dependencies to revisit after a deletion or substitution |

Retrieval research distinguishes membership from position. [16] Would swapping two items change use? If so, explain the order. Would deleting one make another unusable? If so, state the dependency. Both can matter.

For the same objects and number of places, ranking by risk under current practice and ranking by the benefit of changing practice answer different questions. Use [Chapter IV §§4.2–4.3](../actions/allocation.md#42-when-can-risk-determine-who-receives-an-action) to establish when the two rankings agree and when the user needs a joint allocation.

## 2.2 Specify scope, deduplication and quantity

Fix the population and eligibility time. If an upstream source supplies only some candidates, specify whether the duty covers that set or the original population. For population coverage, identify omissions and consequences. Ranking all available candidates cannot rule out better ones elsewhere.

**Count in units of delivery.** If each object can occupy only one place, define how to recognize it and select or aggregate its records. Truncating before deduplication can leave vacancies even with enough distinct eligible objects. A retrieval system may return group representatives along with a count of ungrouped records. The latter does not count distinct objects. [17]

Let $k$ be a positive integer and $n$ the total number of distinct eligible objects in scope. Set aside joint constraints and expansion for ties for now.

| Requirement | Quantity | Evidence needed |
|---|---|---|
| At most $k$ | Upper bound only. Define selection, stopping and when an empty result is allowed. | Why did selection stop? Are any items still owed? |
| As many as available up to $k$ | $\min(n,k)$ | If fewer than $k$, establish that all eligible objects are included. |
| Exactly $k$ | $k$ | If $n<k$ is established, report the shortfall or seek a ruling under the agreed terms. |
| All eligible objects | $n$, possibly across several transmissions | Establish coverage and how the recipient can recognize completion. |

If sources are inaccessible, separate searched and unsearched portions. Report a shortage only if even the largest possible number of additional eligible objects would leave too few. Finding $k$ distinct eligible objects satisfies a pure count requirement. A promise of the top $k$ overall also requires evidence that unseen objects cannot change membership.

Google's pagination guidance allows an empty page before the end and supplies a separate termination signal. Under these terms the number of items on a single page cannot establish exhaustion. [18, 19]

## 2.3 Resolve ties and joint constraints

**Define a tie before deciding how to treat one at the cutoff.** Equal displayed values may hide differences in unrounded values. Where published bands define ties, finer values can determine membership only under an authorized secondary rule. Including all ties can exceed a hard limit. Agree on a secondary criterion or adjudication procedure in advance. Vacancies violate an exact quota. A stable identifier can make arbitrary choices reproducible where the rules allow discretion. Identifier order provides no evidence of merit. [20, 21]

Specify whether composition constraints apply to a whole list or to every permitted prefix. A compliant list can have a noncompliant prefix. [22] For joint execution, enforce exclusions, quotas, precedence and resource limits together. Individually preferred choices might use the same exclusive resource twice. A count limit cannot guarantee a cost limit when costs differ. [23] Agree whether any feasible set suffices, the set must maximize a specified objective, or a stated shortfall from the optimum is acceptable. For a search limited by time or effort, specify what must be delivered if the search cannot establish optimality. Use [Chapter VII §3.3](../tasks/readiness.md#33-when-is-a-ranking-ready-for-use) if the recipient must act before all scores are known.

Distinguish **too few eligible items**, **enough items but no feasible combination** and **feasibility unresolved**. The first two need evidence excluding the alternatives. An incomplete search without other grounds for exclusion establishes only that no combination has yet been found. For an allowed substitution, identify which choices stand and which need joint review.

## Sources

[14] Fomicheva M, Specia L, Guzmán F (2020). [Multi-Hypothesis Machine Translation Evaluation](https://aclanthology.org/2020.acl-main.113/). *ACL*, 1218–1232, §1.

[15] Sadinle M, Lei J, Wasserman L (2019). [Least Ambiguous Set-Valued Classifiers With Bounded Error Levels](https://doi.org/10.1080/01621459.2017.1395341). *Journal of the American Statistical Association*, 114(525), 223–234, §1.

[16] Manning CD, Raghavan P, Schütze H (2008). [Evaluation in information retrieval](https://www.cambridge.org/highereducation/books/introduction-to-information-retrieval/669D108D20F556C5C30957D63B5AB65C/evaluation-in-information-retrieval/1DE7AC4EC9996792D8590212D735AF15). *Introduction to Information Retrieval*, Cambridge University Press, §§8.3 and 8.4.

[17] Elastic. [Collapse search results](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/collapse-search-results). *Elasticsearch Reference*, grouping and total hits.

[18] Google. [Unreachable resources](https://google.aip.dev/217). AIP-217, unreachable scopes and partial results.

[19] Google. [Pagination](https://google.aip.dev/158). AIP-158, page size and end of collection.

[20] McSherry F, Najork M (2008). [Computing Information Retrieval Performance Measures Efficiently in the Presence of Tied Scores](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/ecir2008.pdf). *ECIR*, LNCS 4956, 414–421, §1.

[21] PostgreSQL Global Development Group. [SELECT](https://www.postgresql.org/docs/15/sql-select.html). *PostgreSQL 15 Documentation*, limiting results and ties at the cutoff.

[22] Celis LE, Straszak D, Vishnoi NK (2018). [Ranking with Fairness Constraints](https://doi.org/10.4230/LIPIcs.ICALP.2018.28). *ICALP*, LIPIcs 107, 28:1–28:15, §1.

[23] Google (2024). [Solving an Assignment Problem](https://developers.google.com/optimization/assignment/assignment_example). *OR-Tools*, cardinality constraints in assignment.
