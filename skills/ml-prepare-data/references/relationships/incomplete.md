# Handle incomplete membership and values

Chapter VII · [§§1–2](members.md) · [§§3–5](aggregation.md) · §§6–7 · [Sources](#references)

## 6. Determine what to return for incomplete rosters or missing values

### 6.1 Assess roster completeness separately from attribute coverage

**A search with no matches establishes an empty set only if membership data and the search are both complete.** Check membership against authoritative rosters, validity periods, source completion criteria and search scope. Check attributes for the existence, eligibility and temporal coverage of each observation. Keeping only members linked to valid observations destroys evidence for both checks. For a known roster with missing attributes, see [Chapter III, §7.4](../observations/bounds.md#74-infer-totals-means-and-counts-when-some-members-are-missing) for bounds on totals, means and counts.

Let $N$ count distinct eligible members and $m$ those with the required value. Different attributes of one roster can have different $m$. Unless eligibility explicitly requires an observed value, missingness leaves membership unchanged. The table specifies what can be reported without extra estimation assumptions.

| Information state | Reportable quantities | Qualifications |
|---|---|---|
| Relationship inapplicable to the target | Inapplicable status | An undefined population differs from a population of zero members. |
| Complete roster, no eligible members | Count zero, total zero if the additive definition permits it, existence false | Mean, extremes, quantiles and member coverage are undefined. |
| Incomplete roster or search | Confirmed count, statistics for the visible portion and justified lower bounds | Population size and coverage are generally unknown. Finding no member does not establish emptiness. |
| Complete roster, some values missing | $N$, $m$, $m/N$ and statistics for observed members | Distinguish the observed subset from the population. Give population statistics only when identified or defensibly estimated. |
| Complete nonempty roster, all values missing | Member count, observed count zero, attribute coverage zero | Even the observed mean is undefined. Supply range restrictions or a fallback reference if needed. |
| Known roster and attributes, zero total weight | Member count, attribute coverage and a total weight of zero | Weighted mean and weight coverage are undefined. Equal weighting needs a separate rationale. |
| Complete inputs with a genuine zero statistic | Zero with denominator or supporting count | Keep distinct from no observations, no opportunity and inapplicability. |

Distinguish a lower bound on counts from knowledge of identities. With fixed eligibility rules and additions only, the observed eligible count bounds the eventual candidate count from below. Under a top-$K$ cap, the final count may be known while new candidates can displace existing members. Their current values are provisional. If eligibility can be revoked, even the count may cease to be a lower bound.

A single valid, irrevocable observation can establish existence. Establishing absence generally requires complete coverage or other constraints that exclude the remaining possibilities. Extremes, totals and proportions can require different evidence of completeness. Use checks specific to each output.

### 6.2 Relate missing weight to the error tolerance

With unequal weights, member coverage alone does not measure the influence of unknown contributions. Suppose all weights are known and nonnegative, total weight $W>0$ and members with missing values have combined weight $M$. Weight coverage is $1-M/W$. Let $S$ be the observed weighted sum. If every missing value lies within reliable bounds $[L,U]$, the population mean satisfies

$$
\frac{S+ML}{W}\leq\mu\leq\frac{S+MU}{W}.
$$

The interval width is $(M/W)(U-L)$. These bounds follow from value restrictions without assuming random missingness. They have no associated confidence level. For member-specific bounds, sum the weighted endpoints separately. If membership changes redistribute weights or weights depend on missing attributes, bound the possible memberships and weights jointly (Manski & Molinari, 2008).

> **Member and weight coverage.** Five members have weights of 15%, 15%, 15%, 15% and 40%. The first four values are 50. The last value is missing and is known only to lie in $[0,100]$. Member coverage is 80% and weight coverage 60%. The mean lies between $0.6\times50=30$ and $30+0.4\times100=70$. Whether it exceeds 60 remains unresolved.

A reliable lower limit alone on an amount, flow or duration usually yields a one-sided bound. To bound the proportion of members above a threshold, replace each contribution with a binary indicator. This does not establish whether the original mean exceeds that threshold. A task-defined cap on individual contributions permits bounds on the capped mean. A sample maximum or empirical quantile cannot establish a deterministic upper bound on the original heavy-tailed quantity.

For a threshold decision, return the decision if both bounds imply the same result. If a midpoint approximation is permissible and the maximum tolerable absolute error is $\varepsilon$, a width at most $2\varepsilon$ suffices. If the task requires an exact population value and it remains unidentified, report the known range or leave the value missing. **Derive coverage requirements from the use and consequences of error.** The same missing fraction can permit different conclusions under different ranges or weights.

The difference between the observed and population means can also be expressed directly. On a fixed roster let $q_i\ge 0$ be fixed weights summing to one, $R_i$ indicate observation and $X_i$ denote the true member attribute. Define $E_q[Z]=\sum_i q_i Z_i$ and use the same weights for covariance. For $E_q[R]>0$, extending the equal-weight identity in Meng (2018) to fixed weights gives

$$
\frac{E_q[RX]}{E_q[R]}-E_q[X]
=\frac{\operatorname{Cov}_q(R,X)}{E_q[R]}.
$$

This identity describes the realized difference on that roster. Weight coverage gives the denominator but cannot determine the sign. If both subsets have positive weight and the missing subset has the higher weighted mean, the covariance is negative and the observed mean lies below the population mean. The observed values alone cannot identify this covariance.

If every stratum has observed members with positive weight, renormalizing within strata preserves the original stratum shares. Renormalizing globally reduces the shares of strata whose missing weight fractions exceed the overall fraction. Neither procedure recovers the level of a wholly missing stratum.

### 6.3 Distinguish sampling, deliberate truncation and unreported relationships

Suppose every member has a known positive inclusion probability $\pi_i$ and the required value is available upon selection. Let $s$ contain distinct sampled members. The Horvitz–Thompson estimator $\widehat{T}=\sum_{i\in s}x_i/\pi_i$ is design-unbiased for the population total. Dividing by the known population size $N>0$ gives an unbiased estimator of the population mean. When sampling paths and then deduplicating members, use each member's probability of selection at least once (Horvitz & Thompson, 1952).

**Unbiasedness does not ensure stable estimates for individual requests.** Very small $\pi_i$ can give a few selected members extremely large weights, causing substantial variation across samples. For a mean with unknown population size, or to moderate fluctuations in total sample weight, consider the Hájek ratio estimator for nonempty samples,

$$
\widehat{\mu}_{\mathrm{H}}=
\frac{\sum_{i\in s} x_i/\pi_i}{\sum_{i\in s} 1/\pi_i}.
$$

Estimating numerator and denominator on the same sample can lower variance. Finite-sample bias can still be substantial and variance reduction is not guaranteed. Under the actual sampling design, compare mean squared error, maximum weight share and effects on threshold decisions. Improve sampling allocation first if a few members consistently dominate. Clipping inverse probability weights changes estimator properties (Zong et al., 2019, Khan & Ugander, 2023).

Keeping only the highest-ranked members gives excluded members zero probability of selection. If ranking defines the target population, report the subset statistic. For a population target, change data acquisition or explicitly restrict the result to visible members. Approximate retrieval errors, voluntary nonreporting and absent relationship types provide no inherent basis for assuming equal-probability sampling.

Edges, common neighbors and closed structures require different joint observations. A single node sampling fraction cannot correct their counts uniformly (Klusowski & Wu, 2018). Missing an entire group of relationships and missing individual reports can bias the same measure in opposite directions (Kossinets, 2006). Distinguish inferred links from observed links and limit interpretation to the actual omission process. Recoverability varies with that process (He et al., 2024).

### 6.4 Choose a fallback and retain its actual definition

For **a fact about a specified population**, retain the identifiable part, bounds or status. A different group can supply a separate auxiliary feature but cannot establish the original population's value. For **an estimated reference**, if a narrow group's estimate is unstable and a larger group remains comparable, consider a wider scope, concurrent references at several levels or statistically justified partial pooling.

Specify which conditions must hold and the order in which others may be relaxed. Maintain the measurement definition, applicable stage and cutoff. At each level, redetermine eligibility, exclude the target where appropriate, resolve cross-group overlap and compute weights and support. If the parent group contains the subgroup, distinguish overall context including that subgroup from an external reference excluding it. Concatenating rosters would overweight recurring members.

Switch levels when explicit eligibility or precision requirements apply. If adjacent levels exhibit a stable statistical relationship and hard switching causes large jumps with small changes in membership, retain the subgroup estimate and effective count or exposure. Consider shrinking the estimate toward the better-supported parent. Within-group uncertainty and between-group heterogeneity determine how much information to borrow. A hierarchy alone cannot establish comparability (Agarwal et al., 2007). Estimate shrinkage strength, missing values and data-dependent fallback thresholds only from eligible fitting data. For historical outcomes apply the confirmation and fitting requirements in §§[1.3](members.md#13-distinguish-neighbor-attributes-from-historical-outcomes) and [4.1](aggregation.md#41-define-the-denominator-by-opportunities-for-occurrence).

Return values under the original result key. If one column can use several reference sources, retain the level actually used, effective count or denominator and necessary coverage information. Represent different quantities separately. Without an eligible fallback, preserve the missing value and reason. The model can then use other supported inputs and distinguish changes in member levels, composition and availability.

### 6.5 Reproduce the reference available at serving time during training

Update frequency, publication time and request deadlines limit the relationships available at prediction. Training on every record dated before the cutoff can overstate how much of the neighborhood a prediction will cover. The service may use an older snapshot or receive only part of the roster. Choose the evidence according to the purpose of reconstruction ([Chapter XI, §1.1](../computation/inputs.md#11-decide-which-result-to-reproduce)).

- **Reproduce past predictions.** Use the values the model received, the snapshot versions, coverage states and reasons for fallback. If service records are incomplete, replay historical publication and fallback rules. Identify timeouts and omissions that remain unverifiable. Later additions to the roster cannot establish what the model saw (Zinkevich, rules 29 and 31).
- **Retrain under the existing rules.** Prefer recorded inputs when the same selection, update and delivery conditions will apply to future requests. Check that the records include incomplete responses and requests that used a fallback.
- **Evaluate a new design.** Reconstruct the information available at each original cutoff. Apply the proposed membership, weighting and publication rules, including any changes to the update schedule. Identify which responses or delays the old logs cannot establish. Use [Chapter IX, §1.2](../fitting/scope.md#12-distinguish-training-a-new-design-from-replaying-past-service) to determine which fitted state can enter each calculation.

| Serving method | Possible discrepancy | Conditions to reproduce offline |
|---|---|---|
| Offline or near-real-time precomputation with online lookup by key | The snapshot has a data cutoff. Publication and propagation add a further delay. | Select snapshots that the service could read by the cutoff under the schedule being evaluated. Record data cutoff and first availability separately. Apply the same maximum age and expiry fallback. |
| Parallel online queries across shards followed by merging | Waiting for every shard exposes the request to the slowest response. Early returns may omit members or attributes. | Retain the deadline, scope returned and timeout branch. Distinguish partial rosters from missing attributes on known rosters. Return the appropriate partial value, bounds or fallback. |

Precompute frequently reused statistics that tolerate delay. Query on demand when recent relationships matter and search scope is manageable. More parallel queries usually increase exposure to slow responses. If large groups or busy shards time out more often, missingness can correlate with the target. The fraction of shards returned cannot measure member or weight coverage directly. Contributions lost to timeouts remain unknown (Dean & Barroso, 2013).

## 7. Review relational and aggregate features

Use one record for features sharing relationship and aggregation rules. Specify the adopted definition for each item and the scope and treatment of unresolved issues.

**Feature group** ______  **Prediction use** ______  **Version** ______  **Review date** ______

| Review question | Decision or open issue | Sign-off |
|---|---|---|
| 1. Is the target a fact about a fixed population or a reference for which comparable groups can substitute? | | |
| 2. What are the result key, selection unit and contribution unit? How are records of one fact recognized? | | |
| 3. When is a relationship valid? When are relations, attributes and graph snapshots first available? | | |
| 4. Which directions and paths are eligible? How are shared intermediaries, ties, truncation and self-exclusion handled? | | |
| 5. How do multiple matches share weight? Who enters the denominator? Which pairs and common dependencies must be preserved first? | | |
| 6. When were historical labels confirmed, and who selected cases for review? Which records must be excluded from fitting? | | |
| 7. How are roster completeness, attribute coverage and weight coverage distinguished? What does each empty, missing or zero-weight state return? | | |
| 8. What fallback applies to stale snapshots or shard timeouts? Does the result retain actual level, coverage and reason? | | |
| 9. Does prediction concern future requests in a known network or new groups? Are evaluation group identifiers and time-specific versions available? | | |

## References

- Agarwal, D. et al. (2007). [Estimating Rates of Rare Events at Multiple Resolutions](https://doi.org/10.1145/1281192.1281198). *ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*.
- Dal Pozzolo, A. et al. (2018). [Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy](https://doi.org/10.1109/TNNLS.2017.2736643). *IEEE Transactions on Neural Networks and Learning Systems*.
- Dean, J., & Barroso, L. A. (2013). [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/). *Communications of the ACM*.
- Frank, R., Moser, F., & Ester, M. (2007). [A Method for Multi-Relational Classification Using Single and Multi-Feature Aggregation Functions](https://www.cs.sfu.ca/~ester/papers/PKDD-2007-FeatureAggregation.final.pdf). *European Conference on Principles and Practice of Knowledge Discovery in Databases*.
- Goldberg, D. (1991). [What Every Computer Scientist Should Know About Floating-Point Arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html). *ACM Computing Surveys*. See Cancellation.
- Gonzalez, J. E. et al. (2012). [PowerGraph: Distributed Graph-Parallel Computation on Natural Graphs](https://www.usenix.org/conference/osdi12/technical-sessions/presentation/gonzalez). *USENIX Symposium on Operating Systems Design and Implementation*.
- Gray, J. et al. (1997). [Data Cube: A Relational Aggregation Operator Generalizing Group-By, Cross-Tab, and Sub-Totals](https://web.eecs.umich.edu/~michjc/eecs584/Papers/gray_1997.pdf). *Data Mining and Knowledge Discovery*.
- Gu, J. et al. (2026). [RelBench v2: A Large-Scale Benchmark and Repository for Relational Data](https://arxiv.org/abs/2602.12606). *ICLR DATA-FM Workshop*. arXiv:2602.12606.
- He, X. et al. (2024). [Link Prediction Accuracy on Real-World Networks under Non-Uniform Missing-Edge Patterns](https://doi.org/10.1371/journal.pone.0306883). *PLOS ONE*.
- Henderson, K. et al. (2011). [It’s Who You Know: Graph Mining Using Recursive Structural Features](https://www.cs.cmu.edu/~leili/pubs/henderson2011its.pdf). *ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*.
- Horvitz, D. G., & Thompson, D. J. (1952). [A Generalization of Sampling Without Replacement from a Finite Universe](https://doi.org/10.1080/01621459.1952.10483446). *Journal of the American Statistical Association*.
- Huang, Z., Damalapati, P. K., & Wu, E. (2023). [Aggregation Consistency Errors in Semantic Layers and How to Avoid Them](https://doi.org/10.1145/3597465.3605224). *Workshop on Human-In-the-Loop Data Analytics*.
- Jensen, C. S., & Snodgrass, R. T. (1996). [Semantics of Time-Varying Information](https://doi.org/10.1016/0306-4379(96)00017-8). *Information Systems*.
- Jensen, D. et al. (2003). [Avoiding Bias When Aggregating Relational Data with Degree Disparity](https://cdn.aaai.org/ICML/2003/ICML03-038.pdf). *International Conference on Machine Learning*.
- Kahan, B. C. et al. (2026). [CRT-Estimands Framework: Consensus Based Extension of the ICH E9(R1) Addendum for Cluster Randomised Trials](https://doi.org/10.1136/bmj-2025-089050). *BMJ*. See Box 7 and Table 5.
- Kempe, D., Kleinberg, J., & Kumar, A. (2002). [Connectivity and Inference Problems for Temporal Networks](https://doi.org/10.1006/jcss.2002.1829). *Journal of Computer and System Sciences*.
- Khan, S., & Ugander, J. (2023). [Adaptive Normalization for IPW Estimation](https://doi.org/10.1515/jci-2022-0019). *Journal of Causal Inference*.
- Klusowski, J. M., & Wu, Y. (2018). [Counting Motifs with Graph Sampling](https://proceedings.mlr.press/v75/klusowski18a.html). *Conference on Learning Theory*.
- Kossinets, G. (2006). [Effects of Missing Data in Social Networks](https://doi.org/10.1016/j.socnet.2005.07.002). *Social Networks*.
- Lakkaraju, H. et al. (2017). [The Selective Labels Problem: Evaluating Algorithmic Predictions in the Presence of Unobservables](https://doi.org/10.1145/3097983.3098066). *ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*.
- Lanzinger, M., Pichler, R., & Selzer, A. (2025). [Avoiding Materialisation for Guarded Aggregate Queries](https://www.vldb.org/pvldb/vol18/p1398-selzer.pdf). *Proceedings of the VLDB Endowment*.
- Lenz, H.-J., & Shoshani, A. (1997). [Summarizability in OLAP and Statistical Data Bases](https://doi.org/10.1109/SSDM.1997.621175). *International Conference on Scientific and Statistical Database Management*.
- Liben-Nowell, D., & Kleinberg, J. (2007). [The Link-Prediction Problem for Social Networks](https://doi.org/10.1002/asi.20591). *Journal of the American Society for Information Science and Technology*.
- Manski, C. F., & Molinari, F. (2008). [Skip Sequencing: A Decision Problem in Questionnaire Design](https://doi.org/10.1214/07-AOAS134). *The Annals of Applied Statistics*.
- Meng, X.-L. (2018). [Statistical Paradises and Paradoxes in Big Data (I): Law of Large Populations, Big Data Paradox, and the 2016 US Presidential Election](https://doi.org/10.1214/18-AOAS1161SF). *The Annals of Applied Statistics*.
- Neville, J. et al. (2012). [Correcting Evaluation Bias of Relational Classifiers with Network Cross Validation](https://doi.org/10.1007/s10115-010-0373-1). *Knowledge and Information Systems*.
- Perlich, C., & Provost, F. (2003). [Aggregation-Based Feature Invention and Relational Concept Classes](https://pages.stern.nyu.edu/~fprovost/Papers/claudia-kdd03-final.pdf). *ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*.
- Poursafaei, F. et al. (2022). [Towards Better Evaluation for Dynamic Link Prediction](https://proceedings.neurips.cc/paper_files/paper/2022/file/d49042a5d49818711c401d34172f9900-Paper-Datasets_and_Benchmarks.pdf). *NeurIPS Datasets and Benchmarks*.
- Radovanović, M., Nanopoulos, A., & Ivanović, M. (2010). [Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data](https://jmlr.org/papers/v11/radovanovic10a.html). *Journal of Machine Learning Research*.
- Roberts, D. R. et al. (2017). [Cross-Validation Strategies for Data with Temporal, Spatial, Hierarchical, or Phylogenetic Structure](https://doi.org/10.1111/ecog.02881). *Ecography*.
- Robinson, J. et al. (2024). [RelBench: A Benchmark for Deep Learning on Relational Databases](https://proceedings.neurips.cc/paper_files/paper/2024/file/25cd345233c65fac1fec0ce61d0f7836-Paper-Datasets_and_Benchmarks_Track.pdf). *NeurIPS Datasets and Benchmarks*.
- Shalizi, C. R., & Thomas, A. C. (2011). [Homophily and Contagion Are Generically Confounded in Observational Social Network Studies](https://doi.org/10.1177/0049124111404820). *Sociological Methods & Research*.
- Sun, Y. et al. (2011). [PathSim: Meta Path-Based Top-K Similarity Search in Heterogeneous Information Networks](https://www.vldb.org/pvldb/vol4/p992-sun.pdf). *Proceedings of the VLDB Endowment*.
- Watts, D. J., & Strogatz, S. H. (1998). [Collective Dynamics of ‘Small-World’ Networks](https://doi.org/10.1038/30918). *Nature*.
- Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019). [How Powerful Are Graph Neural Networks?](https://openreview.net/pdf?id=ryGs6iA5Km). *International Conference on Learning Representations*.
- You, J., Du, T., & Leskovec, J. (2022). [ROLAND: Graph Learning Framework for Dynamic Graphs](https://cs.stanford.edu/people/jure/pubs/roland-kdd22.pdf). *ACM SIGKDD Conference on Knowledge Discovery and Data Mining*.
- Zhou, T., Lü, L., & Zhang, Y.-C. (2009). [Predicting Missing Links via Local Information](https://doi.org/10.1140/epjb/e2009-00335-8). *The European Physical Journal B*.
- Zhu, Jing et al. (2024). [Pitfalls in Link Prediction with Graph Neural Networks: Understanding the Impact of Target-Link Inclusion & Better Practices](https://doi.org/10.1145/3616855.3635786). *ACM International Conference on Web Search and Data Mining*.
- Zhu, Jiong et al. (2020). [Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs](https://proceedings.neurips.cc/paper/2020/file/58ae23d878a47004366189884c2f8440-Paper.pdf). *Advances in Neural Information Processing Systems*.
- Zinkevich, M. [Rules of Machine Learning: Best Practices for ML Engineering](https://developers.google.com/machine-learning/guides/rules-of-ml). Google. Rules 29 and 31.
- Zong, X., Zhu, R., & Zou, G. (2019). [Improved Horvitz-Thompson Estimator in Survey Sampling](https://www150.statcan.gc.ca/n1/pub/12-001-x/2019001/article/00007-eng.pdf). *Survey Methodology*.
