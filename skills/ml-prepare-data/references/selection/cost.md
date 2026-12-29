# Estimate net savings and decide whether to switch

Chapter X · [§§1–2](search.md) · [§§3–4](value.md) · [§§5–6](compression.md) · §7 · [Sources](#references)

## 7. Estimate net savings and decide whether to switch

### 7.1 Trace costs from retained inputs to their sources

Set the accounting scope to a model, a service or all users of the same data. List the acquisition, read, join, encoding, projection, transfer and inference operations each design still requires. Count a reused computation once. If another model, fallback path or update job still needs it, distinguish work saved on this request from costs the platform will continue to incur (Li et al., 2021). See [Chapter XI, §4](../computation/reuse.md#4-choose-what-to-precompute-cache-or-compute-on-demand) for reuse conditions.

Let $D(F)$ contain all operations that design $F$ requires over a common scope and period. Let $c_j$ be the cost of operation $j$ during that period. If each retained operation costs the same in either design and those costs add, switching from baseline $F_0$ to $F_1$ saves

$$
C(F_0)-C(F_1)
=\sum_{j\in D(F_0)\setminus D(F_1)}c_j
-\sum_{j\in D(F_1)\setminus D(F_0)}c_j.
$$

Estimate each design's actual cost separately when call counts, batch sizes, cache hit rates or unit prices change. Fixed subscriptions, minimum purchases and tiered capacity charges yield financial savings only when cancellation or a reduction in billed capacity becomes possible.

**The last dependency determines when a shared cost disappears.** Groups A and B share a read that costs 8 units. Additional work costs 2 for A and 1 for B. Retaining both costs 11. Removing A alone saves 2 and removing B alone saves 1. Removing both saves 11 if no other consumer remains. The individual savings do not add up to the joint saving.

Arun et al. (2026, preprint) describe how two production recommender systems compared groups of features for removal and traced other consumers. Savings depend on the models and their dependencies. The fraction of columns removed in those systems provides no estimate of savings elsewhere.

### 7.2 Measure computation, memory, latency and migration separately

| Scope | Work to include | Easily overlooked effect |
|---|---|---|
| Selection and training | Generating candidates, refitting, learning projections, generating out-of-sample scores and fitting the final model | A faster final fit can still require repeated selection at every update. |
| Feature generation and storage | Raw reads, intermediate results, indices, projection matrices, output vectors and caches | A few downstream columns may still require all upstream inputs or larger temporary arrays. |
| Individual requests and batch serving | Actual calls, bytes transferred, processor time, peak memory, throughput and latency quantiles | Parallel execution, queues, cold caches and timeouts can move the bottleneck. |
| Migration and maintenance | Historical recomputation, concurrent operation of both versions, index updates, fallback capacity and retirement of old dependencies | One-time migration costs and recurring operating savings occur in different periods. |

Compare recurring savings over the expected lifetime. Use projected request volumes and retraining counts to estimate changes in serving and training costs separately. Subtract one-time migration costs and the cost of running both versions. If the conclusion depends on call volume, cache hit rate or retirement date, identify the values at which net savings turn negative.

**Reducing dimension can increase storage.** Compressed sparse row (CSR) format stores values, column indices and row pointers. For $n$ rows and $s$ stored entries, with $b,c,h$ bytes per value, column index and pointer respectively, the three arrays occupy approximately $s(b+c)+(n+1)h$ bytes. A dense representation of dimension $k$ at the same value precision requires $nkb$ bytes for the output alone. Add projection parameters, temporary memory and serialization overhead. The scikit-learn truncated singular value decomposition (SVD) transform produces a dense array even for sparse inputs (SciPy, *csr_matrix*, scikit-learn, *TruncatedSVD*).

A matrix of 100,000 rows and 10,000 columns stores 10 entries per row on average. With four bytes per value, column index and pointer, CSR storage occupies about 8.4 megabytes. The dense 64-dimensional single-precision output occupies 25.6 megabytes, over three times as much. Here one megabyte is one million bytes.

Lower precision reduces only the term involving $b$. Indices and pointers remain. For vectors encoded by segment, use actual packed bytes and add codebooks, quantization parameters and any original vectors retained for reranking. If inference requires decoding to higher precision, include conversion time and the memory used while both representations coexist.

**Measure processing time and request latency separately.** Removing a parallel branch can free capacity while the wait for the slowest branch remains unchanged. Summing high quantiles across branches does not generally yield the same quantile for an entire request. Measure complete requests under realistic concurrency, batch sizes and cache conditions. Examine heavy load and slow requests separately (Dean & Barroso, 2013).

### 7.3 Acquire expensive inputs selectively

Some sources help only a subset of requests. When additional queries are possible at runtime, compare always acquiring the input, never acquiring it and deciding from information already available. If the decision requires running the expensive encoder first, the encoding cost has already been incurred (Xu et al., 2013, Kraft et al., 2020, Kobayashi et al., 2026).

Let $C_0$ be the base cost for each request, $A$ the event that triggers additional acquisition and $C_+$ the extra cost when triggered. With additive costs and positive trigger probability, mean cost is

$$
\mathbb E[C_0]+\Pr(A)\,\mathbb E[C_+\mid A].
$$

Include the trigger decision in the base cost. Estimate the conditional mean on requests that actually trigger acquisition, including failed queries, waiting and fallback expenses. If the rule never triggers a query, the mean cost is the mean base cost. Even if mean cost meets the budget, check latency and error costs on the triggered path.

Generate training inputs in the order decisions will occur. For a trigger based on confidence in a base model, estimate trigger frequency with independent data or out-of-sample scores. Overconfident in-sample scores can understate calls and charges. Selecting requests retrospectively by their actual errors overstates what the service can identify in advance. If historical records contain acquisition outcomes only under the old policy, address missing outcomes for requests that only the new policy would query.

### 7.4 Apply the agreed criteria for switching

Eliminate candidates that violate hard constraints. Among feasible designs, prefer one that performs at least as well on all relevant measures and has sufficiently strong evidence of improvement on at least one. For tradeoffs, follow the agreed objective. Minimum cost at a specified quality level and best quality within a fixed budget can lead to different choices. Keep costs and restrictions separate if there is no common basis for valuation. Ad hoc weights can create a misleading unique ranking.

**State what the comparison must establish.** For a proposed change, define excess loss as $\Delta=L_{\text{candidate}}-L_{\text{baseline}}$. Agree on the decision margin and the required level of confidence before examining the results. When the validation plan uses a one-sided upper confidence bound $U_\Delta$, apply the criterion for the intended change.

- To simplify the inputs while keeping the increase in loss strictly below $\delta$, require $U_\Delta<\delta$.
- To justify a costly source by a reduction in loss greater than $g>0$, require $U_\Delta<-g$.

A nonsignificant difference is insufficient for noninferiority. Equivalence also requires a bound in the opposite direction (Lakens, 2017).

**Use the validation assessment for this comparison.** Reuse an assessment that covers the proposed change, population and selection procedure. If the evidence is incomplete, use the [validation handoff](../cooperation.md#eligibility-and-evaluation). Give the reviewer the proposed comparison or paired results, the feature selection history, the dependencies among requests and the requirements in [§1.1](search.md#11-start-with-the-decision-the-comparison-can-change). Use its assessment of the statistical method, sample size, uncertainty and suitability of the evidence for the decision.

Check whether the evidence covers the decision to switch. An interval for the selected winner can omit selection uncertainty. Folds with overlapping training sets can yield dependent scores (Bengio & Grandvalet, 2004, Cawley & Talbot, 2010). Adequate power for the primary task alone may leave the joint requirements for savings, secondary tasks, guardrails and rare groups unresolved (Schultzberg et al., 2026).

**If the evidence does not establish noninferiority, distinguish excessive loss from imprecision.** Compare the estimate $\widehat\Delta$ with $\delta$ and inspect the gap $U_\Delta-\widehat\Delta$. If the estimate approaches or exceeds the margin and the gap is small, remove fewer features or restore critical inputs. If the estimate is well below the margin but the bound still fails, retain the inputs while permitted and seek better evidence. Additional fits cannot supply independent observations. Follow the agreed plan for sequential or independent reassessment. Reapplying fixed-sample bounds until they pass changes the risk of a false decision (Johari et al., 2022).

**Allow several designs to qualify.** Kowal (2022) retains subsets that meet prespecified Bayesian selection criteria and identifies a smallest acceptable subset. In deployment, even the smallest subset may depend on the most expensive source. After establishing that candidates meet the performance requirements and critical constraints, compare their actual net savings, ability to operate independently and migration difficulty. Record what would favor a different choice.

**If the choice remains open, identify the missing comparison.** Obtain evidence for uncovered request types when coverage drives uncertainty. For uncertain substitutability, compare joint removal or source replacement. For uncertain shared costs, identify the last consumer and the billing conditions. Retain the existing design while it remains compliant and evidence for switching is insufficient.

**Verify the replacement before retiring a source.** If the offline criteria hold and the old source remains permitted, use a limited rollout on a representative share of traffic to check operational behavior. Measure tail latency and fallback rates, isolate timeouts at the new source and verify that the backup can run independently of the old source. Define when to expand, pause or roll back. Keep a working rollback path during observation (Google, *Canarying Releases*). Check version compatibility and rollback eligibility under [Chapter XI, §§7.1–7.4](../computation/updates.md#71-determine-which-components-must-be-used-together).

A limited rollout can reveal serving failures without establishing an improvement in business outcomes. For that comparison, identify feedback delays, repeated decisions for the same entity and possible effects on other entities (Perdomo et al., 2020, Ugander & Yin, 2023). Use the validation plan for traffic allocation, randomization and follow-up. Check the primary outcomes and guardrails against the concurrent baseline once outcomes have matured.

Retire collection or cancel a subscription once live requests, timeout fallbacks, retraining jobs and all other consumers have ceased using the old source. Confirm savings from actual resources released and charges incurred. Meet any mandatory retirement deadline. Subsequent comparisons and rollback must use only permitted designs.

## Review checklist for feature selection and compression

Record the baseline, proposed design and alternative most likely to change the decision. Group features supported by the same evidence.

| Review item | Questions | Decision or evidence |
|---|---|---|
| Objective | Which performance measure or cost should improve? How much deterioration can each primary task, secondary task and guardrail metric tolerate? | |
| Selection unit | Which columns, groups or sources are at issue? Which derived features and fitted states must change? Are indirect uses restricted? | |
| Search space | How are candidates generated, batched and subdivided? Which baseline do you use to measure cumulative loss? What are the budget and stopping rules? | |
| Eligible data | Which data support screening, compression and refitting? Does the validation assessment cover the selected design and the populations that determine acceptance? | |
| Comparison | Which claims come from perturbing a fixed model and which come from refitting? Were feasible replacements compared? | |
| Substitutes and complements | What happens with individual and joint addition or removal? Do substitutes work under incomplete coverage or shared failures? Can proxies transmit restricted information? | |
| Compression loss | Why these columns, dimensions and precision? Which distinctions disappear? Can the design meet explanation and monotonicity requirements on raw fields? | |
| Stability | How do training randomness, sample changes and time affect selections, sources, performance in each subgroup and individual decisions? | |
| Net cost | Which operations can stop? Which remain shared? What are the new expenses, migration costs and effects on slow requests? | |
| Deployment and reconsideration | Which design should be used? When should traffic increase, rollback occur or selection reopen? When can the old source retire? What fallback remains permitted? | |

## References

The source manuscript records December 2026 as the access month for online materials. The comparisons and decision tables synthesize multiple studies. The numerical examples illustrate the calculations.

### Research papers

- Ambroise, C., & McLachlan, G. J. (2002). [Selection Bias in Gene Extraction on the Basis of Microarray Gene-Expression Data](https://doi.org/10.1073/pnas.102102699). *Proceedings of the National Academy of Sciences*.
- Au, Q. et al. (2022). [Grouped Feature Importance and Combined Features Effect Plot](https://doi.org/10.1007/s10618-022-00840-5). *Data Mining and Knowledge Discovery*. Equations 8 and 12.
- Bach, J., & Böhm, K. (2025). [Alternative Feature Selection with User Control](https://doi.org/10.1007/s41060-024-00527-8). *International Journal of Data Science and Analytics*.
- Bair, E. et al. (2006). [Prediction by Supervised Principal Components](https://doi.org/10.1198/016214505000000628). *Journal of the American Statistical Association*.
- Belhadji, A., Bardenet, R., & Chainais, P. (2020). [A Determinantal Point Process for Column Subset Selection](https://www.jmlr.org/papers/v21/19-080.html). *Journal of Machine Learning Research*.
- Bengio, Y., & Grandvalet, Y. (2004). [No Unbiased Estimator of the Variance of K-Fold Cross-Validation](https://www.jmlr.org/papers/v5/grandvalet04a.html). *Journal of Machine Learning Research*.
- Bertsimas, D., Cory-Wright, R., & Pauphilet, J. (2022). [Solving Large-Scale Sparse PCA to Certifiable (Near) Optimality](https://www.jmlr.org/papers/v23/20-1188.html). *Journal of Machine Learning Research*.
- Bhattacharjee, R., Frohnapfel, K., & von Luxburg, U. (2025). [How to Safely Discard Features Based on Aggregate SHAP Values](https://proceedings.mlr.press/v291/bhattacharjee25a.html). *COLT*.
- Bommert, A. et al. (2020). [Benchmark for Filter Methods for Feature Selection in High-Dimensional Classification Data](https://doi.org/10.1016/j.csda.2019.106839). *Computational Statistics & Data Analysis*.
- Borboudakis, G., & Tsamardinos, I. (2021). [Extending Greedy Feature Selection Algorithms to Multiple Solutions](https://doi.org/10.1007/s10618-020-00731-7). *Data Mining and Knowledge Discovery*. §4.1.
- Bouthillier, X. et al. (2021). [Accounting for Variance in Machine Learning Benchmarks](https://mlsys.org/2021/papers/fc888c06-2fc8-5821-a02c-7ecb2dc6732d). *MLSys*.
- Brown, G. et al. (2012). [Conditional Likelihood Maximisation: A Unifying Framework for Information Theoretic Feature Selection](https://www.jmlr.org/papers/v13/brown12a.html). *Journal of Machine Learning Research*.
- Cawley, G. C., & Talbot, N. L. C. (2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html). *Journal of Machine Learning Research*.
- Covert, I., Lundberg, S. M., & Lee, S.-I. (2020). [Understanding Global Feature Contributions With Additive Importance Measures](https://proceedings.neurips.cc/paper/2020/hash/c7bf0b7c1a86d5eb3be2c722cf2cf746-Abstract.html). *NeurIPS*.
- Covert, I. C. et al. (2023). [Learning to Maximize Mutual Information for Dynamic Feature Selection](https://proceedings.mlr.press/v202/covert23a.html). *ICML*. Appendix A.
- Das, A., & Kempe, D. (2018). [Approximate Submodularity and its Applications: Subset Selection, Sparse Approximation and Dictionary Selection](https://www.jmlr.org/papers/v19/16-534.html). *Journal of Machine Learning Research*. Theorem 6.
- Datta, A. et al. (2017). [Use Privacy in Data-Driven Systems: Theory and Experiments with Machine Learnt Programs](https://doi.org/10.1145/3133956.3134097). *ACM CCS*.
- Dean, J., & Barroso, L. A. (2013). [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/). *Communications of the ACM*.
- Fan, J., Samworth, R., & Wu, Y. (2009). [Ultrahigh Dimensional Feature Selection: Beyond the Linear Model](https://www.jmlr.org/papers/v10/fan09a.html). *Journal of Machine Learning Research*.
- Fisher, A., Rudin, C., & Dominici, F. (2019). [All Models are Wrong, but Many are Useful: Learning a Variable’s Importance by Studying an Entire Class of Prediction Models Simultaneously](https://www.jmlr.org/papers/v20/18-760.html). *Journal of Machine Learning Research*.
- Goldwasser, J., & Hooker, G. (2025). [Statistical Significance of Feature Importance Rankings](https://proceedings.mlr.press/v286/goldwasser25a.html). *UAI*.
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). [Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?](https://proceedings.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf). *NeurIPS Datasets and Benchmarks*. §5.4.
- Guyon, I., & Elisseeff, A. (2003). [An Introduction to Variable and Feature Selection](https://www.jmlr.org/papers/v3/guyon03a.html). *Journal of Machine Learning Research*.
- Hamer, V., & Dupont, P. (2021). [An Importance Weighted Feature Selection Stability Measure](https://www.jmlr.org/papers/v22/20-366.html). *Journal of Machine Learning Research*.
- Hastie, T., Tibshirani, R., & Tibshirani, R. J. (2020). [Best Subset, Forward Stepwise or Lasso? Analysis and Recommendations Based on Extensive Comparisons](https://doi.org/10.1214/19-STS733). *Statistical Science*.
- Herbinger, J. et al. (2026). [GRANITE: A Generalized Regional Framework for Identifying Agreement in Feature-Based Explanations](https://proceedings.mlr.press/v300/herbinger26a.html). *AISTATS*.
- Hooker, G., Mentch, L., & Zhou, S. (2021). [Unrestricted Permutation Forces Extrapolation: Variable Importance Requires at Least One More Model, or There Is No Free Variable Importance](https://doi.org/10.1007/s11222-021-10057-z). *Statistics and Computing*.
- Jacob, L., Obozinski, G., & Vert, J.-P. (2009). [Group Lasso with Overlap and Graph Lasso](https://icml.cc/2009/papers/471.pdf). *ICML*. §3.
- Jégou, H., Douze, M., & Schmid, C. (2011). [Product Quantization for Nearest Neighbor Search](https://doi.org/10.1109/TPAMI.2010.57). *IEEE Transactions on Pattern Analysis and Machine Intelligence*.
- Johari, R. et al. (2022). [Always Valid Inference: Continuous Monitoring of A/B Tests](https://doi.org/10.1287/opre.2021.2135). *Operations Research*.
- Jolliffe, I. T. (1982). [A Note on the Use of Principal Components in Regression](https://doi.org/10.2307/2348005). *Journal of the Royal Statistical Society, Series C*.
- Kobayashi, Y. et al. (2026). [Learning-To-Measure: In-Context Active Feature Acquisition](https://proceedings.mlr.press/v306/kobayashi26a.html). *ICML*.
- Kohavi, R., & John, G. H. (1997). [Wrappers for Feature Subset Selection](https://file.biolab.si/files/ml1/1997-kohavi-john-fss.pdf). *Artificial Intelligence*. §§3.2–3.3.
- König, G., Günther, E., & von Luxburg, U. (2025). [Disentangling Interactions and Dependencies in Feature Attributions](https://proceedings.mlr.press/v258/konig25a.html). *AISTATS*.
- Kowal, D. R. (2022). [Bayesian Subset Selection and Variable Importance for Interpretable Prediction and Classification](https://www.jmlr.org/papers/v23/21-0403.html). *Journal of Machine Learning Research*.
- Kraft, P. et al. (2020). [Willump: A Statistically-Aware End-to-End Optimizer for Machine Learning Inference](https://proceedings.mlsys.org/paper_files/paper/2020/file/d9e5bd751997cffa6bc2d0e31ebdc048-Paper.pdf). *MLSys*.
- Kusupati, A. et al. (2022). [Matryoshka Representation Learning](https://proceedings.neurips.cc/paper_files/paper/2022/file/c32319f4868da7613d78af9993100e42-Paper-Conference.pdf). *NeurIPS*.
- Lakens, D. (2017). [Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses](https://doi.org/10.1177/1948550617697177). *Social Psychological and Personality Science*.
- Li, L. et al. (2018). [Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization](https://www.jmlr.org/papers/v18/16-558.html). *Journal of Machine Learning Research*.
- Li, Q. et al. (2021). [Large-Scale Cost-Aware Classification Using Feature Computational Dependency Graph](https://doi.org/10.1109/TKDE.2019.2948607). *IEEE Transactions on Knowledge and Data Engineering*.
- Lundberg, S. M., & Lee, S.-I. (2017). [A Unified Approach to Interpreting Model Predictions](https://proceedings.neurips.cc/paper_files/paper/2017/file/8a20a8621978632d76c43dfd28b67767-Paper.pdf). *NeurIPS*.
- Ma, Y., & Sun, Q. (2026). [Feature Bagging Provides Stability](https://proceedings.mlr.press/v306/ma26af.html). *ICML*.
- Marx, C., Calmon, F., & Ustun, B. (2020). [Predictive Multiplicity in Classification](https://proceedings.mlr.press/v119/marx20a.html). *ICML*.
- McLatchie, Y., & Vehtari, A. (2024). [Efficient Estimation and Correction of Selection-Induced Bias with Order Statistics](https://doi.org/10.1007/s11222-024-10442-4). *Statistics and Computing*.
- Meinshausen, N., & Bühlmann, P. (2010). [Stability Selection](https://doi.org/10.1111/j.1467-9868.2010.00740.x). *Journal of the Royal Statistical Society, Series B*.
- Molnar, C. et al. (2023). [Relating the Partial Dependence Plot and Permutation Feature Importance to the Data Generating Process](https://doi.org/10.1007/978-3-031-44064-9_24). *Explainable Artificial Intelligence*.
- Molnar, C. et al. (2024). [Model-Agnostic Feature Importance and Effects with Dependent Features: A Conditional Subgroup Approach](https://doi.org/10.1007/s10618-022-00901-9). *Data Mining and Knowledge Discovery*.
- Moscovich, A., & Rosset, S. (2022). [On the Cross-Validation Bias due to Unsupervised Preprocessing](https://doi.org/10.1111/rssb.12537). *Journal of the Royal Statistical Society, Series B*.
- Nogueira, S., Sechidis, K., & Brown, G. (2018). [On the Stability of Feature Selection Algorithms](https://www.jmlr.org/papers/v18/17-514.html). *Journal of Machine Learning Research*. Definition 4.
- Perdomo, J. et al. (2020). [Performative Prediction](https://proceedings.mlr.press/v119/perdomo20a.html). *ICML*.
- Samadi, S. et al. (2018). [The Price of Fair PCA: One Extra Dimension](https://proceedings.neurips.cc/paper/2018/hash/cc4af25fa9d2d5c953496579b75f6f6c-Abstract.html). *NeurIPS*.
- Schultzberg, M., Ankargren, S., & Frånberg, M. (2026). [Risk-aware Product Decisions in A/B Tests with Multiple Metrics](https://doi.org/10.1016/j.jspi.2026.106393). *Journal of Statistical Planning and Inference*.
- Ugander, J., & Yin, H. (2023). [Randomized Graph Cluster Randomization](https://doi.org/10.1515/jci-2022-0014). *Journal of Causal Inference*.
- Von Kleist, H. et al. (2025). [Feature Importance Metrics in the Presence of Missing Data](https://proceedings.mlr.press/v267/von-kleist25a.html). *ICML*.
- Weinberger, K. et al. (2009). [Feature Hashing for Large Scale Multitask Learning](https://icml.cc/Conferences/2009/papers/407.pdf). *ICML*.
- Williamson, B. D. et al. (2023). [A General Framework for Inference on Algorithm-Agnostic Variable Importance](https://doi.org/10.1080/01621459.2021.2003200). *Journal of the American Statistical Association*.
- Xu, Z. et al. (2013). [Cost-Sensitive Tree of Classifiers](https://proceedings.mlr.press/v28/xu13.html). *ICML*.
- Yuan, M., & Lin, Y. (2006). [Model Selection and Estimation in Regression with Grouped Variables](https://doi.org/10.1111/j.1467-9868.2005.00532.x). *Journal of the Royal Statistical Society, Series B*.
- Zhang, Z. et al. (2026). [ML-Embed: Inclusive and Efficient Embeddings for a Multilingual World](https://proceedings.mlr.press/v306/zhang26dh.html). *ICML*.
- Zou, H., & Hastie, T. (2005). [Regularization and Variable Selection via the Elastic Net](https://doi.org/10.1111/j.1467-9868.2005.00503.x). *Journal of the Royal Statistical Society, Series B*.

### Preprints

- Arun, V. et al. (2026). [FORTE: A Production Framework for Feature Evaluation and Deprecation in Industrial Recommender Systems](https://arxiv.org/abs/2610.13806). arXiv:2610.13806.
- Schäfer, B. et al. (2026). [SelectArena: A Modern Benchmark for Feature Selection on Real-world Tabular Data](https://arxiv.org/abs/2610.13644). arXiv:2610.13644.

### Technical documentation

- Google. [Canarying Releases](https://sre.google/workbook/canarying-releases/). *The Site Reliability Workbook*. Limited rollout, concurrent control and rollback.
- Open Neural Network Exchange (ONNX). [QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html). Scale, zero point, rounding and saturation.
- scikit-learn. [Cross Decomposition](https://scikit-learn.org/stable/modules/cross_decomposition.html). Objectives of partial least squares and principal component regression.
- scikit-learn. [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html). Centering, scale and dimension.
- scikit-learn. [Permutation Feature Importance](https://scikit-learn.org/stable/modules/permutation_importance.html). Training-set importance, split bias and correlated inputs.
- scikit-learn. [Random Projection](https://scikit-learn.org/stable/modules/random_projection.html). Distance approximation and choice of dimension.
- scikit-learn. [StackingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html). Generating downstream training scores and risks of reusing fitted models.
- scikit-learn. [TruncatedSVD](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html). Uncentered decomposition and dense output.
- SciPy. [csr_matrix](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html). Storage of values, column indices and row pointers.
- Sentence Transformers. [Embedding Quantization](https://www.sbert.net/examples/sentence_transformer/applications/embedding-quantization/README.html). Binary and scalar quantization, calibration ranges and reranking.
