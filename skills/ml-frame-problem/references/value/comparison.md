# 4. Assess incremental value

## 4.1 Establish two comparators

First describe what continuing current practice would entail over the relevant period, including changes already scheduled. Then identify the strongest feasible alternative that serves the same purpose. The first comparison measures the improvement over current practice. The second asks what the proposed investment adds beyond the best available substitute. Hold external obligations and workload constant. An unauthorized fully automated process can inform analysis but is unavailable for adoption. Historical average performance may represent neither comparator. [16, 18, 23]

| Evidence about the limiting step | Initial recommendation | What could change it |
|---|---|---|
| Current practice meets the need at acceptable effort. | Retain the process. | A material gap emerges, or another process substantially reduces the burden at the required quality. |
| A known relationship determines the result from timely, permitted inputs. | Use the existing calculation or rule. | Important cases require judgments that are costly to express as rules, or maintaining exceptions becomes expensive. |
| Information is sufficient but transmission or execution fails. | Improve access, timing, coordination or capacity within existing authority. | An information gap still affects the outcome after the process improves. |
| People hold essential context or final authority. | Retain that responsibility and identify what assistance could relieve. | Review finishes too late, or the harm from new errors outweighs the value of corrections. |
| Recurring, consequential distinctions resist rules and permitted observations might reveal them. | Investigate whether learning from data could resolve the distinction. | The distinction cannot be made in time, or a simpler feasible process already delivers the required improvement. |

To justify investigating machine learning, identify the unresolved distinction, the permitted observations that might reveal it, the experience from which the relationship could be learned and why it might persist under the intended conditions. A large archive alone establishes none of these premises. With limited evidence, identify which premise to check first before selecting a technical approach. [3, 19]

Decide separately how to obtain the result and who should act on it. Both a rule and a learned estimate can assist a person. Automatic execution requires authority and provisions for handling failures. Prefer a simpler method that meets the need when there is no credible additional benefit from learning. Reopen the comparison if exceptions and maintenance erode the advantage of rules. [2, 3, 19, 27]

## 4.2 Establish the minimum worthwhile improvement

Record the comparator, affected population, accounting period, unit of benefit and minimum worthwhile improvement. Preserve every binding obligation before trading one gain against another loss. Include additional work to obtain information, maintain and monitor the process, review and correct results and complete follow-up. Released staff time creates usable capacity if it can be redeployed. Claim expenditure savings only when spending will fall. Count each consequence once. [19–23]

**Can both processes use the same denominator?** For a comparison per request, include the same eligible requests with the same weights, even when one process fails to serve some of them. If the change affects who applies, splits or merges deliveries, or shifts a consequence to another request, establish a common unit under [Chapter VIII §§3.1–3.2](../alternatives/population.md#31-map-the-original-obligations-before-choosing-a-unit-of-comparison) before calculating a gain. Use the original commission or the full allocation period if that is where the benefit arises. Express the costs and the required improvement on that same basis.

The calculation below assumes a common set of requests, equal weight per request and a defensible common scale for benefits and burdens. For other comparison units, first aggregate each consequence to that unit and use the agreed weights throughout. Relative to one specified comparator, let $p_+$ and $p_-$ be the fractions of all eligible requests with better and worse final outcomes. Let $g>0$ and $\ell>0$ be the corresponding mean gain and mean loss. Let $c$ be incremental cost per eligible request, including a share of any change in fixed costs not already counted. Savings enter as negative costs. Let $m$ be the minimum required **net improvement** per eligible request. For additive consequences and given group means, the requirement and the equivalent bound on a nonnegative fraction are

$$
p_+g-p_-\ell-c\ge m,
\qquad
p_+\ge \max\!\left(0,\frac{m+p_-\ell+c}{g}\right).
$$

The bound gives the minimum fraction that must benefit to offset harm and extra work and meet the requirement. Necessarily $p_++p_-\leq 1$. If benefit requires both timely delivery and an opportunity to act, their joint frequency also bounds $p_+$ from above. Use their product only if independence is justified.

If even the most favorable **jointly attainable** assumptions leave the upper bound below the required fraction, reject the benefit claim under these conditions. If an unknown quantity could reverse the conclusion, specify the observation that would settle it. Recalculate the affected quantities when expanding coverage changes the mix of requests. [23]

The net value on the left follows from accounting. The required minimum is a decision criterion. An empty group contributes zero. When nobody benefits, compare $-p_-\ell-c$ directly with $m$. Savings can meet the requirement even then. To solve for a required share, justify a positive gain $g$ among those who would benefit. Use [Chapter IX §5.2](../feasibility/investment.md#52-what-proportion-of-requests-must-actually-benefit) to test whether the required share is attainable when several conditions must hold together. Routine logs rarely reveal both outcomes for the same request. When individual terms cannot be identified, use supported bounds or compare expected outcomes directly. With shared capacity or spillovers, account for the full allocation period. Keep incommensurable consequences separate and identify who must resolve the trade-off and what they need to decide.

Distinguish the **minimum worthwhile improvement**, set by the responsible party's priorities, from **break-even**, where incremental benefits exactly offset incremental burdens. The **minimum detectable effect** depends on the evaluation design. If the first quantity is unknown, identify whether a preference or a cost estimate is missing. Ask the responsible party which attainable gains would justify the work, or specify the measurement and value that would change the recommendation. Statistical detectability cannot determine practical importance. [23, 24]

## Sources

[2] Google PAIR. [User Needs + Defining Success](https://pair.withgoogle.com/chapter/user-needs/). *People + AI Guidebook*.

[3] Google for Developers. [Understand the problem](https://developers.google.com/machine-learning/problem-framing/problem). *Machine Learning Problem Framing*.

[16] Vaccaro M, Almaatouq A, Malone T (2024). [When combinations of humans and AI are useful: A systematic review and meta-analysis](https://doi.org/10.1038/s41562-024-02024-1). *Nature Human Behaviour 8, 2293–2303*.

[18] Perdomo JC (2024). [The Relative Value of Prediction in Algorithmic Decision Making](https://proceedings.mlr.press/v235/perdomo24a.html). *ICML, PMLR 235, 40439–40460*.

[19] Amazon Web Services. [MLCOST02-BP01 Identify if machine learning is the right solution](https://docs.aws.amazon.com/wellarchitected/latest/machine-learning-lens/mlcost02-bp01.html). *AWS Well-Architected Framework, Machine Learning Lens*.

[20] Sculley D, Holt G, Golovin D, et al. (2015). [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html). *Advances in Neural Information Processing Systems 28*.

[21] Local Government Association. [Stage 2: Building the case](https://www.local.gov.uk/our-support/cyber-digital-and-technology/ai-evaluation-toolkit/stage-2-building-case). *AI evaluation toolkit*.

[22] National Institute of Standards and Technology (2023). [Artificial Intelligence Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1). *NIST AI 100-1*.

[23] HM Treasury (2026). [The Green Book (2026)](https://www.gov.uk/government/publications/the-green-book--2/the-green-book-2026). *UK Government*.

[24] Lakens D (2022). [Sample Size Justification](https://doi.org/10.1525/collabra.33267). *Collabra: Psychology 8(1), 33267*.

[27] Zinkevich M. [Rules of Machine Learning: Best Practices for ML Engineering](https://developers.google.com/machine-learning/guides/rules-of-ml). *Google for Developers*.
