# Fit and export a small rule set

Chapter VIII · [§1](selection.md) · [§2](additive.md) · [§3](factors.md) · [§4](groups.md) · [§5](kernels.md) · **§6** · [§7](review.md)

Set rule and path limits in §6.1. Choose growth, actions and pruning in §6.2. For a fixed leaf budget use §6.5. Check the exported rule at split boundaries in §6.6.

Reported checks used scikit-learn 1.7.1 and 1.9.0. The 1.8.0 discussion relies on the fix and its test.

## 6. Deliver a limited set of rules that can be executed individually

### 6.1 Turn rule requirements into checkable constraints

If the task only calls for understanding average changes, consider the curves in §2. When each decision must follow conditions a reviewer can transcribe, execute step by step, and trace to the rule responsible for an exception, list the permitted raw fields, tests, leaf actions, and default handling first. If the rule form is fixed, estimate its cut points and leaf actions directly. Search over trees only when the test order, fields, or branch structure may vary.

**When to use an ordered rule list.** If every split divides the current domain into two mutually exclusive and exhaustive parts, the tree's leaf regions do not overlap. When a few exceptions take priority, compare an ordered rule list. Its conditions may overlap. Apply the first matching action from the top and otherwise use the default. For $M$ nondefault rules, let $p_j$ be the probability of reaching rule $j$. At one test per condition, the expected test count is $\sum_{j=1}^{M}p_j$ with worst-case upper bound $M$. Rare exceptions can force many requests to scan the whole list. Include short-circuit evaluation and field costs for compound conditions. The Certifiably Optimal Rule Lists (CORELS) method of [Angelino et al. (2018, pp. 7–8, Equation 4)](https://www.jmlr.org/papers/volume18/17-716/17-716.pdf#page=7) minimizes training misclassification rate plus a list length penalty for binary classification with given candidate conditions. Its optimality guarantee does not directly cover worst-case execution cost.

A binary tree with $L$ leaves and two children at every internal node has $L-1$ internal nodes and $2L-1$ total nodes. Maximum depth $D$ counts root-to-leaf edges. Let leaf $l$ have depth $d_l$ and probability $\pi_l$ of receiving a target request. With one test per internal node and termination at the first leaf reached, consider these separate budgets.

| Review question | Quantity | Important distinctions |
| --- | --- | --- |
| How many complete rules will be released? | One per root-to-leaf path, $L$ in total | Merging identical actions requires rechecking coverage and exceptions. If probabilities must also match, equal actions may not suffice |
| How many tests must a file or manual accommodate? | $L-1$ tests in the tree and $\sum_l d_l$ condition occurrences when expanded into separate conjunctions | Expansion repeats shared prefixes and can change the cost of sequential scanning |
| How many tests does one request require at most and on average? | Maximum $D$, mean $\sum_l\pi_l d_l$ | A depth limit only gives $L\le2^D$. With only a leaf limit, an extremely unbalanced tree can reach depth $L-1$ |
| What raw information must be acquired? | Let $F_l$ be the distinct raw fields required by the path. Separate on-demand acquisition costs $\sum_{j\in F_l}c_j$ | Read a field once despite repeated tests. Derived quantities may require several raw fields. Charge bundles and prefetching as they occur on actual requests |
| Which exceptional paths require verification? | Check missing values, unknown categories, out-of-range inputs, read timeouts, and restricted access separately | Valid paths unused in training may occur in production. Denied access and a successful read revealing a missing value may require different actions |

Express hard constraints as feasibility conditions before search. For a path acquisition budget $B$, let $F_t$ be the fields already acquired at node $t$. To evaluate test $s$, identify its dependencies $G_s$. For cacheable fields billed separately, the additional cost is $\sum_{j\in G_s\setminus F_t}c_j$. Exclude the test if cumulative cost would exceed the limit. An average cost penalty in the objective still requires a separate worst-path check. Track the state needed for latency, permissions, and bundled charges. See [Xu et al. (2013)](https://proceedings.mlr.press/v28/xu13.html) on feature acquisition costs. Their nodes can be classifiers, so the model is more general than a rule tree testing a single column per node.

**Comparison with a small ensemble.** If all $T$ trees must run, sum their node counts, leaf counts, and traversed depths. Charge acquisition over the union of fields on all paths for the current request. The bound $\sum_t D_t$ may exceed the attainable test count because the deepest paths in different trees can be incompatible. A single decision table requires the common refinement of leaf regions across trees and the resulting aggregated actions. Summing leaf counts alone cannot determine the final rule count. When a shallow tree imitates an ensemble, assess it directly on the true target and check all mandatory rules. If faithful replication is also required, an average agreement rate cannot compensate for an unauthorized action change.

### 6.2 Distinguish growth limits, leaf actions, and pruning objectives

For classification, let $W_{tc}$ be the total weight of true class $c$ at node $t$, with total node weight $W_t>0$ and $p_{tc}=W_{tc}/W_t$. Equal-cost classification can choose the class of greatest weight. For permitted actions $\mathcal A_t$ and cost $C(a,c)$ of action $a$ when the true class is $c$, minimum empirical total cost at the leaf is

$$
R_{\rm act}(t)=\min_{a\in\mathcal A_t}\sum_c W_{tc} C(a,c).
$$

Reselecting leaf actions for a fixed partition can only improve or preserve cost under **the same empirical weights and costs**. When splitting uses Gini impurity, check the full delivered actions against the cost requirement. Training weights chosen to change class contributions also change leaf frequencies. Treating cost-adjusted frequencies as population probabilities and applying costs again risks double counting.

| Known constraint | Starting procedure | Additional checks |
| --- | --- | --- |
| At most $D$ tests per path | Set `max_depth=D` first and then a leaf limit | Check heterogeneous field costs and mutually exclusive fields when considering candidate tests |
| At most $L$ published paths | Compare `max_leaf_nodes=L` with growing fully and pruning to at most $L$ | The former expands the leaf with greatest current gain. The latter can only remove existing subtrees |
| Leaves must also supply probabilities, means, or tail quantiles | Set minimum support for the statistic, then compare doubling and relaxing that minimum | Check row count, total weight, independent entities, and tail events separately. One heavily weighted row cannot supply several independent observations |
| Hard constraints on fields, directions, or combinations | Exclude forbidden fields from the dependency graph before restricting splits and leaf actions | `max_features` only controls candidate column sampling. Without path-specific exclusion support, restrict the entire field set in advance or use a search procedure that expresses the constraints |

**Reported check of how encoding consumes path budget.** [Single trees in scikit-learn 1.7.1](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/doc/modules/tree.rst#L428-L434) lack native subset splits for unordered categories. Use eight values with one row each, input `np.eye(8)` and labels `np.repeat([0,1],4)`. Fitting `DecisionTreeClassifier(max_depth=h, random_state=0)` for $h=1,2,3,4$ misclassified 3, 2, 1, and 0 rows respectively. Each one-hot test isolates at most one remaining value. Below depth 4, some path must retain both classes, giving at least $4-h$ errors. If a single column can test membership in the predetermined set $\{0,1,2,3\}$ directly, depth 1 suffices for zero errors. Results agreed in 1.7.1 and 1.9.0. The set here tests expressive capacity. Reselect it within each training fold if learning membership from labels.

Compare [factor splits in rpart 4.1.24](https://github.com/cran/rpart/blob/4.1.24/src/gini.c#L245-L298). On export, check level order and encoding in [`csplit`](https://github.com/cran/rpart/blob/4.1.24/man/rpart.object.Rd#L66-L79). Code 1 means left, 3 means right, and 2 means a level unseen at this node or undefined. Check whether [surrogate splits for missing values](https://github.com/cran/rpart/blob/4.1.24/man/rpart.control.Rd#L41-L55) add tests or fields.

For integer limits, scikit-learn 1.7.1 [requires](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_classes.py#L104-L121) `max_depth` of at least 1 and `max_leaf_nodes` of at least 2. If only one leaf or no tests are permissible, estimate a constant action directly or verify a tree pruned to its root.

In scikit-learn 1.7.1's [`DecisionTreeClassifier`](https://scikit-learn.org/1.7/modules/generated/sklearn.tree.DecisionTreeClassifier.html), numerical monotonicity constraints apply to positive-class probability in binary classification. Check class order and whether inputs may be missing. A single-column parameter cannot guarantee requirements involving multiple classes, exception branches, or relationships across raw fields. Retain all eligible fields, set `splitter="best"`, and specify `random_state` to separate search path changes from column sampling and random tie breaking.

**Cost-complexity pruning.** Following the subtree comparisons of [Breiman et al. (1984)](https://www.routledge.com/Classification-and-Regression-Trees/Breiman-Friedman-Olshen-Stone/p/book/9781138469525), let $T$ be the current tree, $\mathcal L(T)$ its leaves, and $r(t)$ the node risk used by the implementation. Define

$$
R(T)=\sum_{l\in\mathcal L(T)}r(l),\quad
R_\alpha(T)=R(T)+\alpha\,\#\mathcal L(T).
$$

Collapsing subtree $T_t$ rooted at $t$ with $L_t>1$ leaves into a single leaf increases risk by $r(t)-R(T_t)$ and removes $L_t-1$ leaves. The two structures tie at

$$
\alpha_t=\frac{r(t)-R(T_t)}{L_t-1}.
$$

Find the smallest effective value, prune the corresponding branch, and recompute affected ancestors at each step. The guarantee applies only to comparable subtrees of the given initial tree under the specified risk. The path cannot recover branches barred during growth or alternative root splits never considered.

In the [scikit-learn implementation used here](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_tree.pyx#L1677-L1747), $r(t)=W_t I(t)/W_{\rm root}$ where $I(t)$ is the training criterion's impurity. For Gini impurity, $I(t)=1-\sum_c p_{tc}^2$. Thus `ccp_alpha` has the scale of impurity normalized by total weight. Trees with equal misclassification counts can have different risks. For squared-error regression, multiplying the response by $a$ scales this risk and effective pruning parameters by $a^2$ for fixed partitions. Regenerate the path after changing criteria, units, or relative weights.

**Select within folds.** [`cost_complexity_pruning_path`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_classes.py#L632-L671) refits a tree with `ccp_alpha=0` on the supplied data. Construct a separate path within each training fold. Prespecify complexity budgets and, for each budget, find the smallest effective parameter on that fold's path that meets it. Refit and check actual leaf count, maximum depth, and fields. Alternatively, fix a parameter grid in common units in advance. A path generated from all responses cannot provide fold-independent candidates simply by fixing positions along it. After selection, repeat the chosen procedure on the final training records. Save full-precision parameters and actual subtrees. Rounded table entries cannot reliably reconstruct critical values.

### 6.3 Why a greedy tree can err when four leaves suffice

**An exhaustive counterexample.** Take all eight combinations of binary fields $A,B,C$, each repeated five times. Set $Y=B$ when $A=1$ and $Y=C$ otherwise. Add binary $D$ equal to $Y$ on the first four rows of each combination and $1-Y$ on the last. This finite input tests search behavior with all four columns available. The synthetic column $D$ controls association strength. Never generate a real prediction input from the outcome being predicted. The explicit rule reads $A$ first and then $B$ or $C$ by branch. It has depth 2, four leaves, and no errors in 40 rows.

At the root the classes are equally frequent. Splitting on $A$ preserves this balance in both branches and gives zero Gini decrease. Splitting on $B$ or $C$ reduces impurity by $1/8$. Splitting on $D$ yields positive fractions of 0.8 and 0.2 and a reduction of $0.5-0.32=0.18$. The greedy choice is therefore $D$. The best immediate gain leaves too little depth to test $A$ and then the corresponding field.

**Reported check.** `DecisionTreeClassifier(max_depth=2, random_state=0)` chose $B$ on both sides. From left to right the four leaves had counts $(13,7,7,13)$ and positive fractions $(1/13,3/7,4/7,12/13)$. Majority decisions agreed with testing $D$ alone and still misclassified eight rows. Retraining on the first three columns without $D$ chose $B$ first and made ten errors. Removing the tempting field failed to induce selection of the zero-gain root.

| Effective parameter from path (displayed) | Sum of leaf risks on path | Leaves on path | Leaves after refitting with unrounded parameter |
|---:|---:|---:|---:|
| 0 | 0.26373626 | 4 | 4 |
| 0.02813187 | 0.29186813 | 3 | 2 |
| 0.02813187 | 0.32000000 | 2 | 2 |
| 0.18000000 | 0.50000000 | 1 | 1 |

The two subtrees had exactly equal pruning costs. The path recorded two pruning steps. At positive parameter values, fitting [stops only when the next effective parameter strictly exceeds the supplied value](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_tree.pyx#L1576-L1587). Selecting the first occurrence of the duplicate value therefore cannot produce three leaves here. Another special case is that [`ccp_alpha=0` skips pruning entirely](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_classes.py#L610-L629). Some leaf counts may have no deployable parameter.

### 6.4 When to spend more on tree search

With a finite set of legal tests and risk additive over subtrees, a small exact search can answer a question tuning alone cannot settle. What is the minimum number of errors under the depth and leaf limits?

Let $S$ be the observations at a node, $h$ the remaining depth, and $L$ the maximum number of leaves available. Let $r(S)$ be the lowest total cost attainable by one leaf. Test $s$ partitions $S$ into nonempty sets $S_s^-,S_s^+$. Allowing early termination gives

$$
F(S,h,L)=\min\left\{r(S),\
\min_{s,\,1\le j<L}\left[
F(S_s^-,h-1,j)+F(S_s^+,h-1,L-j)\right]\right\}.
$$

Take only the first term when $h=0$, $L=1$, or no legal test remains. With path costs, ordering dependencies, or permitted leaf-action intervals, the state must include the history needed to decide later feasibility. Constraints coupling leaves can require jointly comparing multiple subtree solutions. Adding the separate minima on each side can yield an infeasible result. The reported comparison enumerates all choices for §6.3's four binary fields under equal misclassification costs.

The minimum is eight mistakes with three leaves and zero with four. At depth 2 with four leaves and no training errors allowed, changing the search method has clear value. With at most three leaves, more greedy seeds cannot eliminate the errors. This result concerns the specified fields and truth table only and gives no guarantee for a new population.

**Before expanding search.** If legal tests cannot separate records with conflicting actions, compute the minimum single-leaf error in each indistinguishable set and sum the minima for a lower bound across all permitted trees. If the bound already exceeds the limit, revisit fields, exceptions, or requirements. If the bound is acceptable but the greedy tree exceeds the limit, try limited lookahead, dynamic programming, or branch and bound. [Demirović et al. (2022, MurTree)](https://www.jmlr.org/papers/v23/20-520.html) constrain both depth and node count. [Lin et al. (2020, Generalized Optimal Sparse Decision Trees, GOSDT)](https://proceedings.mlr.press/v119/lin20g.html) address sparsity penalties and several classification objectives. [Babbar et al. (2025, Sparse Lookahead for Interpretable Trees, SPLIT)](https://proceedings.mlr.press/v267/babbar25a.html) study reducing search cost by optimizing part of the depth. Check the actual predicates and objective first. Restricting continuous fields to pregenerated cut points narrows the scope of optimality.

For minimization, suppose a time-limited search yields a credible lower bound $B_{\rm lo}$ and a verified feasible solution worth $B_{\rm hi}$. Equal bounds prove optimality in this search space. If $B_{\rm hi}$ satisfies the hard limit, proceed to independent predictive validation. If $B_{\rm lo}$ strictly exceeds the limit, the space contains no qualifying solution. Other cases remain unresolved. The bounds and requirement must use the same objective and data. A lower bound on empirical risk with a leaf penalty cannot be compared directly with an unpenalized future error rate limit. A timeout without a feasible solution also leaves infeasibility unproven.

### 6.5 Compare growth limits and pruning under one leaf budget, then estimate the cost of a small forest

**Reported check of the cost of a limited rule set.** Use scikit-learn's [`load_wine`](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_wine.html) for the [University of California, Irvine Wine dataset](https://archive.ics.uci.edu/dataset/109/wine). Its 178 rows have 13 physicochemical measurements and one of three cultivars as target. Use `StratifiedShuffleSplit(n_splits=1, test_size=.25, random_state=42)` to allocate 133 rows to training and selection and 45 to fixed verification. Preserve the returned order. Path count supplies the rule budget for comparing prediction and execution. No monetary costs are assigned to the real measurements.

Within the 133 rows, use `StratifiedKFold(5, shuffle=True, random_state=7)`, fitting only on each fold's training portion. Both procedures use `DecisionTreeClassifier(criterion="gini", splitter="best", random_state=0)` with no reweighting, a minimum of one row per leaf, and the remaining defaults for this chapter's version. One sets `max_leaf_nodes=L`. The other starts with the pruning path for the fold's tree without a leaf limit, refits in increasing parameter order, and takes the first tree actually containing at most $L$ leaves. Pool out-of-fold errors by row and count all internal nodes visited by out-of-fold requests. After selection, repeat the same fitting procedure on all 133 rows.

| Leaf limit | Growth limit, out-of-fold errors | Post-pruning, out-of-fold errors | Growth limit, total out-of-fold tests | Post-pruning, total out-of-fold tests | Final post-pruned leaves |
|---:|---:|---:|---:|---:|---:|
| 2 | 51 | 65 | 133 | 80 | 1 |
| 3 | 21 | 20 | 219 | 219 | 3 |
| 4 | 19 | 18 | 266 | 266 | 4 |
| 5 | 16 | 15 | 320 | 298 | 5 |
| 6 | 16 | 15 | 348 | 346 | 5 |
| 7 | 16 | 15 | 348 | 346 | 7 |
| 8 | 16 | 15 | 348 | 346 | 8 |

On the full training set, the pruning path contained 8, 7, 5, 4, 3, and 1 leaves in succession. A two-leaf ceiling therefore produced a single class under post-pruning. Minimizing out-of-fold errors, then tests, then leaf limit selected post-pruning with a five-leaf limit. The refitted `ccp_alpha` was about 0.01441103. This tree is ineligible if single-row leaves are forbidden. Include the support requirement within folds and repeat the comparison in that case.

To measure execution costs, use the same 45 rows for a tree limited during growth to the same budget and a random forest of three shallow trees. The forest used `RandomForestClassifier(n_estimators=3, max_depth=2, max_features="sqrt", bootstrap=True, random_state=0, n_jobs=1)`. Count every internal node visit as a test. Count field reads assuming each coordinate is independently cacheable, deduplicating across trees within each row. All three procedures selected the class of highest probability.

| Delivered model | Total nodes | Total leaf paths | Maximum observed tests per row | Tests on 45 rows | Field reads on 45 rows | Errors |
|---|---:|---:|---:|---:|---:|---:|
| Five-leaf limit during growth | 9 | 5 | 3 | 103 | 103 | 2 |
| Five-leaf limit after pruning | 9 | 5 | 3 | 103 | 103 | 2 |
| Three trees of depth at most 2 | 19 | 11 | 6 | 258 | 182 | 7 |

On this split, probabilities from the two single trees agreed elementwise on all 45 rows despite a one-error difference out of fold. The post-pruned tree's path lengths were $(1,3,3,3,3)$. Writing each independently requires 13 condition occurrences. The tree has only four internal nodes across three levels of tests. Each forest tree was shallower, yet combined execution cost considerably more. A five-path limit rules out this forest directly. If the only requirement is one final decision table, convert it first and check feasibility. The tree limited during growth and the forest illustrate execution costs. The three models did not undergo a common full tuning procedure.

**Structural stability.** Fix the five-leaf growth limit and 45 requests. For each $s=0,\ldots,99$, sample training rows with replacement using `np.random.default_rng(s).integers(133, size=133)` and refit in draw order, keeping the tree's random state at 0. The original root split on `color_intensity` at 3.819999933242798. Of 100 trees, 63 retained that first field and only 16 also retained the exact cut point. Relative to the original tree, each refit changed the predicted class on an average of 4.04 of the 45 held-out requests. If the first test triggers an expensive process, review root field changes separately. If only actions matter, inspect which requests changed. This resampling probes sensitivity to training records. The 100 results do not constitute 100 independent validation sets.

### 6.6 Which result governs after rule export?

Before converting a tree to a manual, Structured Query Language (SQL), or another scoring program, record each node's raw field dependencies, type conversions, cut point precision, comparison direction, and missing branch. Save class identities, numerical outputs, and the mapping from outputs to actions at every leaf. Compare three sources independently, using the original model's prediction interface, the exported rules executed separately, and the outcome required by the specification. Agreement between the model and the rules establishes consistency only on those requests.

**Reported check 1. Rounding a text export can change the rule.** Fit `DecisionTreeClassifier(random_state=0)` on one column $(0,0.007)$ with labels $(0,1)$. The internal cut was 0.0035000001080334187. [`export_text` defaults to two decimal places](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_export.py#L983-L1004), displaying the left branch as `feature_0 <= 0.00`. At 0.002 the model returned class 0 and a literal transcription returned class 1. Text depth limits can also [omit entire subtrees](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_export.py#L1132-L1165). If delivery requires fixed decimal precision, limit candidate cut points to those publishable at that precision or revalidate the entire converted tree. More decimal places cannot substitute for input type conversion.

**Reported check 2. A recorded path can disagree with the leaf reached.** This check uses dense single-column inputs in scikit-learn 1.7.1 without monotonicity constraints. If training saw no missing values in the column at the split, the [best splitter](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_splitter.pyx#L456-L475) sends missing values left when the left child has strictly more rows. Prediction through [`apply`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_tree.pyx#L976-L1000) reads this flag explicitly. The same version's [dense `decision_path`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_tree.pyx#L1098-L1123) uses a direct `<=` comparison, which returns false for NaN.

The check trained a one-split classifier on inputs 0, 0 and 1 with matching labels. It then predicted one missing value.

The prediction reached left leaf 1, but the path matrix marked root 0 and right leaf 2. Before using the path for audit explanations or downstream field read estimates, replay branches and check against `apply` and final predictions. The §6.5 path counts were checked against reached leaves row by row on a verification matrix without missing values. The discrepancy above applies to the dense path in 1.7.1.

**Upgrade check.** The [scikit-learn 1.8 release notes (#32280)](https://scikit-learn.org/1.8/whats_new/v1.8.html) list the fix. In the relevant node loop, `_decision_path_dense` in both [1.8.0](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/tree/_tree.pyx#L1108-L1125) and [1.9.0](https://github.com/scikit-learn/scikit-learn/blob/1.9.0/sklearn/tree/_tree.pyx#L1106-L1123) checks for NaN first and then reads `missing_go_to_left`. The branches match line for line. The reported rerun with 1.9.0 retained `[1]` for `apply` and `[0]` for `predict`, but the path changed to `[[1,1,0]]`.

Following the [regression test shipped with 1.8.0](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/tree/tests/test_tree.py#L1667-L1675), fit `DecisionTreeRegressor(random_state=0)` with one column $(0,\mathrm{NaN},\mathrm{NaN},2,3)$ and responses $(0,0,0,1,1)$. When all training rows have equal positive weight and occur once, the path matrix column sums should equal `tree_.n_node_samples`. Both fits had node counts $(5,3,2)$. Path column sums were $(5,1,4)$ in 1.7.1 and $(5,3,2)$ in 1.9.0. This replays the 1.8.0 dense-input test on 1.7.1 and 1.9.0. The 1.8.0 package itself was not run.

**A separate leaf for missing values.** Another fit in 1.7.1 on $(0,1,\mathrm{NaN})$ with labels $(0,0,1)$ gave a positive infinite root cut. Finite value 2 went left and missing values went right. This [split isolates missing values on one side](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_splitter.pyx#L480-L501). If the exporter cannot represent infinity, rewrite it as an explicit missing-value test within the agreed input domain and verify before deployment.

**Independent replay.** For the five-leaf post-pruned tree in §6.5, save each path as tuples of `(field index, original cut point, required direction, missing goes left)`. Retain original leaf indices and the class table. Several leaves can share a class. Checking both leaf and action detects wrong paths that happen to return the right class. Replay the exported paths on each validated row. Convert dense numeric features to the prediction precision first. For missing inputs use the saved direction. Require exactly one matching path. Compare the leaf and action separately. This check assumes the class order and error costs match the rule for choosing the action.

For each of the four internal nodes, take the first training row in the current order that reaches it. Replace the tested field in turn with the original cut point, its `float32` representation, the two adjacent representable values around that representation, and NaN. Together with the original 45 rows this yielded 65 calls. Each matched exactly one path, returned the leaf from `apply` and the class from `predict`. All 20 replacements reached their intended nodes. Some replacements coincide after conversion, so 65 counts calls. If ancestors reuse the field, confirm that each replacement still reaches the intended node. To verify reachable boundaries, intersect all ancestor conditions first.

**Coverage and exceptions.** Over the legal numerical domain, prove at each split that the two child conditions are mutually exclusive and cover the parent domain. Assign missing values separately. Recursing to the leaves then proves exactly one match per legal input. For categorical fields check the training dictionary, native subset splits, or encoded combinations. Replay unseen values, known rare values, missing values, and prohibited values separately. When adding priority exceptions, human review, or default rejection, specify precedence and what happens if nothing matches. Under priority ordering, rule $j$ applies to its original condition set minus the regions already covered by the preceding $j-1$ rules. Check for unreachable rules and for new default paths accepting prohibited requests. Probability delivery requires checking probability vectors at every leaf. Matching classes alone cannot establish compliance. For a cost matrix or custom threshold, export the corresponding actions and calculation rules in place of the example's majority rule.

[Jiang (2026) at DoorDash](https://careersatdoordash.com/blog/doordash-fraud-insights-from-building-a-real-time-rules-engine/) describes historical backtesting, live shadow execution, and controlled experiments in a common rules engine. Run an exported tree alongside existing rules on the same requests. Initially log discrepancies only, then decide whether to expand exposure. The account describes rule execution and release procedures without establishing predictive superiority for any tree learning algorithm. Replay can identify the action a historical request would have received. If the action changes subsequent outcomes, replay alone cannot establish the counterfactual outcome of another action.
