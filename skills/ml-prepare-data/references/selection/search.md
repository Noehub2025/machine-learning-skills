# Define a baseline and limit the feature search

Chapter X · §§1–2 · [§§3–4](value.md) · [§§5–6](compression.md) · [§7](cost.md) · [Sources](cost.md#references)

**State what the design would change before deciding how to measure the value of a feature group.** Retiring a source requires knowing both whether other inputs can compensate and which computations can actually stop. A model may rely heavily on a column yet find a substitute after retraining. Removing all output columns of one group can still leave another group dependent on the same source.

A **prediction request** specifies an entity, time and target scope. A **feature group** comprises inputs considered together for a decision. A **design** includes the inputs, their generation and fitting procedures, the predictor and the handling of missing inputs. **Selection** determines which inputs to retain. **Compression** represents the necessary information with fewer coordinates or in a more compact form. The two can be combined. Compare each with a design that retains the original inputs.

## Where to start

| Task | First decision | Sections |
|---|---|---|
| Too many columns to retrain for each candidate | Choose a baseline, groups to screen first and stopping conditions. | §§[1.1–1.3](#11-start-with-the-decision-the-comparison-can-change), [2.1–2.4](#21-exclude-infeasible-candidates-before-narrowing-the-search) |
| Remove columns by importance rank | Identify the dependence the score measures and which candidates need refitting. | [§§3.1–3.4](value.md#31-interpret-the-comparison-underlying-each-importance-score) |
| Highly correlated groups or groups useful only together | Fix common inputs and choose individual and joint comparisons. | [§§4.1–4.3](value.md#41-hold-the-other-inputs-fixed) |
| Reduce dimensionality, lower numerical precision or compress sparse inputs | Determine what disappears, whether the model can exploit what remains and whether memory use can fall. | §§[5.1–5.4](compression.md#51-identify-the-resource-to-conserve), [7.2](cost.md#72-measure-computation-memory-latency-and-migration-separately) |
| Different features selected on successive runs | Compare lists, sources, aggregate performance and individual predictions separately. | [§§6.1–6.3](compression.md#61-repeat-the-choices-that-can-change) |
| Retire a source or reduce serving costs | Identify dependencies to remove together, attainable savings and evidence needed to switch. | §§[1.2](#12-group-features-according-to-what-would-change), [4.3](value.md#43-account-for-coverage-in-incremental-value), [7.1–7.4](cost.md#71-trace-costs-from-retained-inputs-to-their-sources) |

## 1. Define the baseline, selection unit and decision criteria

### 1.1 Start with the decision the comparison can change

Establish a usable baseline. For a deployed system, start with the inputs, update frequency and fallback behavior actually in use. Before deployment, construct a simple design with reliably available inputs. If the model also changes, add a comparison using the new model with the original features to identify gains possible without additional inputs.

| Decision | Minimum comparison | Evidence that affects the choice |
|---|---|---|
| Introduce a feature group | Current inputs with and without the new group | Whether the gain justifies extra fees, waiting time and failure risk |
| Simplify a design | Current design and a refitted design without the group | Whether loss remains tolerable and the anticipated resources can be released |
| Replace a source | Each source with the same remaining inputs, adding a design with neither if necessary | Which requests suffer from differences in coverage or the unavailability of one source |
| Limit dimensionality or storage | Original representation, a subset of original columns and compressed representations at different capacities | Which feasible design retains the necessary distinctions |
| Satisfy a new hard constraint | Compare compliant alternatives. The old design may remain a historical reference. | If use of the old design is prohibited, use a compliant fallback when evidence is insufficient. |

**Separate mandatory conditions from tradeoffs.** Establish minimum coverage, request types to protect, acceptable errors and resource limits. Then specify the smallest improvement worth paying for or the greatest loss acceptable for a saving. For a latency objective, use end-to-end latency as a decision criterion. A lower column count alone cannot establish success.

**For shared inputs, specify acceptance conditions per task.** Name the primary metric to improve, secondary tasks whose performance must hold and guardrail metrics that detect other unacceptable effects. Specify population, observation period, direction of improvement and allowed deterioration for each. An input with little value for the primary task may determine another task's performance. Throughout this chapter, lower loss $L$ is better. Check every mandatory requirement separately. An improvement in the weighted average cannot compensate for a breach.

### 1.2 Group features according to what would change

Several groupings of the same inputs can be appropriate. Choose the unit of the current decision before determining which columns to retain, transform or remove together.

| Basis | Consider together | Decision |
|---|---|---|
| Meaning | Encoded columns of one categorical field, paired directional components or coordinates of a representation | Whether to keep the information and which distinctions to preserve |
| Computational dependencies | A source field, ratios and interactions derived from it, cross-table aggregates and upstream scores | What must be removed or rebuilt if the source field disappears |
| Acquisition | Results returned by one external query, measurement or encoder invocation | Whether collection, calls, charges or inference runs can be reduced |
| Operating conditions | Inputs sharing a service, release batch or fallback | What would fail together and whether a substitute works independently |

Groups can overlap. Removing an interaction usually permits retaining its two inputs. Retiring either input requires addressing all dependent interactions. If a different source can supply a derived quantity, compare the revised computation as a separate alternative.

**Define what retirement covers.** A project may remove a model column, stop querying a source at prediction or prohibit the source during both training and prediction. A projection trained on that source, teacher scores or cached historical aggregates may meet one requirement but violate another. If the restriction extends to historical information, trace fitted parameters and reference data too. Column names alone cannot establish the scope.

Trace data and computation dependencies when retiring a source. If a restriction also prohibits indirect use of information through other inputs, examine reliance on retained inputs under [§4.2](value.md#42-specify-what-a-substitute-must-achieve).

### 1.3 Establish comparable conditions before selection

**Evaluate every design on the same set of prediction requests.** Fix prediction times, label definitions, outcome maturity, sample weights, key populations and evaluation procedures. Include requests that a new source cannot cover. Apply the path that each design would actually use. If abstention is allowed, retain those requests in the population and report both frequency and consequences under the agreed rules.

**Specify which training conditions remain fixed and which may be reselected.** Fixing model family, hyperparameters and other inputs helps isolate the effect of changing features at current settings. When deployment permits retuning regularization, tree depth or decision thresholds, give each design comparable search opportunities. A carefully tuned baseline and a hastily fitted candidate differ in development effort as well. If time or computation is a hard constraint, compare what each can deliver under the same limit.

**Restrict the data used for selection.** Apply the eligibility rules for each step to data-dependent generation, screening, clustering, dimension choice, transformations, early stopping and manual version selection. Apply entity and time restrictions within selection too. Repeat label-based column selection for each training set (Ambroise & McLachlan, 2002). For requests arriving individually, even full-table screening by variance or correlation exposes the distribution of future evaluation inputs (Moscovich & Rosset, 2022).

Permutation scores, attribution ranks and choices of representative columns count as selection when they inform removal. Changing the list after inspecting the final holdout requires fresh evidence independent of that choice.

To evaluate a selection procedure intended to run repeatedly, repeat selection inside each eligible training partition. Different runs may produce different lists. To evaluate a finalized input set, use requests excluded from its finalization. Both evaluations require isolating the feedback used for selection (Cawley & Talbot, 2010). See Chapter IX, §§[2](../fitting/scope.md#2-identify-which-steps-require-refitting), [3](../fitting/exclusions.md#3-generate-out-of-sample-features-within-the-eligible-training-data) for fitting boundaries.

## 2. Bound candidate generation and search

### 2.1 Exclude infeasible candidates before narrowing the search

For each group, specify what it adds to existing information, which requests might benefit, the sources it needs and whether its computations replace or augment existing work. Suspend a search when no plausible result would change the decision. For large sets of windows, thresholds, interactions or projection dimensions, start with a few choices representing distinct processes or resource levels. Refine only where the comparison could change the tradeoff.

Record the reason for exclusion so that later evidence can reopen the appropriate decisions.

| Reason | Decision supported | Limits |
|---|---|---|
| Unavailable by the cutoff, outside permitted use or exceeding a hard limit even in isolation | Exclude from current feasible designs. | Reassess a change of source, precomputation or conditional acquisition as a new design. |
| Constant by definition over the permitted range or exactly recoverable from retained inputs | Reduce redundant storage or retain one implementation. | The model may struggle to reconstruct the quantity. Sources may differ in coverage and failure conditions. |
| Constant, rare or duplicated only in current training data | Document the observed range. Defer if the model lacks support to learn differences. | Examine recent categories, seasonal states and rare costly cases separately. |
| High correlation, low univariate score or no preliminary improvement | Reorder the search while preserving justified alternatives and joint candidates. | These findings cannot rule out value in other combinations. |

Even two inputs identical in the observed data can differ at deployment. Compare creation times, delays, missingness mechanisms and independence of access. If the second copy supports failover, evaluate the primary, backup and switching rule together.

### 2.2 Match the screening method to the question

| Question | Method | Use of the result |
|---|---|---|
| Where should a search in very high dimensions begin? | Screen by coverage, dispersion, univariate association or mutual information. | Reduce the pool. Keep groups with joint evidence eligible even if all their columns score poorly alone. |
| Which columns convey similar information? | Group by definition, common source or similarity and compare representatives. | Check both coverage and substitutability. When clustering columns by correlation, specify how to measure similarity, handle missing values and select representatives. |
| Which original columns could be used directly? | Sparse regression, group penalties or model-based ranking | Generate several subsets. Compare them with the intended deployment model before accepting the screening model's preferences. |
| What does a group add for a specified model? | Add, remove, exchange or jointly replace groups with other inputs fixed. Refit each design. | Concentrate work on feasible alternatives. Record the input set against which each gain was measured. |

Univariate screening is often inexpensive but can miss variables useful only conditional on other inputs. Keep essential background variables and examine whether additional inputs explain residual error. If two candidates work only together, one-at-a-time residual checks can still miss them. Include the combination directly (Guyon & Elisseeff, 2003, Fan et al., 2009, Brown et al., 2012).

**Choose the unit of penalization before using sparse models to screen.** When penalties depend on coefficient magnitude, input scale changes the coefficient required for a given predictive effect. Define a meaningful change for each variable and use it to scale inputs or set penalty weights. For fields expanded into columns that should enter or leave together, group lasso penalizes the norm of each coefficient vector. Account for group size and within-group scale. Elastic net can retain correlated inputs together but cannot guarantee all-or-none selection. For overlapping groups, specify whether the same coefficient enters every relevant group penalty or is decomposed into group-specific components. These alternatives affect which combinations can be selected (Zou & Hastie, 2005, Yuan & Lin, 2006, Jacob et al., 2009).

Along a regularization path, distinguish deploying the penalized model from retraining on columns with nonzero coefficients. Retraining reestimates coefficients and may use a different model. Choose subset size under the intended procedure. Select any threshold for dropping small nonzero coefficients within the permitted selection data too.

Tree split gains can favor columns with more candidate split points. Training rankings may reflect noise fitting. When screening methods rely on different principles, retain a few combinations where they disagree most for further comparison. Requiring unanimous selection can exclude useful candidates (scikit-learn, *Permutation Feature Importance*).

### 2.3 Allocate the comparison budget

**To reduce the cost of an existing design, start with whole groups.** Prioritize groups whose removal might eliminate a query, encoding step or relational computation. If the loss is excessive, subdivide the group or seek a cheaper substitute that preserves most of its value. Reassess incremental value and avoidable cost for remaining groups after each accepted removal. **Choose the next removal relative to the current set. Measure cumulative loss against the original baseline.** The loss allowance applies to the entire sequence.

**When individual refits are expensive, remove groups in batches and bisect failed batches.** Organize groups by dependencies and screening results. Refit after removing a batch. Provisionally accept the removal if cumulative loss and all guardrail metrics remain within limits on selection data. Otherwise restore the preceding set, divide the batch in half without splitting indivisible groups and try one half.

Continue from the updated set after each accepted removal. If removing the entire second half would reproduce a known failure, subdivide it directly. Retain indivisible groups whose removal failed. Two halves removable separately may fail together ([§4.1](value.md#41-hold-the-other-inputs-fixed)). Bisection orders the search without guaranteeing a minimal feasible set. Check the final design on data excluded from the search.

**When starting with few reliable inputs, compare additions by group.** Keep the same existing inputs within each comparison. Reserve budget for joint additions and replacement of one group by another when justified. One-step forward or backward searches depend on their starting point and order. Even the largest immediate improvement at each step can lead to an inferior final set (Kohavi & John, 1997, Das & Kempe, 2018).

**With few feasible combinations, compare all meaningful ones.** For constrained optimization, distinguish the training objective, a limit on selected columns and actual cost. A subset optimal for the specified training objective still needs evaluation on new requests. In linear regression simulations, the relative performance of best subset selection, forward stepwise selection and lasso varied with conditions including the signal-to-noise ratio (Hastie et al., 2020).

**Retain opportunities to reconsider low early rankings.** A preliminary screen can reduce search iterations, training examples or model complexity. Change the screen if it removes minority groups, truncates necessary history or prevents interactions from contributing. Reserve full-budget comparisons for close candidates, different learning speeds and different dependencies (Li et al., 2018).

### 2.4 Define stopping rules and state what remains unresolved

Set limits on candidate count, total computation and manual revisions before searching. A budget in model fits must include internal selection, repeated fits, compression dimensions and fallback paths. Time the screening itself. Bommert et al. (2020) compared 22 filters across 16 high-dimensional classification datasets and found no consistently dominant class. The SelectArena preprint reports predictive performance, runtime and stability separately for tabular data (Schäfer et al., 2026). Use these results to order trials within their scope. They cannot establish a universal ranking.

| Reason for stopping | Defensible conclusion |
|---|---|
| A design meets all constraints and the savings target. | For a feasibility objective, stop expanding the search. Confirm delivery criteria under the planned evaluation before adoption. |
| No permitted single addition, removal or substitution reaches the improvement threshold. | Gains are insufficient within the examined range. State whether joint changes were considered. |
| Available evidence cannot resolve candidate differences. | The alternatives remain indistinguishable. Identify requests or labels that could change the choice. |
| Time or computation is exhausted. | List completed feasible designs and outstanding comparisons. Disclose if none has demonstrated feasibility. |

If the only reason to continue is that the best score is still rising slowly, reconsider selection bias. Each revision based on the same feedback increases the chance of selecting a fortuitous result. Evaluate the entire search procedure as planned or use independent data after finalizing a design. The winning margin during search remains unconfirmed (Cawley & Talbot, 2010, McLatchie & Vehtari, 2024).
