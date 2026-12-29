# Recommend a model the caller can implement

## Identify what can change

Establish the unit of prediction, required output, prediction time, population, quality measure and operating limits. Check which observations and labels are available at each stage. Use the project's approved comparison procedure. Distinguish requirements from choices made by the current implementation. When a prior decision still applies, use it.

For an existing predictor, identify what limits performance. Compare the proposed change with keeping the predictor. If changing the family cannot address the limitation, explain which information, evaluation rule or system decision needs attention.

## Distinguish candidates

Start from what the inputs already represent. Identify which relationships remain to be estimated and the independent observations that support them. Reject infeasible options. Treat the project's current software as a starting point. Change implementation when behavior, feasibility or measured performance justifies the cost.

A model choice can justify different input features. Specify the smallest useful change, the relationship it exposes, its availability and its fitting cost. If the user fixes the inputs, work within that interface. If comparing complete approaches, give each predictor appropriate features under the same information rules. To attribute a gain to the predictor alone, also compare on common inputs when meaningful.

Prefer evidence on the intended population, metric and operating conditions. Identify the strongest feasible alternative. Explain which observation favors the recommendation over it. A plausible mechanism can justify a trial even when the evidence cannot rank the candidates. In that case give a provisional preference, name the assumption behind it and describe the comparison that would reverse it. Separate the predicted winner from the most informative first trial.

## Specify the starting configuration

Give the caller concrete choices for each applicable item.

1. Identify the estimator, implementation, relevant version assumptions, required fields and transformations. Specify the training unit, target scale, loss, weighting and treatment of missing supervision.
2. Set the parameters that control capacity, regularization and fit. Include numerical starting values or a rule the caller can evaluate from known inputs. Identify any consequential defaults. Use the selected method's guidance. Check that the solver, constraints and output type work together.
3. Specify how to fit transformations, select the stopping point, refit and identify the state used at prediction. Trace an ordinary request and any fallback through the delivered output. If testing removal of a source, exclude it from derived fields, routing and backups too. For multiple records per candidate, specify how they affect retrieval, cutoffs, scoring and duplicate removal. Check resource limits on all paths.
4. Give the first adjustment, its direction or range, which settings must change together and what observation justifies the change. Use the project's quality measure and actual latency, throughput or memory requirements. Specify when to stop or switch.

Give an alternative enough detail to explain the choice. When recommending a comparison, supply a credible starting configuration for each side. Match data access, validation units and deployment requirements. Explain any different budgets. Complete configurations suffice for selection. If the recommendation depends on a causal explanation, specify a control that separates it from a competing explanation and how to interpret each result.

Identify the procedure and fitted version covered by each result. A comparison can support choosing a refit procedure. The final fit on more data still requires its own release checks.

A missing project measurement calls for a check by the caller. Give the expected direction if asked, together with the assumption and limits of that forecast. Leave the outcome open until measured.
