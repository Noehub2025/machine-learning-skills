# Continue a model design across sessions

## Find the current plan

Resume from the supplied record when it identifies the open choice. If an overall plan delegates the choice to a model record, follow its link. For a missing location, use the project's instructions and shared index, usually `nh-ml/index.yaml`. If the index is missing or incomplete, search existing decision notes and headings before creating a plan.

Read what the project adopted, which alternatives remain open, and what result or decision was needed next. Check new evidence against the conditions of that decision. Follow a link to a run, data finding or research note when it could change the next step.

## Save the plan for the next decision

Update the existing model plan in place. A single project plan can hold the design if it already covers the model. For a separate model record, keep the detailed settings there. Give the caller the record location, model interface, recommendation, evidence and remaining decision for the overall plan.

Record what the model must predict, the relevant input or training constraints, the choices already approved and the recommendation awaiting a decision. Keep the strongest remaining alternative and the evidence or assumption that separates it from the recommendation. End at the specific open question, measurement or approval and explain how its outcome would affect the plan.

If an outside finding changes the design, link the project research note where it affects the choice. `ml-research` maintains reusable research in the project's research collection, normally `nh-ml/research/` under the shared convention. If a finding was returned but could not be saved, record its source and that limitation. Keep run settings and measurements at their existing locations and link them. When a premise changes, revise the affected choice and flag any other saved decision that relied on it. Preserve unrelated decisions and distinguish a proposed change from one the project has adopted.

Save the plan before its index. [Register or repair the entry](#register-a-new-or-missing-plan) only for a first plan or a missing or misleading entry. If saving fails, return the handoff and identify what remains unsaved.

## Register a new or missing plan

For a first plan without an existing home, use `nh-ml/decisions/<question>.md` under the shared convention. Add or repair the saved plan's entry in the root index with the existing format. In a new `index.yaml`, use a `records` list with `question`, `read_when` (a list), and `path` relative to the index. Include a reuse restriction when it affects the decision. Preserve unrelated entries and merge concurrent changes before writing.

When establishing the shared location, tell future contributors where to find both the root index and the project's research collection in the existing project guide. Use `nh-ml/index.yaml` and `nh-ml/research/index.yaml` under the shared convention; keep any established research location. The first research save creates its index and registers it once in the root.
