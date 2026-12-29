# Try Machine Learning Skills by NoeHub

Open the extracted directory that contains this guide and the `skills/` folder. In a source checkout, use the prepared directory created by the build command in the main README.

The bundle uses the MIT + No Capture License (MITNC-1.1). Read `LICENSE` in the bundle root for eligibility and redistribution terms. Keep that file with any skills you copy.

1. Make the contents of `skills/` available to your agent. Keep the nine `ml-*` directories and `paper-methods/` side by side. If your agent accepts paths, you can point it directly at the entry below.
2. Try this request in a project where the agent can read those files.

   > Read `skills/ml-design-validation/SKILL.md`. Each customer has several orders. We need to predict the first order for a new customer. Our test set contains random orders. Explain which records to separate, what to measure and what extra information you need. Give advice only.

   Look for a distinction between new customers and new orders from known customers. A useful answer also asks when predictions are made and which past orders are available.
3. To coordinate several decisions, start with `skills/ml-workflow/SKILL.md`. Give the agent the outcome, current evidence, remaining budget and permission to act. It can use an existing project plan or keep one in `nh-ml/work-plan.md` in your project when permitted.

## Check the shared library

From the same directory, use Python 3.11 or later with SQLite full-text search (FTS5).

```sh
python skills/ml-design-approach/scripts/query_literature.py search "unlabeled examples" --limit 2
python skills/ml-build-deep-learning/scripts/query_literature.py read 'design-records/transformer.yaml#choices/scaled-dot-product' --lines 5
```

The first command should return two matches. The second should return a passage with status `ok`. Both operations read local files. The research skill can also look up external sources when permitted. Never put service keys in a prompt or project file.

If the reader is missing, check that `skills/paper-methods/` contains both `query_literature.py` and `paper-methods.sqlite3`. Copy the whole prepared directory again if one is absent. Keep your project data and decisions outside the installation.
