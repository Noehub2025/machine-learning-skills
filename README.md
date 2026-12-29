# Machine Learning Skills by NoeHub

Nine [Agent Skills](https://agentskills.io/specification) for making and checking decisions in machine learning projects. Use one for a specific question, or ask the workflow to coordinate a project across several decisions.

> Our cancellation model scored better after we added support tickets. We predict on Monday morning, but tickets can be edited all week. Can we trust the gain? Decide what to check first. Do not train a model.

Start with [data audit](skills/ml-audit-data/SKILL.md). A ticket opened on Sunday may contain a resolution entered on Tuesday. If the database keeps only the latest text, filtering by the opening date still lets Tuesday's information into Monday's prediction. [Walk through this example](examples/cancellation.md) to see how the available history changes the next decision.

## Get started

**[Download the v1.0.0 bundle](https://github.com/Noehub2025/machine-learning-skills/releases/download/v1.0.0/machine-learning-skills-v1.0.0.zip)** and extract it. Keep all ten directories inside `skills/` together. Nine contain instructions and one contains the shared paper library. [Check the bundle and try a prompt](docs/quickstart.md) · [Verify the download](https://github.com/Noehub2025/machine-learning-skills/releases/download/v1.0.0/SHA256SUMS)

**From the [source repository](https://github.com/Noehub2025/machine-learning-skills)**, use Python 3.11 or later with SQLite full-text search (FTS5). From the repository root in a virtual environment, run

```sh
python -m pip install -r requirements.txt
python tools/prepare_skills.py --destination build/machine-learning-skills
```

Select `build/machine-learning-skills/skills/` in an agent that accepts a skills directory, or copy its contents into a fresh skills directory for your agent. If your agent loads instructions by path, give it the relevant `SKILL.md` and access to its neighbors. Discovering entries and granting tool permissions depend on the host. [Installation options and troubleshooting](docs/installation.md) cover single skills, updates and the paper library.

## Choose a starting point

| Your question | Start here |
| --- | --- |
| Which decision deserves the next hour? Can we stop or resume? | [ml-workflow](skills/ml-workflow/SKILL.md) |
| Who needs the prediction, when, and what counts as success? | [ml-frame-problem](skills/ml-frame-problem/SKILL.md) |
| What do primary sources establish about this method? | [ml-research](skills/ml-research/SKILL.md) |
| Which examples and labels can we trust at prediction time? | [ml-audit-data](skills/ml-audit-data/SKILL.md) |
| Does this split measure the intended use? Is a gain credible? | [ml-design-validation](skills/ml-design-validation/SKILL.md) |
| Could a different target or prediction procedure solve the problem? | [ml-design-approach](skills/ml-design-approach/SKILL.md) |
| How should we construct inputs at training and prediction time? | [ml-prepare-data](skills/ml-prepare-data/SKILL.md) |
| How should we fit or diagnose a linear model, tree ensemble or neighbor model? | [ml-build-conventional-model](skills/ml-build-conventional-model/SKILL.md) |
| Which architecture, training change or recovery procedure fits the evidence? | [ml-build-deep-learning](skills/ml-build-deep-learning/SKILL.md) |

The workflow can coordinate authorized work and maintain a plan. The agent performs the work with its available tools. The design and modeling skills provide recommendations and can record decisions. Tell the agent whether you want advice, a plan or execution, and specify your budget and data restrictions.

## Explore a method

The [paper library](research/paper-methods/README.md) contains 160 method reports, 7,383 design choices and 1,662 report notes. Search by the problem you want to solve, then read the section that supports a choice. [Try a masked attention lookup](examples/literature.md) without a network connection or service key.

The reports distinguish findings reported by authors from reconstructions and ideas to test. Examples illustrate decisions. They do not measure how often agents choose correctly or how much a model will improve.

## License

This project is available under the [MIT + No Capture License (MITNC-1.1)](LICENSE). This source-available license permits commercial use for eligible users. Section 2 defines the exclusions and exceptions. Keep the full license and copyright notice with copies and substantial portions, including individual skills. Referenced publications and external projects retain their own terms.

[Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [File inventory](release.json)
