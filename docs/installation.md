# Installation and updates

## Choose the files you need

For a complete setup, [build from source](#build-in-a-fresh-directory) or [download the prepared bundle](../README.md#quick-start). The source tree includes the material for building the database. The prepared bundle contains the database and its reader.

Keep the [MIT + No Capture License (MITNC-1.1)](../LICENSE) alongside the files you copy, including when you select a single specialist. Use a project-specific directory to avoid replacing another project's license.

| Use | Copy from the prepared `skills/` directory |
| --- | --- |
| Coordinate a project with `ml-workflow` | All nine skill directories and `paper-methods/` |
| Use `ml-design-approach` or `ml-build-deep-learning` | The chosen skill and one copy of `paper-methods/` beside it |
| Use another specialist independently | Its complete directory, including any references, scripts and assets |

For the last option you can also copy that skill directly from the source tree. Framing and data preparation can consult the paper library when present. A specialist may ask for research or another opinion when useful. The workflow lists its eight required specialists in its entry. That list does not install or enable them.

## Build in a fresh directory

Use a virtual environment with Python 3.11 or later. Install the [build dependencies](../requirements.txt) and run the [builder](../tools/prepare_skills.py) from the repository root. The builder validates local links and dependencies, constructs one search index and checks each record against a report heading. It does not train a model, change the host configuration or contact a service. Give it a new destination each time.

```sh
python -m pip install -r requirements.txt
python tools/prepare_skills.py --destination build/machine-learning-skills
```

Give your agent access to `build/machine-learning-skills/skills/` and keep the ten directories together.

The prepared library reader and research helpers use the Python standard library. For search, your Python installation needs SQLite with full-text search (FTS5). If SQLite reports a missing `fts5` module, use a Python distribution with that extension and rebuild. For an external search, follow the [research access guide](../skills/ml-research/references/source-access.md) only when access is needed.

## Verify and update

Run the [local checks in the quick start](quickstart.md#check-the-shared-library) in your prepared directory. Confirm that your agent can open a specialist entry, a linked reference and the workflow's sibling entries. On hosts that copy each skill in isolation, supply the prepared directory explicitly so that both readers can reach the shared library.

Build or extract a new version alongside the old one. Check it before changing your agent's path. Keep a previous working copy until you have verified the new one. Project records belong in the consuming project. Review existing project instructions before choosing a location for them.
