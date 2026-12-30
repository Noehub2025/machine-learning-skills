<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="readme/brand-banner-mobile-dark.png">
    <source media="(max-width: 600px)" srcset="readme/brand-banner-mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="readme/brand-banner-dark.png">
    <img src="readme/brand-banner.png" width="100%" alt="Machine Learning Skills by NoeHub. Start with the problem. Follow the evidence.">
  </picture>
</p>

<p align="center">Nine skills that help AI agents design machine learning solutions, explain their choices and revise their recommendations as new evidence emerges.</p>

<p align="center">
  <a href="https://github.com/Noehub2025/machine-learning-skills/releases/tag/v1.0.0"><img alt="Release v1.0.0" src="https://img.shields.io/badge/release-v1.0.0-444444"></a>&nbsp;<a href="#agent-support"><img alt="Recommended agent – Codex" src="https://img.shields.io/badge/agent-Codex-F88E00"></a>
  <a href="https://agentskills.io/specification"><img alt="Agent Skills specification" src="https://img.shields.io/badge/format-Agent%20Skills-444444"></a>&nbsp;<a href="https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/LICENSE"><img alt="Source available under MITNC-1.1" src="https://img.shields.io/badge/licence-MITNC--1.1-444444"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick&nbsp;start</a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="#how-it-works">How&nbsp;it&nbsp;works</a>
  &emsp;
  <a href="#design-philosophy">Design&nbsp;philosophy</a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="#find-a-skill">Find&nbsp;a&nbsp;skill</a>
</p>

## Why we built Machine Learning Skills

We’d ask an AI agent to plan the next training run for a neural network. Then we’d spend the rest of the conversation reviewing its choices one setting at a time.

*We’re increasing the batch size from 8 to 32. Why keep the same learning rate?*

*Why train for 12 passes through the data? If the model was better after six, would we know?*

On one project, we couldn’t tell. Our code checked the model against validation data only after the last pass.

The agent could often give a good answer once we asked. **We still had to know what to ask.**

We built these skills to help agents ask those questions themselves. From deciding what to predict to choosing the next experiment, we want an agent to explain why a choice fits this project and what evidence would change its mind.

## How it works

The agent draws on engineering knowledge, published research and the history of the project. It can consult any of eight specialists. A ninth skill, `ml-workflow`, helps it coordinate decisions across the project.

<p align="center">
  <picture>
    <source media="(max-width: 580px) and (prefers-color-scheme: dark)" srcset="readme/knowledge-mobile-dark.webp">
    <source media="(max-width: 580px)" srcset="readme/knowledge-mobile.webp">
    <source media="(prefers-color-scheme: dark)" srcset="readme/knowledge-dark.webp">
    <img src="readme/knowledge.webp" width="736" alt="Engineering, research and project knowledge guide the agent. It consults the relevant specialists, revises the plan when evidence changes and considers new ideas to test.">
  </picture>
</p>

**The question determines which skills matter.** When new evidence rules out an assumption, the agent can trace which decisions depended on it, revise those parts of the plan and keep the choices that still hold.

The skills provide guidance. You or your agent implement changes and run experiments with the tools and permissions you provide.

## Quick start

1. [Download the v1.0.0 bundle](https://github.com/Noehub2025/machine-learning-skills/releases/download/v1.0.0/machine-learning-skills-v1.0.0.zip) and extract it. Keep the licence and all ten folders inside `skills/` together. Nine contain skills and one contains the shared `paper-methods/` library.
2. Give Codex access to the extracted folder. Start with `skills/ml-workflow/SKILL.md` to plan the next round of work, or [choose a specialist](#find-a-skill) for a specific decision. Paths below start at the root of the extracted folder.

The shared library requires Python 3.11 or later with SQLite full-text search support. For a project that spans multiple experiments, see [how to pair these skills with Aka Optimization](#run-a-series-of-experiments-with-aka-optimization).

[Installation options](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/docs/installation.md) · [Check the library](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/docs/quickstart.md#check-the-shared-library) · [Verify the download](https://github.com/Noehub2025/machine-learning-skills/releases/download/v1.0.0/SHA256SUMS)

## Five problems we kept running into

### The numbers looked reasonable in isolation

In one run, we gradually raised the learning rate over the first 306 updates. At eight examples per update, this warm-up took about 10% of one pass through the training data. At 32, the same 306 updates would take **40% of a pass**.

Which mattered more here, how many updates the model made during warm-up or how much data it saw?

Our [deep learning guidance](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/skills/ml-build-deep-learning/references/training/training-configuration.md) asks the agent to find out how people trained comparable models, explain which choices transfer to this project and check how the settings work together.

### We had a network design before we knew what it could learn

An agent can specify every layer before asking whether the labels distinguish the outcomes we care about. A better network may still answer the wrong question.

We separated problem framing, data auditing and approach design so the agent can revisit any of them. If the available labels support a narrower claim, the next decision may be whether to collect different labels or change what the model predicts.

### We kept getting variations on the same idea

Asking for a better architecture often brought us another version of the current one. We found it more useful to describe **what the model still cannot do**.

That is how we organised the [research library](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/research/paper-methods/README.md). The agent can search by the problem, trace a design choice back to the paper and check which assumptions would have to hold here. The library contains 7,383 design choices from 160 method reports. Its purpose is to give the agent more ways to explore. Whether that leads to more original ideas remains an open question.

### We chose how long to train and forgot to choose which model to keep

When we set the training limit to 12 passes, we also made a second decision by default. We’d keep the last version of the model.

The [validation skill](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/skills/ml-design-validation/references/validation-plan/training-budget-early-stopping-and-checkpoint-selection.md) helps the agent separate those decisions. We could still train for all 12 passes, check the same validation examples after each one and keep the version that scored highest on a metric we chose in advance.

### We were still deciding what to do next

After several rounds, the most useful information was often buried in an old conversation. An idea had failed under a particular constraint. Was that constraint still there? Had we ever tested the change we thought we had made?

We designed [the workflow](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/skills/ml-workflow/SKILL.md) to carry those decisions across sessions. With permission, the agent can keep a project plan linking the current baseline, findings, open questions and remaining budget. A later session can see why a direction was set aside and what would justify reopening it.

## Design philosophy

**Start with the problem. Follow the evidence.** We organised the skills around decisions because the same observation can mean different things in different projects.

| Knowledge | The question it helps answer |
| --- | --- |
| Engineering | Which choices depend on each other, and what would tell us to adjust them? |
| Research | What else could work, under which conditions, and what did the authors actually test? |
| Project | What have we already tried, what changed and what can we still afford to learn? |

A question about a learning rate may need only the deep learning skill. If the previous run used a different validation set, the first question changes. Can we still use that result to choose a learning rate?

The agent decides how far to investigate. A useful recommendation should explain why it fits the project, which assumptions remain open and what evidence would change the decision.

## Find a skill

**Unsure what to do next?** Start with [**ml-workflow**](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/skills/ml-workflow/SKILL.md). Give the agent your goal, latest results and remaining budget. It can consult the relevant specialists and recommend what to try next, when to change direction or when to stop.

**Have a specific question?** Go straight to one of the eight specialists below. For example, if you’re about to train an existing network again, give the agent your model code, training configuration and previous results. Then ask it to review the plan.

> Read `skills/ml-build-deep-learning/SKILL.md`. We’re increasing the batch size from 8 to 32. Review our last run and propose a training plan for the larger batch. Which settings would you keep, which would you change and why? What would you look for in the first run?

For any skill below, use `skills/<skill-name>/SKILL.md` with the name shown. If you’ve [installed the skills in Codex](https://developers.openai.com/codex/skills/), type `$` in the Codex command line or editor extension to select one by name.

### Define the task and check the data

- [**ml-frame-problem**](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/skills/ml-frame-problem/SKILL.md) turns a goal into a prediction task. Describe who will use the answer and when. Ask what to predict, which inputs are allowed and how to define success.
- [**ml-audit-data**](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/skills/ml-audit-data/SKILL.md) checks what the data can support. Share the schema, sample records and labelling rules to find missing cases, ambiguous labels or inputs that arrive too late.

### Design a solution and choose a model

- [**ml-design-approach**](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/skills/ml-design-approach/SKILL.md) compares ways to solve the whole problem. Share your current approach, recurring errors and constraints. Ask whether to improve the model, change its inputs or try a different approach.
- [**ml-prepare-data**](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/skills/ml-prepare-data/SKILL.md) designs features from the available records. Ask how to compute them consistently during training and prediction, or trace an unexpected feature value.
- [**ml-build-conventional-model**](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/skills/ml-build-conventional-model/SKILL.md) recommends how to fit or improve a conventional model. Share your baseline and its errors to compare a linear model with boosted trees, choose settings or diagnose poor calibration.
- [**ml-build-deep-learning**](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/skills/ml-build-deep-learning/SKILL.md) designs and diagnoses neural networks. Bring the architecture, training configuration and learning curves to decide whether to change the network, adjust training or resume from a checkpoint.

### Check a result or explore alternatives

- [**ml-design-validation**](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/skills/ml-design-validation/SKILL.md) designs comparisons and interprets scores. Share the decision you need to make. Ask which data to hold back, what to measure and how to tell whether a change helped.
- [**ml-research**](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/skills/ml-research/SKILL.md) investigates a modelling question using original sources. Describe what your current approach struggles with and ask which published methods address it, what the authors tested and which assumptions carry over.

## Run a series of experiments with Aka Optimization

For machine learning and deep learning projects that span many experiments, we recommend pairing these skills with [Aka Optimization](https://github.com/Noehub2025/noehub-factory-optimization).

**Use Aka to coordinate the experiments and these skills to guide modelling decisions.** With your permission, the agent implements a change and compares it with the baseline. Aka keeps the experiment history so the agent can use what it learned to plan the next run, even in a later session.

Once you’ve [set up Aka in Codex](https://github.com/Noehub2025/noehub-factory-optimization#codex-desktop-plugin), give the agent access to the Machine Learning Skills bundle too. For the training question above, we’d ask for the following comparison.

> @Aka Optimization We’re increasing the batch size from 8 to 32. Help me decide whether to change the learning rate. Use `ml-build-deep-learning` to propose a starting point and `ml-design-validation` to plan a fair comparison. Agree on a compute budget with me before running anything. After each run, use the results to decide what to try next or when to stop.

## Agent support

We recommend and support OpenAI Codex. Other agents can use the [Agent Skills format](https://agentskills.io/specification). Compatibility depends on the host.

We do not support Claude Code. We made this decision in light of [Anthropic’s announced restrictions on large language model pretraining research](https://www.anthropic.com/news/expanding-safeguards-ai-research).

## Project information

[Build from source](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/docs/installation.md#build-in-a-fresh-directory) · [Changes](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/CHANGELOG.md) · [Contributing](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/CONTRIBUTING.md) · [Issues](https://github.com/Noehub2025/machine-learning-skills/issues)

Machine Learning Skills is source available under the [MIT + No Capture License (MITNC-1.1)](https://github.com/Noehub2025/machine-learning-skills/blob/v1.0.0/LICENSE). See Section 2 for exclusions and exceptions. Referenced publications and external projects retain their own terms.

## About NoeHub

[NoeHub](https://github.com/Noehub2025) builds tools for people to work with artificial intelligence. We focus on research and education, where a discovery can change what we know about the world or what we believe we can do.
