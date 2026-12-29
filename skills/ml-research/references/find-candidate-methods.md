# Find a Supported Candidate Method

For a starting method, identify the missing capability and the first action it could change. Read only the applicable checks below. Leave project experiments and configuration to the caller.

## Prioritize candidates for the intended use

For a readily usable baseline, prioritize relevant established work with a linked implementation. For a limitation that existing approaches do not address, also examine work proposing a useful construction, even without a mature release or leading benchmark score. Read what the current choice needs; return to the [search procedure](../SKILL.md#find-the-relevant-original-material) only when available material cannot answer the question. [Starting architecture][architecture], [Research contributions][contributions]

## Determine what the method contributes

Check prerequisites under **Identify a useful direction for reuse**. Add only the needed checks for mechanism, performance, attribution, guarantees or a release. For a choice between feasible methods, compare starting approaches.

### Identify what could help the task

Read the operations behind the claim: how inputs become representations, what computations use them, what supplies the training signal, and how predictions are produced. Locate the part that could address the current limitation. It may expose a relationship, supply otherwise missing supervision, enforce an output constraint, or reduce computation. Explain which limitation it could change and how. A useful contribution can be a problem formulation or a combination of known operations; it need not be a complete model with a higher benchmark score. [Research contributions][contributions]

Separate that construction from the author's explanation of why it works. A name or analogy does not establish the implied capability. Identify what the proposed use needs from the paper: a working configuration, a component that can be reused separately, or a rationale for a new adaptation. Follow that part to the relevant experiment, comparison, or theoretical result. Read additional analyses only when they could change this use. [Lipton and Steinhardt][critical-reading]

### Establish what the evidence supports

#### Compare measured gains

When a reported gain motivates the choice, compare the baseline, input information, pretraining, model size, tuning, and computation under the same evaluation procedure. Extra data, computation, or better tuning can explain a gain attributed to a component. If these factors change together, the result supports the tested configuration, not the component's individual contribution. A weak baseline leaves superiority over established alternatives unresolved. If a numerical lead decides the recommendation, also inspect whether it is a selected best run or a summary, and which variation the reported uncertainty covers. An uncertain lead alone cannot settle the choice. [Musgrave et al., ECCV 2020][comparison-confounds], [Bouthillier et al., MLSys 2021][benchmark-variation]

#### Check the proposed explanation

When adapting a component depends on why it helps, inspect relevant controls, behavior tests, or error analysis. An ablation removes or replaces a component; it can also change information, capacity, or optimization. A resulting performance drop can support keeping that component in the tested system without establishing the proposed explanation. Identical hyperparameters can also disadvantage a variant that needs different tuning. Missing controls leave attribution unresolved; they do not show that the construction is ineffective. Where evidence contradicts the explanation, revise or reject that explanation for the affected conditions. Retain operations and results supported independently. [Mechanism and attribution][critical-reading], [Comparison settings][comparison-settings]

#### Check the target and scope

Match the measured result to the capability needed here. A proxy metric, selected examples, or a visualization may omit that capability. Include relevant negative results when the source reports them. For generalization claims, check whether evaluation data influenced fitting or selection. Limit a result to its tested conditions; seek broader evidence only when the proposed use needs it. When relying on a theorem, match its assumptions, algorithm, and conclusion to that use. [Claims and scope][paper-checklist], [Evaluation practices][comparison-confounds]

#### Assess a reported defect

When inspected sources identify a defect, determine which conclusions depend on it. An invalid proof leaves its guarantee unestablished; a counterexample refutes it under the demonstrated conditions. For an implementation or approximation defect, identify which reported results or claimed properties it undermines. Preserve contributions with separate support, and explain what remains unresolved. If later work reports a correction relevant to this choice, state which conclusion its evidence supports. [Optimizer guarantees][optimizer-repair], [Approximation limits][constraint-repair]

### Identify a useful direction for reuse

Match required inputs, supervision and relationships to available information. For another task, explain how its observations supply the same information. Identify missing prerequisites.

Describe any demonstrated adaptation and its evidence. For a new transfer, explain which operation could help, the unresolved assumption and the work required. Return those conditions to the caller.

## Check whether work can start from the release

Use this check when the choice depends on a usable release, including a recommendation to use specific weights or code. A proposed construction can remain unverified if you identify the work needed. Follow the paper or publisher's project page to the implementation or model release, and identify the exact version or checkpoint for the proposed use. Inspect its input preparation, output format, available weights or training configuration, required dependencies, and resource assumptions that affect the first implementation. Check the license when it affects the intended use. Prefer a documented example of the required operation over inferring support from the model's name. Model cards can supply uses, limitations, training conditions, and evaluation details; follow their relevant links when these details are missing. [Model cards][model-cards]

Decide what the project would need to add. A compatible checkpoint and documented inference path can support direct use. A representation demonstrated on a related task may need a new prediction component and training. A method without a usable implementation needs construction work. Include that work in the recommendation; a promising paper is not automatically the fastest baseline. Source code and documentation establish an implementation starting point, not successful execution in this project.

## Recommend a starting approach

Choose the next action from the useful contribution, evidence, implementation work, and expected benefit or learning. When the task needs a working baseline soon, favor a supported construction with manageable setup. When a concrete adaptation could remove an important limitation, weigh its potential benefit and the value of resolving its uncertainty against construction and testing effort. An experiment can guide later development without immediately improving the score. Novelty alone does not justify that effort. [Exploration and adoption][exploration], [Research opportunity and cost][research-value]

Recommend one route and explain the deciding tradeoff. For reuse, identify the method and release, supported use, and project measurements still needed. For exploration, return the proposal formed above, with its untested assumptions visible. If the prerequisites or expected value do not justify work now, retain the relevant idea in the research note with the condition that would make it worth revisiting. Return to [the research decision](../SKILL.md#decide-whether-to-stop-or-investigate-further) when this choice is ready, or when a missing external fact prevents it.

[architecture]: https://github.com/google-research/tuning_playbook#choosing-the-model-architecture
[model-cards]: https://huggingface.co/docs/hub/model-cards
[critical-reading]: https://www.approximatelycorrect.com/2018/07/10/troubling-trends-in-machine-learning-scholarship/
[comparison-confounds]: https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123700681.pdf
[comparison-settings]: https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific#identify_scientific_nuisance_and_fixed_hyperparameters
[paper-checklist]: https://neurips.cc/public/guides/PaperChecklist
[benchmark-variation]: https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf
[contributions]: https://neurips.cc/Conferences/2026/ReviewerGuidelines
[optimizer-repair]: https://www.sanjivk.com/AdamConvergence_ICLR.pdf
[constraint-repair]: https://papers.nips.cc/paper/7159-improved-training-of-wasserstein-gans.pdf
[exploration]: https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific
[research-value]: https://www.darpa.mil/about/heilmeier-catechism
