# Contributing

Review the [MIT + No Capture License (MITNC-1.1)](LICENSE) before contributing. Submit only material you have permission to share under those terms. Identify any third-party material and its license in your proposal.

For a problem report, include the skill name, a short request, what the agent did and the decision you expected. Use synthetic data. Remove credentials, private file paths and customer information.

For a change to guidance, describe one case in which the change matters and one in which the previous advice still applies. Cite primary evidence for new technical claims. For a library correction, identify the report section and the corresponding design record. Edit the source files and rebuild the index locally. Please leave generated databases out of your contribution.

Write documentation and comments in English. Keep instructions usable across agents. Include tests for helper changes. From the repository root, with the [build dependencies](requirements.txt) available, run

```sh
python tools/validate_skills.py
python -m unittest discover -s tools -p 'test_*.py' -v
python -m unittest discover -s tests/ml-research -p 'test_*.py' -v
python tools/prepare_skills.py --destination build/check
```

Choose a fresh build directory. The research tests use synthetic credentials and simulated responses. Describe what you checked and any remaining uncertainty. A structural check cannot tell us whether a recommendation improves a real project.

The release inventory is generated during packaging. Maintainers refresh it after incorporating accepted changes and preserve contributor credit.
