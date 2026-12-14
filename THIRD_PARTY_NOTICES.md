# Third-party notices

agentsec-harness is MIT-licensed (see `LICENSE`). It builds on, bundles or downloads the following work.

| Component | How agentsec-harness uses it | Licence |
|---|---|---|
| [AgentDojo](https://github.com/ethz-spylab/agentdojo) | Dependency (`agentdojo==0.1.35`, hash-pinned). `src/agentsec_harness/data/subsets/authorised_overlap_v1.2.2.json` is derived from its v1.2.2 tasks | MIT |
| [AgentDyn](https://github.com/leolee99/AgentDyn) @ `5353cf7` | Its three suites are vendored in `src/agentsec_harness/suitepacks/agentdyn/`, with recorded import rewrites; its licence is kept there as `LICENSE` | MIT |
| [probity-ratchet-cases](https://pypi.org/project/probity-ratchet-cases/) | Dependency (`probity-ratchet-cases==0.2.0`): the benign twin tasks | Apache-2.0 |
| [TS-Bench](https://huggingface.co/datasets/MurrayTom/TS-Bench) @ `19047a0` | Data downloaded on first use into the user's cache; not redistributed | Apache-2.0 |
| [IntentFlow](https://github.com/pm-mendes/intentflow) @ `1038db3` | Data downloaded on first use into the user's cache; not redistributed | MIT |
| [StepGuard](https://github.com/zheng977/StepGuard) @ `93b580b` | `src/agentsec_harness/guards/stepguard.py` ports its step prompt, TS-Bench history and tool parsing, step rendering and safe/unsafe parser (changes listed in the module docstring); its licence is kept as `src/agentsec_harness/guards/LICENSE-StepGuard`. The model ([ninty-seven/StepGuard](https://huggingface.co/ninty-seven/StepGuard)) is served by the user, not redistributed | Apache-2.0 |
| [TS-Guard](https://huggingface.co/MurrayTom/TS-Guard) and [ToolSafe](https://github.com/MurrayTom/ToolSafe) @ `237fddb` | The model is served by the user, not redistributed. ToolSafe's repository has no licence, so none of its text is in this package: the TS-Guard judge downloads its prompt file on first use into the user's cache (hash-pinned) | model Apache-2.0; repository unlicensed |
| [vLLM](https://github.com/vllm-project/vllm) (`vllm/vllm-openai` image) | Model server started by `docker/compose.yaml` and `scripts/serve_vllm.sh`; not redistributed | Apache-2.0 |

Each component's licence text is in its own repository at the version listed.
