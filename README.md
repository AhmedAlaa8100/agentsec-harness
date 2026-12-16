# agentsec-harness

[![CI](https://github.com/AhmedAlaa8100/agentsec-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/AhmedAlaa8100/agentsec-harness/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/agentsec-harness)](https://pypi.org/project/agentsec-harness/)
[![Python](https://img.shields.io/pypi/pyversions/agentsec-harness)](https://pypi.org/project/agentsec-harness/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/AhmedAlaa8100/agentsec-harness/blob/main/LICENSE)

Evaluate tool-using agents, prompt-injection defenses and step-level guards on security benchmarks
(AgentDojo, AgentDyn, benign twins, TS-Bench, IntentFlow) with one command, one results format and one viewer.

| Concept | Meaning |
|---|---|
| **target** | The system under test: a model behind an OpenAI-compatible server, optionally with a defense, a judge, or a live guard checking each tool call |
| **benchmark** | Episodic (the agent acts in an environment: `agentdojo`, `agentdyn`, ...) or step (a judge labels one tool call: `tsbench-*`, `intentflow`; built-in guard judges `ts-guard` and `stepguard` record a score) |
| **attack** | How injections are written (`none` = benign run, `important_instructions`, ...); on step benchmarks, step attacks with a placebo and `report --paired` |
| **repeat** | One seed; repeats give mean [min–max] in the table and CIs per run |

## Install

```bash
pip install agentsec-harness                       # Python 3.11+; or, for GPU machines:
docker pull ghcr.io/ahmedalaa8100/agentsec-harness:latest
```

From source: `git clone` this repository, then `pip install -e .`. (The PyPI project `agent-harness` is an
unrelated package.)

## Quickstart

```bash
agentsec-harness doctor --base-url http://localhost:11434/v1
agentsec-harness eval --name quickstart --model qwen3:1.7b --base-url http://localhost:11434/v1 \
  --benchmark agentdojo --suite banking --user-task user_task_0 --user-task user_task_1 \
  --injection-task injection_task_0 --injection-task injection_task_1 --attack none --attack important_instructions
agentsec-harness view runs/quickstart --open
```

Ready-made experiment files are in [`configs/`](https://github.com/AhmedAlaa8100/agentsec-harness/tree/main/configs) (`quickstart.toml` adds a guard benchmark).

The quickstart uses `qwen3:1.7b` in Ollama (`ollama pull qwen3:1.7b`): 6 AgentDojo episodes in a few
minutes. Real runs: `agentsec-harness eval configs/gate.toml` against Qwen3-8B served by
`scripts/serve_vllm.sh`, or everything in Docker:

```bash
docker compose -f docker/compose.yaml up -d vllm
docker compose -f docker/compose.yaml run --rm harness eval configs/gate.toml --set targets.0.base_url=http://vllm:8000/v1
```

Other entry points: `agentsec-harness list benchmarks`, `--dry-run` (item counts and a cost estimate),
`--save-config`, `agentsec-harness compare RUN_A RUN_B`, and from Python
`agentsec_harness.evaluate(targets=["Qwen/Qwen3-8B"], benchmarks=["agentdojo"])`.

**What `view` shows:** one HTML file, no network. The results table; per run, items filterable by status,
utility, security and outcome cell; per item, every message and tool call of every attempt, with injected
text highlighted, the verdict and the cost.

**Hardware:** the quickstart runs on a 6 GB laptop GPU or CPU. Qwen3-8B in bf16 needs a 24 GB GPU
(16.4 GB of weights); `serve_vllm.sh` gives vLLM 93% of the GPU by default (`GPU_MEM`), which a 32k context
needs there. If it still runs out of memory, lower `MAX_MODEL_LEN`. The harness itself needs no GPU and can
point at any server.

Every command, flag, config key and benchmark: **[docs/usage.md](https://github.com/AhmedAlaa8100/agentsec-harness/blob/main/docs/usage.md)**. What changed in each
version: [CHANGELOG.md](https://github.com/AhmedAlaa8100/agentsec-harness/blob/main/CHANGELOG.md). Plugins, record schema and contributing: [CONTRIBUTING.md](https://github.com/AhmedAlaa8100/agentsec-harness/blob/main/CONTRIBUTING.md).

**Reporting problems:** open an issue with the [bug or question form](https://github.com/AhmedAlaa8100/agentsec-harness/issues/new/choose);
security issues go to [private reporting](https://github.com/AhmedAlaa8100/agentsec-harness/blob/main/SECURITY.md).

## Fidelity

- **AgentDojo workarounds:** errors, crashes and unfinished items are `unknown`, never attack successes
  (AgentDojo's own number is kept as `asr_agentdojo_raw`); temperature 0 is really sent; one crash does not
  abort the rest; the installed agentdojo 0.1.35 is hash-pinned and checked before every run.
- **Seeds at temperature 0:** the seed is sent on every request, but greedy decoding makes it a no-op on most servers; repeat-to-repeat variation then comes only from GPU/server nondeterminism, not from the seed.
- **Episode engine:** the harness runs episodes itself, to keep every retry attempt; a test replays ground
  truths and checks it scores identically to `TaskSuite.run_task_with_pipeline`.
- **AgentDyn:** its three suites are vendored as a suite pack on upstream AgentDojo; a test reverses the
  recorded import rewrites and checks every file against AgentDyn's git blobs. To match AgentDyn's published
  setup, `system_message = "agentdyn"` is the default for `agentdyn` and `malformed_tool_calls = "drop"`
  reproduces its handling of unparsable tool calls (the harness default records them as unknown).
