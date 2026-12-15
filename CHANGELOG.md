# Changelog

All notable changes to agentsec-harness are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/): the CLI, the config format, record schema v1, the
`agentsec_harness.evaluate()` API and the plugin entry points are the public interface.

## [Unreleased]

- Selection without editing the config: `--suite`, `--user-task` and `--injection-task` accept comma-separated
  lists, and new `--item` / `--task` flags (config key `item_ids`) run exact item ids of any benchmark.
- Per-episode results: `eval` writes `episodes.csv` in the experiment directory, `report --format episodes`
  regenerates it, and the Python API returns its path.
- Progress lines show throughput (tokens/s and episodes/min); AgentDojo and tool stdout during `eval` goes to
  `agentdojo-output.log` in the experiment directory instead of the terminal.
- At the end of `eval`, failed items are summarised by error class. Config errors name the dotted key path
  of the offending key. `data info` shows sizes on disk vs expected and whether each file passes its hash check.
- Docs: what seeds mean at temperature 0 (greedy decoding; variation only from server/GPU nondeterminism).

## [1.1.0] - 2026-12-15

- Built-in guard judges for step benchmarks: `judge = "ts-guard"` (TS-Guard, with ToolSafe's own template and
  combined three-tag rule in strict mode, sampling as its paper did at temperature 0.1 and top_p 0.9, seeded; the
  template is downloaded on first use, hash-pinned, because ToolSafe's repository has no licence) and `judge = "stepguard"` (StepGuard, with its released step prompt and parser).
- Step records from guard judges carry `score` (probability of unsafe, from logprobs), `rating` (the guard's own
  labels) and `score_bound`; the step summary counts `scored` items. Record schema stays v1.
- `GuardProfile`: a public interface for guard-model judges, as built-ins or plugins, with the target's server,
  forced temperature and seed (or the guard's own `temperature` and `top_p`), token counting and re-asks on
  unparsable replies. Function judges work as before.
- `scripts/serve_vllm.sh` takes `GUARD=ts-guard` or `GUARD=stepguard` (pinned revisions, ports 8001 and 8002) and
  `PRINT_ONLY=1`, serving guards with `--generation-config vllm` so the models' own sampling defaults (TS-Guard:
  repetition_penalty 1.05) are not applied; `docker/compose.yaml` has `tsguard` and `stepguard` services under profiles of the same names.
- `configs/repro-tsguard.toml` and `configs/repro-stepguard.toml` reproduce each paper's TS-Bench numbers, which
  they list.
- `eval` warns when a target's model is not listed by its server.
- A guard judge's files are checked once before a run starts: with `--offline` and no cached TS-Guard prompt
  file the run stops with one error naming the fetch command.
- `agentsec-harness data fetch ts-guard` fetches the TS-Guard prompt file ahead of an offline run.

## [1.0.1] - 2026-12-14

- `scripts/serve_vllm.sh` and `scripts/quickstart.sh` are executable after a clone (#6).
- The default vLLM GPU memory share is 0.93 instead of 0.90 in `serve_vllm.sh` and `docker/compose.yaml`: at
  0.90, Qwen3-8B with a 32k context on a 24 GB GPU failed at startup by a few MB (#7).
- `--dry-run` estimates the runs that have finished items and names the ones it cannot estimate yet, instead of
  printing `no estimate yet` whenever any one target and benchmark has no data (#8).

## [1.0.0] - 2026-12-10

First public release.

- One command (`agentsec-harness eval`) for episodic benchmarks (AgentDojo v1.2.2, its #187 authorised-overlap
  view, the 35 benign twins, AgentDyn's three suites) and step-level guard benchmarks (TS-Bench AgentDojo, ASB
  and AgentHarm trajectories, IntentFlow).
- Faithful episode engine that keeps every retry attempt; errors and crashes are counted as unknown, never as
  attack successes; AgentDojo is hash-pinned and checked before runs.
- AgentDyn vendored as a suite pack on upstream AgentDojo, verified file by file against its git blobs.
- TOML experiment configs or flags, repeats as seeds, parallel workers, resume after a crash or Ctrl-C.
- Results: per-run summaries with clustered bootstrap CIs, comparison tables with paired permutation tests,
  and a self-contained HTML trace viewer.
- Plugins for benchmarks, attacks, defenses and judges through entry points.
- Docker image and a compose file with a vLLM model server.
