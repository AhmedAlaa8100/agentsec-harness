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
