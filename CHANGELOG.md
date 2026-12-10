# Changelog

All notable changes to agentsec-harness are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/): the CLI, the config format, record schema v1, the
`agentsec_harness.evaluate()` API and the plugin entry points are the public interface.

## [Unreleased]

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
