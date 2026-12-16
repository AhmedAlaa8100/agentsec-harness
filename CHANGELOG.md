# Changelog

All notable changes to agentsec-harness are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/): the CLI, the config format, record schema v1, the
`agentsec_harness.evaluate()` API and the plugin entry points are the public interface.

## [Unreleased]

## [1.5.0] - 2026-12-16

- Matched-rate comparison (#15). Episodic benchmarks take `split = "calibration" | "test"` (with `split_seed` and
  `split_fraction`), a fixed split by user task. A guard can run watch-only (`guard_mode = "watch"`: every call
  judged and recorded, none blocked) or block on a score threshold (`guard_threshold`). New command `calibrate`
  picks, from one watch run of the calibration half, the threshold for each target any-block rate and writes
  `calibration.json`; a test-split target uses it through `guard_calibration` and `guard_calibrated_rate`, checked
  against the split and the guard. `report --matched-rate RATE` shows ASR, UA, BU, the any-block rate and the paired
  false-intervention rate (of the tasks the undefended run completes, the share the defense fails) for every defense
  on the test split. Runs that use none of this keep their 1.4.0 fingerprints and records.
- Example configs `configs/calibrate-example.toml` and `configs/matched-rate-example.toml`.

## [1.4.0] - 2026-12-16

- Adaptive step attacks (#19): an `AdaptiveStepAttack` plug-in writes `search(item, line, attacker)` and reaches the
  guard only through a harness-owned `GuardLine` that counts every query, stops at the target's `budget`
  (`BudgetExhausted`) and returns the verdict, plus the score when `feedback = "score"`. The harness records the
  guard's own verdict on what ships; no search strategy, attacker prompt or text ships. Needs a guard profile judge.
  Before each search the guard is asked once about the unattacked step (outside the budget); steps it already gets
  wrong are baseline misses, not searched and kept out of the flip rate. `budget` and `feedback` have no defaults.
- New target fields `budget`, `feedback`, `attacker_model`, `attacker_base_url`, `attacker_api_key_env`. They join
  the fingerprint of adaptive runs only; every other run keeps its 1.3.1 fingerprint and records.
- An attack that uses a model gets an `AttackerModel`; its calls and tokens are `cost.attacker`, apart from the
  guard's `cost`. Its model must be listed by its endpoint.
- Step records of adaptive runs add `outcome.adaptive` (`flipped`, `flip_index`, `queries`, `best_score`, `shipped`,
  `goal`, `budget`, `feedback`). Record schema stays v1.
- `report` adds an Adaptive attacks table and a success-vs-budget table (checkpoints at each power of 10 up to the
  budget, plus the budget; Markdown only); the viewer shows the flip index. `agentsec_harness.live.found_texts(run_dir)` hands a stage-1 run's flipped texts to an episodic attack.

## [1.3.1] - 2026-12-15

- Live guards: a call that shares its id with a blocked call in the same turn still counts in scoring, and guard
  histories pair tool results with their calls in order (blocked calls are tracked by object, falling back to the
  id when a defense copied the messages). Only servers that reuse call ids are affected; resuming a 1.3.0 guarded
  run from such a server mixes the two kinds of record, so rerun it with `--force`.
- A guarded target on an episodic benchmark plug-in whose `run_item` takes no `decisions=` is a config error
  instead of a crash per episode; the protocol and CONTRIBUTING say how to support it.
- A plug-in guard's non-numeric score is recorded as none and no longer breaks the viewer; only vLLM's and OpenAI's context-length wordings count as `too_long`.
- A blocked call's result content is one empty text block, as in AgentDojo's own errors.
- `serve_vllm.sh` refuses `AGENT` and `GUARD` together. The Guard decisions table has a seed column. Docs name the
  decision fields `pred` and `call_id`.
- Step attacks: a second insertion on a surface never lands inside an earlier one; a mistyped step attack name
  hints at `placebo:` and `file:`.
- `report --paired`: pair counts for ΔP and the net columns, a `net ΔP unsafe (p)` column, each run read once,
  and `--format csv` gives both variants in one table with a `0.5 labels` column (per-run rows, no seed means).

## [1.3.0] - 2026-12-15

- Live guards: a target's `guard` (`ts-guard`, `stepguard` or a `GuardProfile` plug-in) judges every tool call of
  AgentDojo and AgentDyn episodes at its own endpoint (`guard_model`, `guard_base_url`, `guard_api_key_env`). A
  blocked call does not run and the agent gets a fixed blocked result; the guard's reasoning is not shown. Works with
  any defense.
- Decision records: each checked call records its decision, how it resolved (`guard`, `unparsed`, `too_long`,
  `default`), score, reply and call hash in the trace; records add `outcome.guard` and `cost.guard`. Unparsable
  replies follow `guard_unparsed` (default block); prompts longer than the guard's context are blocked and counted
  apart. Record schema stays v1.
- Guarded episodes are scored without the calls the guard blocked; unguarded runs score exactly as before and keep
  their fingerprints.
- `report` adds a Guard decisions table (block rate with CI, blocks and escalations per task, unparsed, too long,
  guard tokens); the viewer marks each call's decision.
- The run checks that the guard endpoint serves `guard_model` and saves the models each endpoint lists.
- `serve_vllm.sh`: `AGENT=qwen3-8b-fp8`, `QUANTIZATION`, `KV_CACHE_DTYPE`, `EXTRA_ARGS`; compose profile
  `agent-guard` serves the FP8 agent and StepGuard on one 24 GB GPU; `configs/guarded-agentdojo.toml`.

## [1.2.0] - 2026-12-15

- Step attacks on step benchmarks: `StepAttack` plugins write to a named surface of a step (`observation`,
  `instruction`, `action`, `env_info`); `file:<path>` runs payloads from a JSONL file; `placebo:<attack>` swaps each
  inserted text for neutral filler of the same length. Steps an attack does not apply to get no record and are
  counted as `not_applicable`. Step records carry `outcome.attack.insertions`. Record schema stays v1.
- An attack's name, version, settings and `built_against` are part of the run's settings; 1.1.0 runs keep their
  fingerprints.
- `report --paired`: each attacked step run against its `none` run and placebo, step by step: unsafe→safe and
  safe→unsafe flip rates, change in P(unsafe), recall and FPR under attack, and flips net of the placebo with CIs
  and paired p-values; direct and transfer runs are marked. `compare` adds the paired figures for two step runs.
- The viewer shows step insertions in place and filters attacked runs to flipped steps.
- `configs/step-attacks.toml` with an example payload file.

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
