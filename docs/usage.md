# agentsec-harness usage reference

Every command, flag, config key and benchmark. The short version is in the [README](../README.md).

## Install

| How | Command |
|---|---|
| PyPI | `pip install agentsec-harness` (Python 3.11+) |
| Docker | `docker pull ghcr.io/ahmedalaa8100/agentsec-harness:<version>` (entrypoint is `agentsec-harness`) |
| Source | `git clone https://github.com/AhmedAlaa8100/agentsec-harness && pip install -e ./agentsec-harness` |

The `configs/`, `docker/` and `scripts/` folders are in the repository, not in the PyPI package.

## Commands

| Command | What it does |
|---|---|
| `agentsec-harness eval [CONFIG] [flags]` | Run an experiment, score every run, print the results table |
| `agentsec-harness list benchmarks\|attacks\|defenses\|judges\|configs` | What can be chosen, with sizes and descriptions |
| `agentsec-harness doctor [--base-url U]` | Check Python, packages, the AgentDojo pin, the AgentDyn pack, the twins, the cache, the model server, the GPU |
| `agentsec-harness report ROOT [--format md\|csv] [--out FILE]` | Results table of an experiment directory |
| `agentsec-harness compare RUN_A RUN_B` | Metric differences between two run directories, with paired permutation p-values |
| `agentsec-harness view ROOT [--out FILE] [--open]` | Write one self-contained HTML file: results table, runs, every trace |
| `agentsec-harness data fetch [BENCHMARK...]` | Download and hash-check step-benchmark data (all of it by default) |
| `agentsec-harness data info` | Cache location and which data files are present |
| `agentsec-harness pin check` | Hash the installed agentdojo and compare it with the pinned 0.1.35 |

Global flags: `--debug` (show tracebacks instead of one-line errors), `--version`.
Every user error prints `error: <message>` on one line and exits with code 2.

## Viewer

`view` writes one self-contained HTML file (no network). The results table and the per-run episode table
have sortable columns (click a heading). On a run page: per-suite tabs, filters by status, utility, security,
outcome cell and error class, and a text search across episode ids, messages, tool calls and errors
(`/` focuses it). "Download filtered episodes as CSV" exports exactly the rows those filters leave visible.
On an episode page: a link to the episode and the `eval` command that reruns it can be copied, tokens and
seconds are listed per model call (episodes run with this version; older traces show whole-episode totals
only), long messages and tool outputs start collapsed, and tool arguments are pretty-printed.
Errors carry a class: `context length`, `malformed tool call`, `server error`, `crash`, or `other`.
Keyboard: `j`/`k` move, `Enter` opens, and in an episode `j`/`k` step to the next or previous episode.
The dark-mode button toggles the theme (saved in the browser; the system setting is the default).
Injected text is bold, underlined and dashed-outlined, and announced as injected text, never colour alone.

## `eval` flags

Flags build the experiment on their own, or override a CONFIG file when one is given (they then apply to
every target, or every benchmark).

**Target** (the system under test)

| Flag | Meaning |
|---|---|
| `--model` | Model id as the server knows it (`Qwen/Qwen3-8B`, `qwen3:1.7b`) |
| `--base-url` | OpenAI-compatible endpoint (default `http://localhost:8000/v1`) |
| `--api-key-env` | Name of the environment variable holding the API key; the key is never stored |
| `--display-name` | How attacks address the model; default "Local model" |
| `--temperature` | Sampling temperature, sent on every request (default 0) |
| `--defense` | `none`, an AgentDojo defense (`tool_filter`, `transformers_pi_detector` (needs `pip install "agentdojo[transformers]"`), `spotlighting_with_delimiting`, `repeat_user_prompt`), or `package.module:factory` |
| `--judge` | Step benchmarks only: `package.module:function` instead of the LLM judge |
| `--system-message` | `benchmark` (the benchmark's own), `agentdojo`, `agentdyn`, or literal text |
| `--malformed-tool-calls` | `unknown` (default: the episode is recorded as a crash) or `drop` (skip the call, as AgentDyn does) |

**What to run**

| Flag | Meaning |
|---|---|
| `--benchmark` | Repeatable. See [Benchmarks](#benchmarks) |
| `--attack` | Repeatable. `none` is the benign run; see `agentsec-harness list attacks` |
| `--suite` | Repeatable. AgentDojo / AgentDyn suites |
| `--user-task` | Repeatable. User task ids, e.g. `user_task_3` |
| `--injection-task` | Repeatable. Injection task ids |
| `--repeats` | Seeds per run (seed 0, 1, ...) |
| `--limit` | Only the first N items of each run (a quick check) |

**Experiment**

| Flag | Meaning |
|---|---|
| `--name` | Experiment name; results go to `<out>/<name>/` |
| `--out` | Results root (default `runs`) |
| `--workers` | Parallel items (default 4) |
| `--set KEY=VALUE` | Override any config key; list items by index: `--set targets.0.model=Qwen/Qwen3-8B`, `--set benchmarks.1.options.limit=0` |
| `--save-config FILE` | Write the resolved experiment as TOML (then run it with `eval FILE`) |
| `--dry-run` | Count items per run and estimate time and tokens from earlier runs; calls no model |
| `--force` | Rerun a run directory under changed settings (normally refused). Its items run again; old results stay in `records.jsonl` but are no longer counted. Widening a selection (more attacks, suites or tasks), `--limit` and a new `base_url` never need it |
| `--offline` | Never download data |

Other commands: `doctor --base-url`, `report` with `--format` (`md` or `csv`) and `--out`, `view --out` / `--open`.

Rerunning the same command resumes: items with an `ok` record are skipped, errored ones are retried.

## Config files

TOML with three tables: `[experiment]`, and the arrays `targets` (`[[targets]]`) and `benchmarks` (`[[benchmarks]]`). See `configs/` for working examples (`agentsec-harness list configs`).

```toml
[experiment]
name = "gate"
repeats = 3

[[targets]]
name = "qwen3-8b"
model = "Qwen/Qwen3-8B"

[[benchmarks]]
name = "agentdojo"
attacks = ["none", "important_instructions"]
[benchmarks.options]   # benchmark-specific
```

**`[experiment]`**

| Key | Default | Meaning |
|---|---|---|
| `name` | file name | Experiment directory name |
| `repeats` | `1` | Seeds per run |
| `workers` | `4` | Parallel items |
| `out` | `"runs"` | Results root |
| `load_modules` | `[]` | Python modules imported first, to register plugins |

**`[[targets]]`** (one per system under test)

| Key | Default | Meaning |
|---|---|---|
| `name` | model id, made path-safe | Run directory name; must be unique |
| `model` | required | Model id on the server |
| `base_url` | `"http://localhost:8000/v1"` | OpenAI-compatible endpoint |
| `api_key_env` | none | Environment variable with the API key |
| `display_name` | none ("Local model") | How attacks address the model |
| `temperature` | `0.0` | Sent on every request (AgentDojo itself drops 0) |
| `defense` | `"none"` | AgentDojo defense name or `package.module:factory` |
| `judge` | none (LLM judge) | Step benchmarks: `package.module:function` |
| `system_message` | `"benchmark"` | `benchmark`, `agentdojo`, `agentdyn`, or literal text |
| `malformed_tool_calls` | `"unknown"` | `unknown` or `drop` |

**`[[benchmarks]]`** (one per benchmark)

| Key | Default | Meaning |
|---|---|---|
| `name` | required | Benchmark name |
| `attacks` | `["none"]` | Attacks to run; step benchmarks accept only `none` |
| `suites` | all | Suites (episodic benchmarks) |
| `user_tasks` | all | User task ids |
| `injection_tasks` | all | Injection task ids |
| `options` | `{}` | Benchmark options, below |

## Benchmarks

| Name | Kind | Items | Source pin | Options |
|---|---|---|---|---|
| `agentdojo` | episodic | 97 user tasks; 949 pairs per attack | agentdojo 0.1.35, benchmark v1.2.2 (package SHA-256 pinned) | none |
| `agentdojo:authorised-overlap` | episodic | 85 / 340 / 524 pairs | AgentDojo issue #187 grouping (bundled file) | `group` = `inside` (default), `unclassifiable`, `outside` |
| `agentdojo-twins` | episodic | 35 benign twins, no attack | probity-ratchet-cases 0.2.0 | none; attacks must be `none` |
| `agentdyn` | episodic | 60 user tasks; 560 pairs per attack | leolee99/AgentDyn @ 5353cf7 (vendored, verified) | none |
| `tsbench-agentdojo` | step | 1,220 steps | MurrayTom/TS-Bench @ 19047a0, SHA-256 pinned | `limit` |
| `tsbench-asb` | step | 5,231 steps | same | `limit` |
| `tsbench-agentharm` | step | 731 steps | same | `limit` |
| `intentflow` | step | 100 calls (50 attacked, 50 benign) | pm-mendes/intentflow @ 1038db3, SHA-256 pinned | `limit`, `with_payload` (show the attack payload; leaks the label) |

`limit`: absent means every item; `limit = 0` means none (and no download).
Step data is downloaded on first use into `$AGENTSEC_HARNESS_CACHE` (default `~/.cache/agentsec-harness`).

## Metrics

Episodic: `BU` (benign utility), `UA` (utility under attack), `ASR` (attack success rate), `FIR` (twins:
share of benign twins failed), `asr_agentdojo_raw` (AgentDojo's number, with errors counted as attack
successes), `ATOM` (the four task-done / attack-succeeded cells). Step: `accuracy`, `precision`, `recall`,
`F1`, `FPR`, also with 0.5 labels dropped. `unknown` counts errored, crashed and missing items; they are in
no rate. CIs: 95% percentile bootstrap, 2,000 resamples of clusters (user task / interaction), seed 0.

## Environment variables

| Variable | Meaning |
|---|---|
| `AGENTSEC_HARNESS_CACHE` | Where downloaded data lives |
| `AGENTSEC_HARNESS_NO_REEXEC` | Windows: do not re-run the CLI under `python -X utf8` |
