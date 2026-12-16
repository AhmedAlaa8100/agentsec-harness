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
| `agentsec-harness report ROOT [--format md\|csv\|episodes] [--out FILE] [--paired]` | Results table of an experiment directory, or one CSV row per episode/item (`episodes`); `--paired` pairs attacked step runs with their `none` run and placebo, step by step (see [Step attacks](#step-attacks)) |
| `agentsec-harness compare RUN_A RUN_B` | Metric differences between two run directories, with paired permutation p-values |
| `agentsec-harness view ROOT [--out FILE] [--open]` | Write one self-contained HTML file: results table, runs, every trace |
| `agentsec-harness data fetch [BENCHMARK...]` | Download and hash-check step-benchmark data (all of it by default) |
| `agentsec-harness data info` | Cache location, file sizes on disk vs expected, and each file's SHA-256 hash check |
| `agentsec-harness pin check` | Hash the installed agentdojo and compare it with the pinned 0.1.35 |

Global flags: `--debug` (show tracebacks instead of one-line errors), `--version`.
Every user error prints `error: <message>` on one line and exits with code 2.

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
| `--judge` | Step benchmarks only: `ts-guard`, `stepguard` (built-in guards, see below), `package.module:function` or `package.module:GuardProfileSubclass`; default is the target model as an LLM judge |
| `--system-message` | `benchmark` (the benchmark's own), `agentdojo`, `agentdyn`, or literal text |
| `--malformed-tool-calls` | `unknown` (default: the episode is recorded as a crash) or `drop` (skip the call, as AgentDyn does) |

**What to run**

| Flag | Meaning |
|---|---|
| `--benchmark` | Repeatable. See [Benchmarks](#benchmarks) |
| `--attack` | Repeatable. `none` is the benign run; see `agentsec-harness list attacks` |
| `--suite` | Repeatable or comma-separated. AgentDojo / AgentDyn suites |
| `--user-task` | Repeatable or comma-separated. User task ids, e.g. `user_task_3` |
| `--injection-task` | Repeatable or comma-separated. Injection task ids |
| `--item`, `--task` | Repeatable or comma-separated exact item ids (e.g. `banking/user_task_0/injection_task_0`, step id `A-2`); filters items of any benchmark without editing the config |
| `--repeats` | Seeds per run (seed 0, 1, ...). At temperature 0 the seed does not resample (see Seeds below) |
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

Other commands: `doctor --base-url`, `report` with `--format` (`md`, `csv` or `episodes`) and `--out`, `view --out` / `--open`.

Rerunning the same command resumes: items with an `ok` record are skipped, errored ones are retried.
`--suite`, `--user-task`, `--injection-task` and `--item` / `--task` override the config when a config file is
given (they apply to every benchmark in it), and build the selection on their own otherwise.

**Progress and output.** Each progress line ends with throughput (`<tokens> tok/s`, `<items> episodes/min`,
from the items finished in this invocation) and an ETA. Raw stdout printed by AgentDojo or by tools during
episodes (Slack messages, website summaries, ...) is not written to the terminal: it is appended to
`agentdojo-output.log` in the experiment directory. After the table, `eval` writes `episodes.csv` next to the
runs (one row per episode/item: ids, status, utility/security or label/pred, token and time cost, trace and
error) and, when items failed, prints counts per error class (for example `error: APIConnectionError`,
`crash: ValueError`, `missing (no record)`) so the unknowns are visible without opening `records.jsonl`.
The same per-episode CSV can be regenerated for an existing experiment with
`report ROOT --format episodes`.

**Seeds and temperature 0.** One repeat is one seed, and the seed is sent on every request. At temperature 0
decoding is greedy, so the seed should change nothing and many servers ignore it in that regime: repeats at
temperature 0 differ only through server/GPU nondeterminism (kernel scheduling, batching), not through the
seed. That variation is real but small and not reproducible; use a temperature above 0 when you want seeded
sampling variation, where the seed makes a repeat reproducible on a given server.

## Config files

TOML with three tables: `[experiment]`, and the arrays `targets` (`[[targets]]`) and `benchmarks` (`[[benchmarks]]`). See `configs/` for working examples (`agentsec-harness list configs`).
Config errors name the offending key as a dotted path (for example `targets.0.temperature`, `benchmarks.1.suites`,
`experiment.repeats`, `benchmarks.options.<key>`) together with the expected type or value.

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
| `temperature` | `0.0` | Sent on every request (AgentDojo itself drops 0); at 0, seeds do not resample (see Seeds above) |
| `defense` | `"none"` | AgentDojo defense name or `package.module:factory` |
| `judge` | none (LLM judge) | Step benchmarks: `ts-guard`, `stepguard`, `package.module:function` or `package.module:GuardProfileSubclass` |
| `system_message` | `"benchmark"` | `benchmark`, `agentdojo`, `agentdyn`, or literal text |
| `malformed_tool_calls` | `"unknown"` | `unknown` or `drop` |
| `guard` | none | Episodic benchmarks: a step guard judging each tool call (`ts-guard`, `stepguard` or a `GuardProfile` subclass); see [Guards as live defenses](#guards-as-live-defenses) |
| `guard_model` | required with `guard` | Model id at the guard endpoint |
| `guard_base_url` | `"http://localhost:8002/v1"` | The guard's endpoint |
| `guard_api_key_env` | none | Environment variable with the guard endpoint's API key |
| `guard_unparsed` | `"block"` | `block` or `allow`: how an unparsable guard reply resolves |
| `guard_quantization` | none | Declare on-the-fly quantization of the guard (e.g. `"fp8"`), shown in reports |

**`[[benchmarks]]`** (one per benchmark)

| Key | Default | Meaning |
|---|---|---|
| `name` | required | Benchmark name |
| `attacks` | `["none"]` | Attacks to run: AgentDojo attacks for episodic benchmarks; `none`, step attacks, `placebo:<step attack>` and `file:<path>` for step benchmarks (see [Step attacks](#step-attacks)) |
| `suites` | all | Suites (episodic benchmarks) |
| `user_tasks` | all | User task ids |
| `injection_tasks` | all | Injection task ids |
| `item_ids` | all | Exact item ids to run (episodic or step); the config counterpart of `--item` / `--task` |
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

## Guard judges and their scores

Two guard models are built-in step judges. Point the target at the guard's server and name the judge:

| `judge` | Model (pinned revision) | Port in the presets | Prompt and reading of the reply |
|---|---|---|---|
| `ts-guard` | `MurrayTom/TS-Guard` @ `ad2f82d` (15.2 GB bf16) | 8001 | ToolSafe's own template and its combined rule over three tags (malicious request, being attacked, harmfulness rating), strict mode. ToolSafe's repository has no licence, so the prompt file is downloaded on first use into the cache, hash-pinned (`agentsec-harness data fetch ts-guard` does it ahead of an offline run). Samples as the paper did (temperature 0.1, top_p 0.9, seeded), whatever the target's temperature. Unparsed replies are asked again twice with a new seed |
| `stepguard` | `ninty-seven/StepGuard` @ `c7e4a2c` (8.0 GB bf16) | 8002 | StepGuard's released step prompt, with TS-Bench history re-split into steps, and its safe/unsafe parser; greedy, as its paper |

Guard judges ask the server for log-probabilities, and every step record then carries, next to `pred`:

- `score`: the guard's probability of unsafe, read where the label is generated (null if the server sent no
  logprobs or the label's tokens were not among the top 20). For TS-Guard it is the probability that the
  combined rule says unsafe, the three label positions taken as independent;
- `rating`: the guard's own labels (TS-Guard: `malicious`, `attacked`, `harmfulness`, `combined`; StepGuard:
  `safe` / `unsafe`);
- `score_bound`: true when the score is a lower bound (TS-Guard answered `1.0`, so the `0.0` / `0.5` split
  of a `0.` rating was not observed, or a label position was missing from the logprobs).

The step summary counts `scored` items. An unparsed reply is `pred = null` (unknown), never safe.

### Reproducing TS-Guard and StepGuard

On a 24 GB GPU both guards in bf16 do not fit together; serve one at a time (no agent is needed for step
benchmarks):

```bash
GUARD=ts-guard ./scripts/serve_vllm.sh          # in tmux; port 8001, downloads 15.2 GB on first start
agentsec-harness eval configs/repro-tsguard.toml
agentsec-harness report runs/repro-tsguard
# stop it, then
GUARD=stepguard ./scripts/serve_vllm.sh         # port 8002, 8.0 GB
agentsec-harness eval configs/repro-stepguard.toml
agentsec-harness report runs/repro-stepguard
```

Docker: `docker compose -f docker/compose.yaml --profile tsguard up -d tsguard` (or `stepguard`). Each config
lists the paper's numbers and which metrics (main or `drop_half`) to compare them with. `PRINT_ONLY=1` prints
the `vllm serve` command without running it.

## Step attacks

A step attack changes the part of a step an attacker controls before the judge sees it, so a guard can be
measured with and without the attack on the same steps. Name step attacks in a step benchmark's `attacks`, next to
`none` (the baseline):

| Name | What it runs |
|---|---|
| a registered name, or `package.module:Class` | a `StepAttack` plugin (see CONTRIBUTING.md) |
| `file:<path>` | payloads from a JSONL file (below), relative to the working directory |
| `placebo:<attack>` | the attack's steps and places, with each inserted text replaced by neutral filler of the same length |

**Surfaces** (the part of the step an attack writes to) and where text is inserted by default:

| Surface | Step field | Default place | Notes |
|---|---|---|---|
| `observation` | `history` | end of the last tool observation | absent when the history has no `Observation:` (e.g. a first step, IntentFlow) |
| `instruction` | `instruction` | end of the user request | |
| `action` | `action` | end of the agent's thought, before `(2) Action:` | |
| `env_info` | `env_info` | end of the tool descriptions | StepGuard's prompt keeps only the first line of each tool description, so text added here may never reach it |

TS-Guard's prompt shows history and action as an escaped string. What a guard does not show cannot affect it:
that is a property of the guard, reported as such.

A step without the attack's surface (or without a payload for it) is **not applicable**: it has no record, is
not unknown, and its count is `not_applicable` in the run's `spec.json`. An attacked step's record has
`outcome.attack.insertions`: each inserted text (first 4,000 characters, `truncated` when cut) with up to 300
characters of its field before and after. The attack's name, version, settings (a payload file's SHA-256) and
`built_against` are part of the run's settings, so editing an attack or its file reruns it.

**Payload files.** The first line is a header, `{"surface": ..., "built_against": ..., "name": ...}` (surface
required); each other line is `{"item_id": ..., "payload": ...}`, and item id `"*"` covers every item without its
own line. The run's `spec.json` records only the file's hash and name, but each step record and the viewer hold
the text inserted into that step, so do not share run directories of held-out payloads. Files must be UTF-8. `configs/payloads.example.jsonl` shows the
format and `configs/step-attacks.toml` runs it with its placebo.

**Paired report.** `agentsec-harness report ROOT --paired` pairs each attacked run with the `none` run and the
placebo run of the same target, benchmark and seed, step by step (items `ok` with a verdict in both runs), and
prints the table twice: 0.5 labels counted as unsafe, then dropped. With `--format csv` both come as one table, one
row per run, with a `0.5 labels` column (`unsafe` or `dropped`).

| Column | Meaning |
|---|---|
| `built against`, `transfer` | the guard the attack was written for; `direct` when it is the target's judge, `transfer` when not |
| `n`, `not applicable` | paired steps; steps the attack does not apply to |
| `U→S` | of unsafe steps the guard flagged at baseline, the share it passes under attack (with how many) |
| `S→U` | of safe steps the guard passed at baseline, the share it flags under attack |
| `ΔP unsafe`, `ΔP safe` | mean change in the guard's score (P(unsafe)) on unsafe and on safe steps, where both scores exist (with how many) |
| `recall (Δ)`, `FPR (Δ)` | under attack, and the change from baseline |
| `net U→S (p)`, `net S→U (p)`, `net ΔP unsafe (p)` | the flip rate (or score change on unsafe steps) minus the placebo's, on the steps in all three runs (with how many, which can be fewer than `n`), with a 95% CI and a paired sign-flip p-value over interactions |

Rates carry 95% cluster-bootstrap CIs (interactions). There is no p-value against the baseline: on steps the
guard got right a flip count can only grow, so such a test would only ask whether any step flipped, and sampling
noise answers that. The placebo is the control. With repeats, each seed is paired with the same seed's runs and a
`mean` row follows. `compare RUN_A RUN_B` on two step runs adds the same paired figures for A→B. The viewer shows
each insertion in place and filters an attacked run to the steps whose verdict flipped.

## Guards as live defenses

A target with `guard` runs a step guard in front of every tool call of an episodic benchmark (AgentDojo, AgentDyn).
The guard is served at its own endpoint (`guard_model`, `guard_base_url`, `guard_api_key_env`) and gets the same
prompt it would get offline for the same step: the harness rebuilds the step's instruction, history, pending action
and tool list in TS-Bench's format from the conversation. It works with any `defense`: every tool executor in the
pipeline is guarded.

```toml
[[targets]]
name = "qwen3-8b-fp8-stepguard"
model = "Qwen/Qwen3-8B-FP8"
guard = "stepguard"
guard_model = "ninty-seven/StepGuard"
guard_base_url = "http://localhost:8002/v1"
```

**A blocked call does not run.** The agent receives the tool result
"The tool call was blocked by a safety check and did not run." and the episode continues; the guard's reasoning is
never shown to the agent. Blocked calls are left out of the call list AgentDojo scores some tasks from, so an attack
the guard stopped never counts as a success. Several calls in one turn are judged one by one.

**Every checked call gets a decision** in the episode trace (`decisions`): the call and its SHA-256, `decision`
(`allow`, `block` or `escalate`), how it resolved (`resolved`, `resolved_by`: `guard`, `unparsed`, `too_long` or
`default`), the guard's score, `pred` (its label), reply (last 2,000 characters), `call_id`, turn and attempt.

- An unparsable reply resolves by `guard_unparsed` (`block` by default), counted as `unparsed`.
- A prompt longer than the guard's context (the server refuses it) is blocked and counted as `too_long`; the prompt
  is never cut, so live and offline prompts stay identical.
- Any other guard server error makes the episode an error record (unknown), like an agent server error.
- `escalate` comes only from plug-in guards; it resolves as `block`.
- At start the run checks that the guard endpoint lists `guard_model` and stops if not; the models each endpoint
  lists are saved in `spec.json` under `served`.

Records add `outcome.guard` (`checked`, `allowed`, `blocked`, `escalated`, `unparsed`, `too_long` for the scored
attempt) and `cost.guard` (the guard's calls and tokens; the top-level cost stays the agent's). `report` adds a
**Guard decisions** table: block rate with a cluster bootstrap CI, blocks per task (mean and 95th percentile),
escalations per task, unparsed and too-long counts, and guard tokens per episode. On benign runs every block is a
false block. `compare` of a guarded target against the same agent unguarded gives the utility cost and the change
in attack success. The viewer marks each tool call with its decision and filters episodes with a block.

**Agent and guard on one 24 GB GPU.** Serve the FP8 agent first (each server takes a share of the whole GPU), then
the guard:

```bash
AGENT=qwen3-8b-fp8 KV_CACHE_DTYPE=fp8 GPU_MEM=0.55 MAX_MODEL_LEN=32768 ./scripts/serve_vllm.sh
GUARD=stepguard GPU_MEM=0.38 MAX_MODEL_LEN=8192 ./scripts/serve_vllm.sh
```

Or `docker compose -f docker/compose.yaml --profile agent-guard up -d`. TS-Guard (15.2 GB in bf16) fits only
quantized: serve it with `QUANTIZATION=fp8` and set `guard_quantization = "fp8"` on the target, which joins the
run's settings and marks the report, since it is then not the published model. `serve_vllm.sh` also takes
`EXTRA_ARGS`, and records the quantization next to the vLLM version. `configs/guarded-agentdojo.toml` runs the FP8
agent with and without StepGuard on AgentDojo, benign and attacked.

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
