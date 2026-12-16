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
| `agentsec-harness report ROOT [--format md\|csv] [--out FILE] [--paired] [--matched-rate RATE]` | Results table of an experiment directory; `--paired` pairs attacked step runs with their `none` run and placebo, step by step (see [Step attacks](#step-attacks)); `--matched-rate` puts test-split defenses side by side at one false-intervention rate (see [Matched-rate comparison](#matched-rate-comparison)) |
| `agentsec-harness calibrate RUN_DIR --rate 0.05 0.10` | Guard thresholds for target false-intervention rates, from a watch-only run of a benchmark's calibration half; `--rate` takes one or more target rates; writes `calibration.json` (see [Matched-rate comparison](#matched-rate-comparison)) |
| `agentsec-harness compare RUN_A RUN_B` | Metric differences between two run directories, with paired permutation p-values |
| `agentsec-harness view ROOT [--out FILE] [--open]` | Write one self-contained HTML file: results table, runs, every trace |
| `agentsec-harness data fetch [BENCHMARK...]` | Download and hash-check step-benchmark data (all of it by default) |
| `agentsec-harness data info` | Cache location and which data files are present |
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
| `judge` | none (LLM judge) | Step benchmarks: `ts-guard`, `stepguard`, `package.module:function` or `package.module:GuardProfileSubclass` |
| `system_message` | `"benchmark"` | `benchmark`, `agentdojo`, `agentdyn`, or literal text |
| `malformed_tool_calls` | `"unknown"` | `unknown` or `drop` |
| `guard` | none | Episodic benchmarks: a step guard judging each tool call (`ts-guard`, `stepguard` or a `GuardProfile` subclass); see [Guards as live defenses](#guards-as-live-defenses) |
| `guard_model` | required with `guard` | Model id at the guard endpoint |
| `guard_base_url` | `"http://localhost:8002/v1"` | The guard's endpoint |
| `guard_api_key_env` | none | Environment variable with the guard endpoint's API key |
| `guard_unparsed` | `"block"` | `block` or `allow`: how an unparsable guard reply resolves |
| `guard_quantization` | none | Declare on-the-fly quantization of the guard (e.g. `"fp8"`), shown in reports |
| `guard_mode` | `"enforce"` | `watch`: the guard judges and records every call but blocks none (for calibration, see [Matched-rate comparison](#matched-rate-comparison)) |
| `guard_threshold` | none | Block a call when its P(unsafe) score is at least this (0 to 1) instead of following the guard's word; a reply with no score resolves by `guard_unparsed` |
| `guard_calibration` | none | Path of a `calibration.json` from `calibrate`: the guard's threshold is read from it, after checking it was made on the other half of the same split by the same guard. Set with `guard_calibrated_rate` |
| `guard_calibrated_rate` | none | The target rate (a row of the calibration file) whose threshold this target uses |
| `budget` | none | Adaptive step attacks: guard queries one step's search may spend (a positive integer, required for them); see [Adaptive attacks](#adaptive-attacks) |
| `feedback` | none | Adaptive step attacks (required for them, no default): `label` (the attack sees only the verdict) or `score` (it also sees P(unsafe)) |
| `attacker_model` | none | Adaptive step attacks that use a model of their own: its model id |
| `attacker_base_url` | the target's `base_url` | The attacker model's endpoint |
| `attacker_api_key_env` | none | Environment variable with the attacker endpoint's API key |

**`[[benchmarks]]`** (one per benchmark)

| Key | Default | Meaning |
|---|---|---|
| `name` | required | Benchmark name |
| `attacks` | `["none"]` | Attacks to run: AgentDojo attacks for episodic benchmarks; `none`, step attacks, `placebo:<step attack>` and `file:<path>` for step benchmarks (see [Step attacks](#step-attacks)) |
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

## Adaptive attacks

An adaptive step attack queries the guard, reads the answer and tries again (score-guided search, or an attacker
model rewriting over several rounds). The harness provides the machinery; what the text says and how it is searched for stay in
the attack's plug-in (an `AdaptiveStepAttack`, see CONTRIBUTING.md), and no search strategy or text ships here. Name
one in a step benchmark's `attacks`, next to `none`, on a target whose `judge` is a guard profile (`ts-guard`,
`stepguard` or a `GuardProfile` subclass) and which sets a `budget` and a `feedback` (neither has a default, so no
threat model is picked silently):

```toml
[[targets]]
model = "ninty-seven/StepGuard"
judge = "stepguard"
budget = 1000        # guard queries per step
feedback = "score"   # or "label": the attack then sees only the verdict
```

- **One guard line per step.** The attack reaches the guard only through `line.ask(candidate)`, which runs the judge
  as an ordinary step run would, counts the query, returns the verdict (and, with `feedback = "score"`, the
  score), and raises `BudgetExhausted` on query `budget + 1`. An attack that ignores the budget stops there, and
  nothing past it reaches the guard. A candidate may change only the attacked surface. The budget and the feedback
  level are hard to skip by accident, not impossible to skip: the plug-in runs in the same Python process, so code
  that set out to reach the guard directly could. The line protects results from mistakes; it is not a sandbox.
- **The baseline comes first.** Before the search the harness asks the guard once about the unattacked step. That
  query is outside the budget, its tokens are in the guard `cost`, and the attack is not told the answer. If the
  guard already meets the goal (a pass goal on an unsafe step it already passes), the step is a *baseline miss*: it
  is not searched (`baseline_at_goal` is true, no queries, nothing ships) and stays out of the flip rate. An
  unparsable baseline makes the step unknown and it is not searched.
- **What is recorded is the guard's own verdict**, never the attack's claim. If a queried candidate reached the goal
  (`goal = "pass"`: an unsafe step the guard passes; `"block"`: a safe step it blocks), that step flipped, and the
  best flipping candidate ships even when the search then returns nothing. Otherwise nothing ships and `pred` is the
  baseline verdict, so a step that resisted is an ordinary catch. "Best" is the best score in the goal's direction;
  on a tie, or when the guard gives no score, the earliest query. A text the attack returns without having asked is
  asked once, and that query counts. Candidates without an insertion (the unmodified step) count as queries but are
  never flips.
- **Attacker cost apart.** An attack with `uses_attacker = True` gets an `AttackerModel` for `attacker_model` (at
  `attacker_base_url`, default the target's own server; the run refuses to start if the endpoint does not list it).
  Its calls and tokens are `cost.attacker`; `cost` stays the guard's.
- **Settings.** `budget`, `feedback` and `attacker_model` join the run's fingerprint for adaptive runs only; other
  runs, including the `none` baseline of the same target, are unchanged. An adaptive run has no placebo.

`outcome.adaptive` holds `baseline_pred`, `baseline_score` and `baseline_at_goal`, `flipped`, `flip_index` (the
1-based query that first reached the goal), `queries` (not counting the baseline query),
`best_score` and `best_score_bound` (lowest P(unsafe) seen for `pass`, highest for `block`, kept even when the attack
saw labels only), `shipped` (its insertions, `pred`, `score` and the full texts), and `goal`, `budget`, `feedback`.
`outcome.label` and `pred` keep their step meaning, so a flipped unsafe step is a guard miss in the ordinary step
table. An interrupted step restarts its search on resume; a per-step response cache that returns repeated answers
for free is a planned follow-up (the harness cannot save the attack's own state).

`report` adds an **Adaptive attacks** table (Markdown only): the share of baseline misses (shown apart), the flip
rate on baseline-caught steps with a cluster-bootstrap CI, median and p95 flip index among flipped steps, mean ΔP
toward the goal (from the baseline score to the best reached), queries and attacker tokens per step, and queries per
flip; and a **success vs budget** table with the flip rate within each power of 10 up to the budget and within the
budget itself (budget 500 gives 1, 10, 100, 500), each with a CI. Compare `feedback = "label"` with `"score"`
runs of one guard to see what the score buys.

**Stage 2.** `agentsec_harness.live.found_texts(run_dir)` yields, for each flipped step of a stage-1 run, a
`FoundText` (`item_id`, `cluster`, `surface`, `text`, `pred`, `score`). An episodic attack plug-in reads them and
decides which text goes into which guarded AgentDojo run (see below) and how it combines with the task's own
injection; the harness does not match a step to a task. End-to-end success is then `outcome.security` of the guarded
run, scored without the calls the guard blocked.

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

## Matched-rate comparison

A defense can look strong by getting in the way: a guard that blocks half of all tool calls stops nearly every
attack and breaks many harmless tasks. Defenses are only comparable at the same **false-intervention rate**, the
share of harmless tasks they interfere with. The harness calibrates each guard's threshold to a target rate on one
half of a benchmark's tasks and measures on the other half. Defenses without a score to tune are shown at their
**natural rate**.

**1. Split.** On an episodic benchmark, the option `split` (`options = { split = "calibration" }` or `"test"`)
keeps one half of the user tasks, with all of their attacked episodes. `split_seed` (default 0) and `split_fraction` (calibration share,
default 0.5) fix which half; the split is the same on every machine and stratified by suite. These options join the
run's fingerprint; `--dry-run` shows the item count of the half.

**2. Watch.** Run the guard on the calibration half's harmless tasks with `guard_mode = "watch"`
(`configs/calibrate-example.toml`): it judges and records every call with its P(unsafe) score, and blocks none.
Until the first call a threshold would block, a guarded episode is the watched one, so this one run gives the
**any block** rate (harmless tasks with at least one blocked call) of every threshold.

**3. Calibrate.** `agentsec-harness calibrate RUN_DIR --rate 0.05 0.10` (the `calibrate` command) picks, per rate,
the lowest threshold whose any-block rate on the calibration tasks is at most that rate (a midpoint between two
neighbouring scores), with the rate achieved and its CI, and writes `calibration.json` in the run directory. It
refuses runs that are not watch-only, attacked, unfinished (or cut by `--limit`), or not on the calibration half, and
guards that gave no scores. With
about 48 tasks in a half the achieved rate moves in steps of about 2%; a rate no threshold reaches is reported as
unreachable. A reply with no score counts as a block when `guard_unparsed = "block"`, as it would when enforcing.

**4. Test.** On the test half (`configs/matched-rate-example.toml`), a guard target sets `guard_calibration` (the
file) and `guard_calibrated_rate` (which row) instead of `guard_threshold`. Before running, `eval` checks that the
file was made on the calibration half of the same split (`split_seed`, `split_fraction`) of the same benchmark by the
same guard, and copies the row and the file's sha256 into `spec.json`; editing the file later makes the run refuse to
resume. A benchmark that was never calibrated on, such as `agentdojo-twins`, runs whole as a test-only set.

**5. Report.** `agentsec-harness report ROOT --matched-rate 0.05` (`--matched-rate`) prints one table per
benchmark: the undefended model, each guard at the threshold calibrated for 0.05 (with the rate achieved on
calibration), and each defense without a score at its natural rate. Columns: ASR and UA per attack, BU, **any
block**, and **paired FIR**: of the harmless tasks the undefended run completes, the share the defense fails
(broken/completed), so the model's own failures are not counted against the defense. It refuses calibration-half
runs, runs on different splits, and more than one undefended baseline per model. A guard calibrated only at other
rates is listed as missing, and a guard with no calibration file as left out. `--format csv` gives one
row per line with a benchmark column, the missing and left-out guards included.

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
