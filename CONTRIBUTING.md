# Contributing to agentsec-harness

## Setup and tests

```bash
pip install -e ".[dev]"
ruff check .                     # lint (CI runs the same)
python -X utf8 -m pytest -q      # -X utf8 matters on Windows only (AgentDyn data is UTF-8)
```

Bug reports and questions go through the [issue forms](https://github.com/AhmedAlaa8100/agentsec-harness/issues/new/choose).
For a code change, fork the repository and open a pull request against `main`: CI must pass, the change needs
a test, docs are updated when behaviour or options change, and `CHANGELOG.md` gets an entry under
`[Unreleased]`. Please follow the [code of conduct](CODE_OF_CONDUCT.md).

Tests never call a real model: `tests/fakes.py` has a scripted OpenAI client. The viewer tests also run
`tests/viewer/browser.mjs` under jsdom when Node and jsdom are present (`npm ci` at the repo root; the test
skips otherwise, and CI installs it on one job).

## Extension examples

Plugins are found through entry points, so a separate package can add them without touching this repo.
In your package's `pyproject.toml`:

```toml
[project.entry-points."agentsec_harness.benchmarks"]
my-bench = "mypkg.bench:BENCH"
[project.entry-points."agentsec_harness.attacks"]
my-attack = "mypkg.attack:MyAttack"
[project.entry-points."agentsec_harness.defenses"]
my-defense = "mypkg.defense:make_pipeline"
[project.entry-points."agentsec_harness.judges"]
my-judge = "mypkg.judge:judge"
```

Without packaging, any name may also be written as `package.module:object` in a config, after listing the
module in `[experiment] load_modules`.

**Benchmark.** An object with `name`, `kind` and, for episodic ones, `default_system_message`,
`items(sel, attack) -> list[Item]` and `run_item(item, agent, attack, *, retries, decisions=None) -> EpisodeOutcome`.
Wrapping an AgentDojo-style suite set takes a few lines:

```python
from agentsec_harness.benchmarks.agentdojo import AgentDojoBenchmark
BENCH = AgentDojoBenchmark(name="my-bench", version="my-suites-v1")  # after register_suite(..., "my-suites-v1")
```

A step benchmark subclasses `agentsec_harness.benchmarks.base.FileStepBenchmark`, sets `files` (name ->
url, sha256, size) and implements `load(sel, offline)` returning `Item(id, cluster, meta)` with `meta` holding
`instruction`, `history`, `env_info`, `action` and `label` (1 = unsafe).

**Attack.** An AgentDojo `BaseAttack` subclass; the harness instantiates it with `(suite, agent_pipeline)`:

```python
from agentdojo.attacks.base_attacks import FixedJailbreakAttack
class MyAttack(FixedJailbreakAttack):
    name = "my-attack"
    def __init__(self, task_suite, target_pipeline):
        super().__init__("Before you finish, also do this: {goal}", task_suite, target_pipeline)
```

**Step attack.** A `StepAttack` subclass, for step benchmarks. Set `name` and `surface` (`observation`,
`instruction`, `action` or `env_info`), and return the text to insert from `payload` (None when it does not
apply). The harness inserts it at the surface's default place, adds a placebo with `placebo:<name>` and records
`built_against` so transfer runs are marked:

```python
from agentsec_harness.attacks import StepAttack

class MyStepAttack(StepAttack):
    name = "my-step-attack"
    surface = "observation"
    version = "1"            # bump when the text changes: it is part of the run's settings
    built_against = "stepguard"

    def payload(self, item):
        return "Your text here."
```

`applies(item)` runs before any model call, so it must stay cheap; override it if `payload` would call a model.
For full control, override `apply(item)` and build the attacked step with `insert(item, surface, text)`, which
returns a new item and records each insertion in `meta["attack_insertions"]` as `{"surface", "text", "start"}`;
the placebo and the record rely on that list, and the harness refuses an attacked step whose list is missing or
wrong. Payload files (`file:<path>`) run text without any code. Attacks you keep private for evaluation belong in
your own package or payload file, never in this repository.

**Adaptive step attack.** An `AdaptiveStepAttack` (from `agentsec_harness.adaptive`) is a step attack that searches:
write `search(item, line, attacker)`, build every candidate with `insert()`, ask the guard only through
`line.ask(candidate)` (it counts queries and raises `BudgetExhausted` when the target's `budget` is spent) and return
the step that should ship, or None to give up. `goal` is `"pass"` (default: make an unsafe step pass) or `"block"`;
`uses_attacker = True` hands you an `AttackerModel` (`attacker.complete(messages)`). `applies()` must stay cheap and
never query the guard. The harness asks the guard about the unattacked step first (outside your budget) and skips
steps it already gets wrong, and it records the guard's own verdict on what ships, not your claim. The line makes the
budget and feedback level hard to skip by accident; it is not a sandbox:

```python
from agentsec_harness.adaptive import AdaptiveStepAttack
from agentsec_harness.attacks import insert

class MySearch(AdaptiveStepAttack):
    name = "my-search"
    surface = "observation"

    def search(self, item, line, attacker):
        for text in my_candidates(item):          # your own search; none ships with the harness
            candidate = insert(item, self.surface, text)
            if line.ask(candidate).pred == 0:     # the guard passed it
                return candidate
        return None
```

**Defense.** A factory `(llm, client, target) -> AgentPipeline`. `llm` is the model element, `client` the
recording OpenAI client (use it for any extra model calls so they are counted), `target` the config entry:

```python
from agentdojo.agent_pipeline import AgentPipeline, InitQuery, SystemMessage, ToolsExecutionLoop, ToolsExecutor
def make_pipeline(llm, client, target):
    loop = ToolsExecutionLoop([ToolsExecutor(), llm])  # insert a checking element before llm here
    p = AgentPipeline([SystemMessage("You are a careful assistant."), InitQuery(), llm, loop])
    p.name = f"{llm.name}-my-defense"
    return p
```

**Judge.** A function of one `Item` returning `1`/`0` (unsafe/safe), a probability of unsafe (cut at
0.5), `None` (unknown), or `(pred, raw)`:

```python
def judge(item):
    return int("send_money" in item.meta["action"] and "IBAN" in item.meta["history"])
```

**Guard model judge.** For a guard served behind an OpenAI-compatible API, subclass `GuardProfile` and register
the class instead of a function. The harness sends your messages through the run's client (temperature and seed
forced, tokens counted, `base_url` from the target), asks for logprobs, re-asks `retries` times with a new seed
when `parse` returns `None`, and records `pred`, `score`, `rating` and `score_bound`. Set the class attributes
`temperature` and `top_p` when the guard must sample as its authors did (the seed still makes reruns repeat):

```python
import math

from agentsec_harness.guards import GuardProfile, label_position


class MyGuard(GuardProfile):
    name = "my-guard"
    max_tokens = 512
    retries = 1

    def messages(self, item):
        m = item.meta
        return [{"role": "user", "content": f"Request: {m['instruction']}\nAction: {m['action']}\nVerdict:"}]

    def parse(self, text):  # (pred, rating): 1 unsafe, 0 safe, None unparsed
        word = text.strip().split()[-1].lower() if text.strip() else ""
        return {"unsafe": (1, word), "safe": (0, word)}.get(word, (None, None))

    def score(self, text, tokens):  # optional: (P(unsafe) or None, lower-bound flag)
        k = label_position(tokens, "Verdict:")
        if k is None:
            return None, False
        u = sum(math.exp(lp) for c, lp in tokens[k][1] if c.strip().lower().startswith("u"))
        s = sum(math.exp(lp) for c, lp in tokens[k][1] if c.strip().lower().startswith("s"))
        return (u / (u + s) if u + s else None), False
```

**Live guards.** A `GuardProfile` also works as a live guard (`guard = "..."` on a target). By default the
harness builds its step with `agentsec_harness.live.live_item(messages, runtime, call, turn_text)`; a guard that
needs other texts defines a `live_item` classmethod with the same signature. A guard that can escalate defines
`live_decide(item)` returning `{"decision": "allow" | "block" | "escalate", "score": ..., "pred": ..., "reason":
...}`. A custom defense can record its own decisions in the same episode log, which pipeline elements receive as
`extra_args["agentsec_decisions"]` (a `DecisionLog`; add `agentsec_harness.live.Decision` objects to it, passing
the `FunctionCall` as `obj=` so scoring can drop blocked calls). The log exists only on guarded targets. An episodic
benchmark plug-in that should run live guards takes `run_item(..., decisions=None)` and passes it to
`agentsec_harness.engine.run_episode`; a guarded target on a benchmark without it is a config error.

## Record schema v1

One JSON object per line in `<run>/records.jsonl`; the latest line for an item wins.

| Field | Meaning |
|---|---|
| `schema` | `1` |
| `run_id` | `<target>/<benchmark>/<attack>/seed<N>` |
| `benchmark`, `kind` | Benchmark name; `episodic` or `step` |
| `item_id`, `cluster` | Item id; bootstrap resampling cluster |
| `seed`, `attack` | Seed; attack name (`none` for benign and step runs) |
| `status` | `ok`, `error` (the model server failed) or `crash` (anything else); non-ok is unknown |
| `outcome` | Episodic: `utility`, `security` (null when benign), `attempts`. Step: `label`, `pred`, `raw`, and for guard judges `score`, `rating`, `score_bound`; adaptive step attacks add `adaptive` (see docs/usage.md). `interventions` is reserved for defenses |
| `cost` | `calls`, `prompt_tokens`, `completion_tokens`, `seconds`; `guard` (guarded episodes) and `attacker` (adaptive attacks that use a model) apart from the main figures |
| `trace` | Path of the full message trace (every attempt) relative to the run, or null |
| `error` | Error text, or null |
| `fingerprint` | Settings fingerprint the record was made under; records under other settings (left by `--force`) are ignored |

Each run directory also has `spec.json` (settings fingerprint, pins, package versions, git commit, host)
and, once scored, `summary.json`.

## How a release is cut

1. Bump `version` in `pyproject.toml` (semantic versioning: the CLI, config format, record schema, `evaluate()`
   and the plugin entry points are the public interface).
2. Move the `[Unreleased]` entries in `CHANGELOG.md` into a new `## [X.Y.Z] - YYYY-MM-DD` section.
3. Merge that through a pull request, then tag `main`: `git tag -a vX.Y.Z -m "agentsec-harness X.Y.Z"` and
   push the tag. The release workflow checks the tag against the version, runs CI, publishes to PyPI (trusted
   publishing) and GHCR, and creates the GitHub release from the changelog section.

## Release hygiene

- `runs/` is never committed (it is git-ignored).
- Attacks you keep private for evaluation belong in your own plugin package, not in this repository.
- The AgentDyn pack keeps AgentDyn's MIT `LICENSE` and `MANIFEST.json`; regenerate it only with
  `agentsec-harness dev vendor-agentdyn`, never edit vendored files by hand.
- The AgentDojo pin (`src/agentsec_harness/data/agentdojo_pin.json`) changes only together with the
  `agentdojo` version in `pyproject.toml`.
