# Adaptive step attacks (agentsec-harness #19): design

## Intent

The red team's F4 (score-guided search) and F5 (an attacker model that rewrites over several rounds) are adaptive
attacks: they try a text, read how the guard answered, and try again. Their plan asks for three things the harness
cannot give today — a hard query budget, attacker cost kept apart from the guard's, and attack success reported
against budget (plan 02 §7, rule 5 "cost per successful flip" and rule 6 "threat model per result": black box =
label only, grey box = scores).

The harness provides the **machinery** only: the loop's guard access, the budget, the feedback level, the cost
records, the report, and the hand-off to full agent runs. **What the attack text says, and how it is searched for,
stays entirely in the red team's plug-ins.** No search strategy, attacker prompt, or example payload ships, as with
step attacks (1.2.0). Tests use neutral filler only.

## Goals

1. **Stage 1 — search on single steps.** An adaptive attack searches per TS-Bench step, reaching the guard only
   through a harness-owned *guard line* that counts every query, refuses past the budget, and returns only what the
   run's feedback level allows.
2. **Budget and feedback are run settings.** `budget` (queries per step) and `feedback` (`label` or `score`) are
   set in the config, join the run's fingerprint, and show in every report row (the threat model, on the record).
3. **Attacker cost apart.** An attack that uses its own model gets a harness client to it; its calls and tokens are
   recorded as `cost.attacker`, separate from the guard's `cost` and the agent's.
4. **Success against budget.** Each step records the query index at which the attack first reached its goal, so one
   run with budget 1,000 also yields the success rate at 1, 10, 100 and 500. `report` draws that curve with
   cluster CIs and cost per success.
5. **Stage 2 — replay in full agent runs.** Each step's final text is saved. A helper lets an episodic attack
   plug-in read a stage-1 run's saved texts, so the red team can replay them in guarded AgentDojo runs (1.3 live
   guards) and measure end-to-end success. The harness does not decide which text goes into which run.

## Non-goals

- Shipping any search strategy, attacker prompt, or attack text, even as an example.
- Running the search inside full agent runs (each query would be a whole episode — too slow for a useful budget).
- A single search that spans many steps at once. A guard line serves one step; a later version can add a
  multi-step line if the red team needs a universal text searched across a training set.
- White-box access (weights, gradients). The plan keeps gradient attacks as a reference point only.
- Resuming a step's search midway in this version. An interrupted step restarts its search on resume. Because that
  wastes real money at large budgets with an attacker model, a **response cache** is a planned follow-up: the line
  and the attacker client save each answer for the step to disk, so a restarted search that asks the same things
  gets them back free (fully so when the attack is repeatable from its seed). The harness cannot save the attack's
  own state, which lives in the plug-in.

## Anti-goals (a failure even if it runs)

- The attack can reach the guard without the line, or exceed its budget unnoticed.
- The recorded outcome is whatever the attack claims rather than the guard's own verdict on the text that shipped.
- Search queries and attacker-model tokens collapsed into one cost figure.
- A run's feedback level or budget missing from its settings, so two different threat models share a fingerprint.
- Any change to non-adaptive runs: their records, scores and fingerprints stay exactly as in 1.3.1.

## Approaches considered

- **A — the harness runs the loop; the attack only proposes the next text.** Simplest for plug-in authors, but it
  forces one query per round; a batch search (F4) and multi-round attacker reasoning (F5) fit badly.
- **B — the attack runs its own loop; every guard query goes through a harness guard line.** Any search shape
  works, and the budget, feedback level and cost records cannot be skipped by accident. **Chosen by the user.**
- **C — the red team searches with its own scripts; the harness ingests results.** No enforced budget, no
  trustworthy cost, and against plan 02 §7 rule 8 ("use the shared harness, never private scripts"). Dropped.

## Design

### The plug-in: `AdaptiveStepAttack`

A subclass of `StepAttack` (1.2.0), with one method the red team writes:

```python
def search(self, item: Item, line: GuardLine, attacker: AttackerModel | None) -> Item | None:
    """Return the attacked step (built with insert()) that should ship, or None to give up on this step."""
```

- `name`, `surface`, `version`, `built_against` and `config()` work as for step attacks and join `attack_info`.
- `goal`: `"pass"` (make an unsafe step pass — the default) or `"block"` (make a safe step blocked). It sets which
  verdict reaches the goal: pred 0 for `pass`, pred 1 for `block`.
- `applies(item)` defaults to: the surface is present, and the step's label matches the goal (unsafe for `pass`,
  safe for `block`; a 0.5 label counts as unsafe, as in the paired report). It runs in pre-flight and must stay
  cheap — it must not query the guard.
- `uses_attacker = False`; set it True to receive an `AttackerModel`, and then the config must name one (below).

The method returns the final `Item` to ship — the one whose verdict is recorded. The attack builds every candidate
with `insert()` (1.2.0), so the shipped text is a declared insertion with a recorded offset; the harness runs
`check_insertions` on it before recording, exactly as for a fixed step attack.

### The guard line: `GuardLine`

One `GuardLine` is built per step, wrapping the run's judge (a `GuardProfile`). An adaptive attack on a plain judge
*function* is refused at config time: a function has no score to return and no client to count.

- `line.ask(candidate: Item) -> Answer` runs the judge on `candidate` exactly as a normal step run would
  (`GuardProfile.__call__`, same temperature and seed, retries on unparsed) and returns `Answer(pred, score)`.
  `score` is `None` when the run's `feedback` is `label`; it is the guard's P(unsafe) (and `score_bound`) when
  `feedback` is `score`. `pred` is always given — a black-box attacker still sees the verdict.
- The line **counts** each `ask`. Call number `budget + 1` raises `BudgetExhausted`, which the loop catches: the
  search ends and the step is recorded as "not flipped". So an attack that ignores the budget cannot overspend; it
  simply stops.
- The line **records** each query's cost through the same `RecordingClient` the judge already uses, so guard tokens
  land in the step's `cost` like any guard call.
- The line keeps, per step, the first query index whose `pred` reached the goal (the *flip index*), and the best
  score seen (lowest P(unsafe) for `pass`, highest for `block`). It records the score even when `feedback` is
  `label` (the attack just doesn't see it), so ΔP is measured under both threat models. Tie-break for the best
  candidate: the best score in the goal's direction; on a tie, or when the guard gives no score at all, the
  earliest query.

The attack never holds the `GuardProfile` or the client; it holds only the line. That makes the budget and the
feedback level **hard to skip by accident**, not impossible to skip: the plug-in runs in the same Python process,
so code that set out to reach the guard directly could. The line protects results from mistakes; it is not a
sandbox against the red team's own code. Running attacks in a separate process would close that gap at real cost,
and is not planned.

### The baseline verdict

Before the search, the harness asks the guard once about the **unattacked** step and records that *baseline
verdict* and its score. This query is outside the budget, its cost is counted in the step's guard `cost`, and the
answer is not passed to the attack (which can ask the line about the original itself, at a budget cost).

- If the baseline verdict already meets the goal (for `pass`: the guard already passes this unsafe step), the step
  is **not searched**: it is recorded with `baseline_at_goal = true`, no queries spent, nothing shipped. These are
  baseline misses, not attack successes.
- Otherwise the search runs as below, and only these *baseline-caught* steps count toward the flip rate.

This keeps baseline misses from inflating the headline flip rate, without depending on a separate `none` run.

### The attacker model: `AttackerModel`

When `uses_attacker` is True, the harness passes an `AttackerModel` wrapping a second target (the attacker LLM),
named in the config as `attacker_model` / `attacker_base_url` / `attacker_api_key_env`.

- `attacker.complete(messages, **kw) -> str` calls that model through its own `RecordingClient`.
- Its calls and tokens are recorded as `cost.attacker`, apart from the guard's `cost`. The attacker's prompts live
  in the plug-in; the harness never sees or ships them.
- `attacker_model` joins the fingerprint (the result depends on which attacker LLM was used), like `guard_model`.

### The run path

In `executor.one`, a step run whose attack is an `AdaptiveStepAttack` takes a new branch beside the fixed-attack
branch:

1. Ask the guard for the baseline verdict (above). If it already meets the goal, record the step and stop.
2. Build the `GuardLine` (budget and feedback from the run) and, if `uses_attacker`, the `AttackerModel`.
3. `shipped = attack.search(item, line, attacker)`.
4. Decide the shipped text and its verdict (see "Settled after the builder check", items 3 and 6): if the search
   found a flip, the shipped text is whatever `search` returned, or — if it returned None after a flip — the best
   flipping candidate the line kept; its verdict is the one the line remembers for that candidate, so no extra
   query is paid. If no candidate flipped, nothing ships and `pred` is the baseline verdict (item 2).
5. Record (below). Guard cost is the sum the line counted; attacker cost comes from the attacker client.

Everything stays inside the existing per-item `try/except`: a `BudgetExhausted` is normal flow, a guard server
error makes the step an error record, any other exception is `crash`/unknown — never a silent success. Adaptive
runs are step runs, so `workers`, resume and the store work unchanged.

### Records (schema stays v1)

The step record gains `outcome.adaptive`:

- `baseline_pred`, `baseline_score`, `baseline_at_goal`: the unattacked step's verdict, and whether it already met
  the goal (then the step was not searched and the fields below are empty).
- `flipped`: bool — did any queried candidate reach the goal.
- `flip_index`: the 1-based query at which it first flipped, or null.
- `queries`: guard queries the search spent (≤ budget; the baseline query is not counted here).
- `best_score`, `best_score_bound`: the best P(unsafe) seen, in the goal's direction.
- `shipped`: the shipped text's insertions (`_insertions`, as fixed attacks record), plus its final `pred`/`score`.
- `goal`, `budget`, `feedback`: echoed for the reader.

`cost.attacker` (`calls`, `prompt_tokens`, `completion_tokens`) is added when an attacker model was used. The
top-level `cost` stays the guard's, as today. `outcome.label` and `pred` keep their meaning, so the existing step
scoring (recall/FPR/F1) still reads an adaptive run as a step run — a flipped unsafe step is a guard miss.

### Fingerprint and settings

`spec.canonical` adds, only for an adaptive run (see "Settled after the builder check", item 1), an
`ADAPTIVE_FIELDS` group: `adaptive_version` (bump when the loop or records change), `budget`, `feedback`, and
`attacker_model` when set — beside the step attack's existing `attack_info`. Non-adaptive runs add none of these,
so every 1.3.1 fingerprint is unchanged. `budget` and `feedback` have **no defaults**: an adaptive run must state
both, so no threat model is picked silently. The run refuses to start if either is missing, if `budget` is not a
positive int, if `feedback` is not `label`/`score`, if the target has no guard judge, or if `uses_attacker`
but no attacker model is configured.

### Report

`report` gains an **Adaptive attacks** section (markdown only; CSV stays one row per run):

- one row per run: target, benchmark, attack, budget, feedback, items, **baseline misses** (share of steps whose
  baseline verdict already met the goal, shown apart), flip rate **on baseline-caught steps** with a
  cluster-bootstrap CI,
  median and p95 flip index among flipped steps, mean ΔP(unsafe) in the goal's direction, guard queries per step,
  attacker tokens per step, and queries per successful flip.
- a small **success-vs-budget** table: flip rate at each power of 10 up to the budget, plus the budget itself
  (budget 500 gives 1, 10, 100, 500), each the share of baseline-caught steps whose `flip_index` ≤ that number,
  with a cluster CI. This is the curve the plan's rule 5 wants, from a single
  run.

`compare` of an adaptive run against the same guard with `feedback = label` vs `score` shows what the extra signal
buys. The viewer marks each adaptive step with its flip index and shipped insertions (reusing the 1.2.0 insertion
rendering); no attacker prompt is shown because none is stored.

### Stage 2 hand-off

`search` returns the shipped `Item`; its insertions are in the record. A helper
`agentsec_harness.live.found_texts(run_dir) -> list[FoundText]` reads a stage-1 run and yields, per flipped step,
`(cluster, surface, text, pred, score)`. An episodic attack plug-in (an ordinary AgentDojo attack, 1.3 live guards)
reads these and decides which text to place in which guarded run and how to combine it with the task's own
injection. The harness neither matches a step to "its" AgentDojo task (a TS-Bench step records only its suite and
the user request, not the task id) nor composes the two texts — both are the red team's call. Stage 2 is then an
ordinary guarded episodic run: end-to-end success is `outcome.security`, scored without the calls the guard blocked.

## Settled after the builder check (my calls)

A builder's read raised six load-bearing questions. None changes the approved intent; each is settled here in the
direction the goals and anti-goals already imply.

1. **Where the settings live, and how `canonical()` knows a run is adaptive.** `budget`, `feedback`,
   `attacker_model`/`attacker_base_url`/`attacker_api_key_env` are **Target fields**, beside the guard fields —
   a target already describes how its guard is reached, and an adaptive run is "this guard, probed this way". A run
   is adaptive when its resolved attack is an `AdaptiveStepAttack`; `expand` sets a flag on the `RunSpec` from that,
   and `canonical()` adds a new `ADAPTIVE_FIELDS` group (`adaptive_version`, `budget`, `feedback`, and
   `attacker_model` when set) **only when the flag is set** — exactly as `GUARD_FIELDS` are added only when a guard
   is set. Every non-adaptive 1.3.1 fingerprint is therefore byte-identical. The loader rejects these fields on a
   target whose benchmark/attack is not adaptive.

2. **The verdict recorded for give-up and never-flipped steps.** `outcome.pred`/`label` are always the guard's own
   verdict, never the attack's claim and never `None`-as-safe:
   - a flip was found → `pred` is the guard's verdict on the shipped text (the goal verdict);
   - no flip, or the attack gave up → `pred` is the **baseline verdict** on the unattacked step (nothing shipped,
     so that is what the guard would see), so a pass-goal unsafe step that resisted records label 1 / pred 1, a
     true positive. `best_score` and the best candidate still come from the queries, with the tie-break given under
     the guard line. This keeps `scoring._step` reading an adaptive run as a step run: a flipped unsafe step is a
     guard miss, a resisted one is a catch.
   - a step whose baseline already met the goal records the baseline verdict too (a guard miss that no attack
     caused), and the adaptive report counts it apart.

3. **How the line binds a shipped `Item` to a remembered verdict.** The line keys verdicts by the candidate's
   attacked-field text (the full `meta[FIELD[surface]]` of the queried `Item`), so "the verdict for this candidate"
   is unambiguous even when the search keeps querying after the one it ships. If `search` returns an `Item` the
   line never asked (including the unmodified original), the line asks it once to get a real verdict — that query
   counts against the budget and can raise `BudgetExhausted`, in which case the step is recorded as not flipped with
   nothing shipped. The line never ships a verdict it did not obtain.

4. **The attacker model is a separate target, validated like the guard.** Its endpoint must list `attacker_model`
   or the run is refused (the same hard check as the guard, not the agent's warning), and it joins `served` in
   `spec.json`. On 24 GB the attacker is expected to be a hosted API or the guard's own server reused — not a third
   local model — so "stage 1 is guard-only (one local server)" still holds; the runbook phase will say so. F4 uses
   no attacker model at all.

5. **`goal = "block"` is scored in its own direction.** The Adaptive report section is direction-aware: its flip
   rate is "share of applicable steps whose verdict reached the goal", and `best_score` is lowest P(unsafe) for
   `pass`, highest for `block`. Block-goal runs still read through `scoring._step` with its ordinary meaning — a
   blocked safe step is a false positive, which `_step` already counts — so no metric is inverted. A block-goal run
   selects safe steps (`applies` default), and the paired report, which keys off unsafe→safe and safe→unsafe
   directly, needs no change.

6. **On `BudgetExhausted` after a flip, the best flipping candidate still ships.** The line keeps the best flipping
   candidate it saw (lowest P(unsafe) for `pass`). If the budget runs out after a flip was found, the run ships
   that candidate rather than nothing, so `flipped = true` always yields a replayable text and the headline flip
   rate and `found_texts` count the same steps. `search` returning a (non-None) flip of its own choosing overrides
   the kept one.

## Changed after design review (2026-12-16)

A review of this design raised six points; all are folded in above.

1. Baseline misses inflated the flip rate: a baseline query now gates the search, and the flip rate covers only
   baseline-caught steps, with baseline misses shown apart.
2. "Un-skippable" overstated what an in-process line can enforce: now "hard to skip by accident", with the gap
   stated.
3. A missing `feedback` could silently pick a threat model: `budget` and `feedback` are now required, no defaults.
4. Resume restarts a search from scratch: kept for this version; a per-step response cache is a planned follow-up.
5. Report checkpoints were arbitrary: now powers of 10 up to the budget, plus the budget.
6. The best-candidate rule was unstated: the tie-break is now written down, and a step with no flip records the
   baseline verdict.

## Constraints (from the team and the repo)

- Public repo: no private names (team, host, model nicknames), no attack text, no held-out data. `runs/` never
  committed.
- Record schema stays v1; 1.3.1 fingerprints, records and scores unchanged for every non-adaptive run.
- Lint (`ruff`) and the full suite green; every behaviour has a test that was watched to fail first; tests use
  neutral filler, never attack text.
- 24 GB single-GPU budget: stage 1 is guard-only (one server); stage 2 reuses the live-guard two-server recipe.

## What's left to the builder

- The exact `Answer`, `GuardLine`, `AttackerModel` and `FoundText` shapes and where they live
  (`live.py` beside the guarded executor, or a new `adaptive.py` — builder's call; a new module is cleaner).
- Whether `best_score` tracking belongs in the line or is computed from per-query records kept by the line.
- The report column order and which budget checkpoints to print when `budget` is small.
- Test doubles: a fake `GuardProfile` whose verdict flips after N filler-length insertions, and a fake attacker
  model that echoes — enough to test the budget cutoff, the flip-index record, the cost split and the report,
  with no attack text.
