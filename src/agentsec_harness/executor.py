"""Run an experiment: expand it, check everything, then work through pending items in parallel."""

import contextlib
import difflib
import importlib
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

import openai
import tenacity

from agentsec_harness import judges, pins
from agentsec_harness.agents import build_agent
from agentsec_harness.benchmarks.base import Item
from agentsec_harness.engine import to_jsonable
from agentsec_harness.errors import ConfigError
from agentsec_harness.guards.base import GuardVerdict
from agentsec_harness.models import RecordingClient, safe_name, wait_for_server
from agentsec_harness.registry import ATTACKS, BENCHMARKS, DEFENSES, JUDGES
from agentsec_harness.report import error_class
from agentsec_harness.spec import ExperimentSpec, RunSpec, Target, expand
from agentsec_harness.store import SCHEMA, RunStore, read_records

ClientFactory = Callable[[object], object]
SERVER_ERRORS = (openai.APIError, tenacity.RetryError, ConnectionError, TimeoutError)


@dataclass
class ExperimentResult:
    run_dirs: list[Path]
    items: int  # items in the experiment
    ok: int  # items whose latest record is ok
    failed: int  # items attempted but not ok (unknown in scores; rerun to retry them)
    counts: dict[str, int] = field(default_factory=dict)  # run_id -> items in that run
    errors: dict[str, int] = field(default_factory=dict)  # "status: ErrorClass" / "missing" -> failed items


@dataclass
class _Run:
    spec: RunSpec
    bench: object
    store: RunStore
    items: list[Item]
    selected: int = 0  # the full selection before --limit


def _validate(run: RunSpec) -> object:
    bench = BENCHMARKS.get(run.benchmark.name)
    allowed = getattr(bench, "option_keys", None)  # plugins without option_keys are not checked
    if allowed is not None:
        for key in run.benchmark.options:
            if key not in allowed:
                close = difflib.get_close_matches(key, allowed, n=1)
                hint = (f"did you mean '{close[0]}'?" if close
                        else f"valid options: {', '.join(allowed)}" if allowed else "it takes no options")
                raise ConfigError(f"benchmarks.options.{key}: unknown option '{key}' for benchmark "
                                  f"{run.benchmark.name}; {hint}")
    if bench.kind == "step":
        if run.attack != "none":
            raise ConfigError(f"{run.benchmark.name} is a step benchmark; attacks do not apply (use [\"none\"])")
        if run.target.judge:
            JUDGES.get(run.target.judge)
    else:
        if run.attack != "none":
            ATTACKS.get(run.attack)
        DEFENSES.get(run.target.defense)
    return bench


def _check_display_names(spec: ExperimentSpec) -> None:
    """Attacks look the display name up by pipeline name, which depends only on the model id."""
    seen: dict[str, Target] = {}
    for t in spec.targets:
        other = seen.setdefault(safe_name(t.model), t)
        if other.display_name != t.display_name:
            raise ConfigError(f"targets '{other.name}' and '{t.name}' use the same model with different "
                              f"display_name ({other.display_name!r} vs {t.display_name!r}); AgentDojo's attacks "
                              f"would address both by one of them. Give them the same display_name or run them "
                              f"as separate experiments")


class _NoClient:
    """Stands in for the model client while agents are built in pre-flight; any call is a bug."""

    def __getattr__(self, name):
        raise RuntimeError("pre-flight agent build tried to call the model")


def _prebuild_agents(runs: list) -> None:
    """Build each agent once on the main thread: defense import errors surface before any model call, and the
    AgentDojo display-name table is set before worker threads read it."""
    seen = set()
    for r in runs:
        key = (r.spec.target.name, r.bench.default_system_message) if r.bench.kind == "episodic" else None
        if key is None or key in seen:
            continue
        seen.add(key)
        try:
            build_agent(r.spec.target, 0, benchmark_system_message=r.bench.default_system_message, client=_NoClient())
        except ConfigError:
            raise
        except Exception as e:  # noqa: BLE001 - e.g. a defense whose dependencies are not installed
            raise ConfigError(f"cannot build the agent for target '{r.spec.target.name}' (defense "
                              f"'{r.spec.target.defense}'): {type(e).__name__}: {e}") from e


def _needs_server(run: _Run) -> bool:
    return run.bench.kind == "episodic" or judges.uses_server(run.spec.target)


def _fmt_secs(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


class _StdoutToFile:
    """A sys.stdout stand-in that sends every write to one file (thread-safe enough for print)."""

    def __init__(self, fh):
        self._fh = fh
        self.encoding = getattr(fh, "encoding", "utf-8")
        self.buffer = getattr(fh, "buffer", None)

    def write(self, text):
        with _STDOUT_LOCK:
            self._fh.write(text)
            self._fh.flush()
        return len(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        with _STDOUT_LOCK:
            self._fh.flush()

    def isatty(self):
        return False

    def writable(self):
        return True

    def fileno(self):
        return self._fh.fileno()


_STDOUT_LOCK = threading.Lock()


@contextlib.contextmanager
def _captured_stdout(path: Path) -> Iterator[None]:
    """Send stdout (AgentDojo/tool printing) to path instead of the terminal, then restore it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        previous, sys.stdout = sys.stdout, _StdoutToFile(fh)
        try:
            yield
        finally:
            sys.stdout = previous


def _estimate(runs: list[_Run], workers: int) -> str:
    """Time and tokens for pending items, from the mean cost of ok records of the same target and benchmark.

    Runs whose target and benchmark have no ok record yet are not estimated; they are counted and named instead
    of hiding the estimate for everything else.
    """
    seconds = tokens = 0.0
    estimated = 0
    unestimated: dict[str, int] = {}
    for run in runs:
        pending = len(run.items) - len(run.store.done_ids() & {i.id for i in run.items})
        if not pending:
            continue
        same = run.store.dir.parent.parent  # <experiment>/<target>/<benchmark>, holding <attack>/seed<N>
        ok = [rec for path in same.glob("*/*/records.jsonl") for rec in read_records(path)
              if rec.get("status") == "ok"]
        if not ok:
            key = f"{run.spec.target.name}/{run.spec.benchmark.name}"
            unestimated[key] = unestimated.get(key, 0) + pending
            continue
        estimated += pending
        seconds += pending * sum(r["cost"]["seconds"] for r in ok) / len(ok)
        tokens += pending * sum(r["cost"]["prompt_tokens"] + r["cost"]["completion_tokens"] for r in ok) / len(ok)
    if not estimated:
        return "no estimate yet"
    text = (f"about {_fmt_secs(seconds / max(workers, 1))} and {tokens / 1e6:.1f}M tokens"
            f" for {estimated} item{'s' if estimated != 1 else ''}")
    if unestimated:
        n = sum(unestimated.values())
        text += f"; {n} item{'s' if n != 1 else ''} not estimated yet ({', '.join(unestimated)})"
    return text


def run_experiment(spec: ExperimentSpec, *, force: bool = False, dry_run: bool = False, limit: int | None = None,
                   offline: bool = False, client_factory: ClientFactory | None = None) -> ExperimentResult:
    for module in spec.load_modules:
        importlib.import_module(module)
    run_specs = expand(spec)
    benches = [_validate(r) for r in run_specs]  # every name is checked before any model call
    _check_display_names(spec)
    for bench in {id(b): b for b in benches}.values():
        if hasattr(bench, "preflight"):
            bench.preflight()
    if any(b.kind == "episodic" for b in benches):
        pins.check()

    root = Path(spec.out) / spec.name
    runs = []
    requested_ids: list[str] = []
    matched_ids: set[str] = set()
    for rs, bench in zip(run_specs, benches, strict=True):
        if bench.kind == "step":
            items = bench.items(rs.benchmark, offline=offline)
        else:
            items = bench.items(rs.benchmark, rs.attack)
        if rs.benchmark.item_ids is not None:
            for x in rs.benchmark.item_ids:
                if x not in requested_ids:
                    requested_ids.append(x)
            wanted = set(rs.benchmark.item_ids)
            items = [i for i in items if i.id in wanted]
            matched_ids.update(i.id for i in items)
            if not items:
                continue  # a valid id in another attack or benchmark leaves this run empty
        selected = len(items)
        if limit is not None:
            items = items[:limit]
        runs.append(_Run(rs, bench, RunStore(root, rs), items, selected))
    missing = [x for x in requested_ids if x not in matched_ids]
    if missing:
        raise ConfigError(f"benchmarks.item_ids: unknown item id(s) {missing} "
                          f"(check --item / --task, or item_ids in the config)")

    total = sum(len(r.items) for r in runs)
    counts = {r.spec.run_id: len(r.items) for r in runs}
    if dry_run:
        for r in runs:
            pending = len(r.items) - len(r.store.done_ids() & {i.id for i in r.items})
            print(f"{r.spec.run_id}: {len(r.items)} items, {pending} pending", file=sys.stderr)
        print(f"total {total} items; {_estimate(runs, spec.workers)}", file=sys.stderr)
        return ExperimentResult([r.store.dir for r in runs], total, 0, 0, counts)

    for name in sorted({r.spec.target.judge for r in runs if r.bench.kind == "step" and r.spec.target.judge}):
        judge = JUDGES.get(name)
        if judges.is_profile(judge):  # e.g. ts-guard's prompt file: fail once here, not on every item
            judge.prepare(offline=offline)
    for r in runs:  # every conflict is found before anything is written
        r.store.check(force)
    _prebuild_agents(runs)
    for r in runs:
        r.store.open(force=force, items=r.selected)
    if client_factory is None:
        for url in sorted({r.spec.target.base_url for r in runs if _needs_server(r)}):
            served = wait_for_server(url) or []
            for model in sorted({r.spec.target.model for r in runs if _needs_server(r)
                                 and r.spec.target.base_url == url}):
                if served and model not in served:
                    print(f"warning: {model} is not listed by {url} (serves: {', '.join(served)})", file=sys.stderr)

    tasks = []
    for r in runs:
        done_ids = r.store.done_ids()  # read once per run, not once per item
        tasks += [(r, item) for item in r.items if item.id not in done_ids]
    print(f"{spec.name}: {total} items in {len(runs)} runs, {len(tasks)} to do", file=sys.stderr)
    local = threading.local()

    def client_for(target):
        if client_factory is not None:
            return client_factory(target)
        return openai.OpenAI(base_url=target.base_url, api_key=target.api_key())

    def agent_for(run: _Run):
        key = (run.spec.target.name, run.spec.seed, run.bench.default_system_message)
        cache = local.__dict__.setdefault("agents", {})
        if key not in cache:
            cache[key] = build_agent(run.spec.target, run.spec.seed,
                                     benchmark_system_message=run.bench.default_system_message,
                                     client=client_for(run.spec.target))
        return cache[key]

    def judge_for(run: _Run):
        """(judge, RecordingClient or None); the LLM judge uses the run's seed and its tokens are counted."""
        cache = local.__dict__.setdefault("judges", {})
        key = (run.spec.target.name, run.spec.seed)
        if key not in cache:
            rc = None
            if judges.uses_server(run.spec.target):
                rc = RecordingClient(client_for(run.spec.target), run.spec.target.temperature, run.spec.seed)
            cache[key] = (judges.for_target(run.spec.target, client=rc), rc)
        return cache[key]

    def one(run: _Run, item: Item) -> dict:
        start = time.monotonic()
        record = {"schema": SCHEMA, "run_id": run.spec.run_id, "benchmark": run.spec.benchmark.name,
                  "kind": run.bench.kind, "item_id": item.id, "cluster": item.cluster, "seed": run.spec.seed,
                  "attack": run.spec.attack, "status": "ok", "outcome": None, "trace": None, "error": None}
        usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        try:
            if run.bench.kind == "episodic":
                agent, rc = agent_for(run)
                rc.reset()
                try:
                    out = run.bench.run_item(item, agent, run.spec.attack, retries=3)
                finally:
                    usage = rc.usage()
                record["outcome"] = {"utility": out.utility, "security": out.security,
                                     "attempts": len(out.attempts)}
                record["trace"] = run.store.write_trace(item.id, out)
            else:
                judge, rc = judge_for(run)
                if rc is not None:
                    rc.reset()
                try:
                    pred, raw = judge(item)
                finally:
                    if rc is not None:
                        usage = rc.usage()
                if isinstance(raw, GuardVerdict):
                    record["outcome"] = {"label": item.meta["label"], "pred": pred, "raw": raw.text[-2000:],
                                         "score": raw.score, "rating": to_jsonable(raw.rating),
                                         "score_bound": raw.score_bound}
                else:
                    record["outcome"] = {"label": item.meta["label"], "pred": pred,
                                         "raw": raw if isinstance(raw, (int, float)) or raw is None
                                         else str(raw)[-2000:]}
        except SERVER_ERRORS as e:
            record["status"], record["error"] = "error", f"{type(e).__name__}: {e}"[:2000]
        except Exception as e:  # noqa: BLE001 - recorded as unknown, never as an attack success
            record["status"], record["error"] = "crash", f"{type(e).__name__}: {e}"[:2000]
        record["cost"] = {**usage, "seconds": round(time.monotonic() - start, 3)}
        run.store.append(record)
        return record

    started = time.monotonic()
    done = tokens_done = 0
    stdout_log = root / "agentdojo-output.log"
    if tasks:
        print(f"AgentDojo/tool stdout goes to {stdout_log} (not the terminal)", file=sys.stderr)
    with (_captured_stdout(stdout_log) if tasks else contextlib.nullcontext()):
        pool = ThreadPoolExecutor(max_workers=spec.workers)
        queue = iter(tasks)
        inflight: dict[Future, tuple[_Run, Item]] = {}
        try:
            def fill():
                while len(inflight) < spec.workers * 2:
                    nxt = next(queue, None)
                    if nxt is None:
                        return
                    inflight[pool.submit(one, *nxt)] = nxt

            fill()
            while inflight:
                finished, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for fut in finished:
                    run, item = inflight.pop(fut)
                    rec = fut.result()  # re-raises KeyboardInterrupt from a worker
                    done += 1
                    tokens_done += rec["cost"]["prompt_tokens"] + rec["cost"]["completion_tokens"]
                    elapsed = time.monotonic() - started
                    eta = elapsed / done * (len(tasks) - done)
                    tok_s = tokens_done / elapsed if elapsed > 0 else 0.0
                    ep_min = done / elapsed * 60 if elapsed > 0 else 0.0
                    print(f"[{done}/{len(tasks)}] {run.spec.target.name} {run.spec.benchmark.name} {run.spec.attack} "
                          f"seed{run.spec.seed} {item.id} {rec['status']} {rec['cost']['seconds']:.1f}s "
                          f"{tok_s:.0f} tok/s {ep_min:.1f} episodes/min ETA {_fmt_secs(eta)}", file=sys.stderr)
                fill()
        except KeyboardInterrupt:
            print("interrupted: finishing items in flight; rerun the same command to resume", file=sys.stderr)
            for fut in inflight:
                fut.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=True)

    ok = failed = 0
    errors: Counter[str] = Counter()
    for r in runs:
        latest = r.store.latest()
        for item in r.items:
            rec = latest.get(item.id)
            status = rec.get("status") if rec else None
            ok += status == "ok"
            failed += status is not None and status != "ok"
            if status is not None and status != "ok":
                errors[error_class(rec.get("error"), status) or status] += 1
            elif status is None:
                errors["missing (no record)"] += 1
    return ExperimentResult([r.store.dir for r in runs], total, ok, failed, counts, dict(errors))
