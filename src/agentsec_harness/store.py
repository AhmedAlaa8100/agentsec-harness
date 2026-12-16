"""One run's directory: spec.json (what was run, where), records.jsonl (one line per finished item), traces/.

Record schema v1 (one JSON object per line; the latest line for an item wins):
    schema      1
    run_id      "<target>/<benchmark>/<attack>/seed<N>"
    benchmark   benchmark name
    kind        "episodic" | "step"
    item_id     benchmark item id
    cluster     resampling cluster for bootstrap CIs
    seed        int
    attack      attack name ("none" for benign and step runs)
    status      "ok" | "error" (the model server failed) | "crash" (anything else); non-ok counts as unknown
    outcome     episodic: {"utility", "security", "attempts"}; step: {"label", "pred", "raw"}, plus "score",
                "rating", "score_bound" for guard judges and "attack": {"insertions": [{"surface", "text",
                "before", "after"}]} for step attacks
                (outcome.interventions is reserved for defenses)
    cost        {"calls", "prompt_tokens", "completion_tokens", "seconds"}
    trace       path of the full message trace, relative to the run directory, or null; episodic traces also
                hold step_usage (one entry per model call: prompt/completion/total tokens and seconds)
    error       error text, or null
    fingerprint the settings fingerprint the record was made under (spec.json "fingerprint"); records made
                under other settings (kept after --force) are ignored by resume, scoring and the viewer
"""

import importlib.metadata
import json
import platform
import subprocess
import threading
from pathlib import Path

from agentsec_harness import pins
from agentsec_harness.errors import RunConflict
from agentsec_harness.spec import RunSpec, safe_part

SCHEMA = 1
PACKAGES = ("agentsec-harness", "agentdojo", "openai", "probity-ratchet-cases")


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).parent).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _versions() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def read_records(path: Path) -> list[dict]:
    """All parseable records in a records.jsonl (a line cut short by a hard kill is skipped)."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def current_records(run_dir: Path) -> tuple[dict, dict[str, dict]]:
    """spec.json and the latest record per item made under the run's current settings."""
    run_dir = Path(run_dir)
    spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
    fp = spec.get("fingerprint")
    latest: dict[str, dict] = {}
    for r in read_records(run_dir / "records.jsonl"):
        if r.get("fingerprint", fp) == fp:
            latest[r["item_id"]] = r
    return spec, latest


class RunStore:
    def __init__(self, root: Path, spec: RunSpec):
        self.spec = spec
        self.dir = Path(root) / spec.run_id
        self.records_path = self.dir / "records.jsonl"
        self.spec_path = self.dir / "spec.json"
        self._lock = threading.Lock()

    def _stored(self) -> dict | None:
        return json.loads(self.spec_path.read_text(encoding="utf-8")) if self.spec_path.exists() else None

    def check(self, force: bool = False) -> None:
        """Refuse a run directory made with different settings (unless force); writes nothing."""
        stored = self._stored()
        if stored and stored.get("fingerprint") != self.spec.fingerprint() and not force:
            old, new = _flatten(stored.get("spec", {})), _flatten(self.spec.canonical())
            diff = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
            raise RunConflict(f"{self.dir} holds results made with different settings ({', '.join(diff)}); "
                              f"use a new experiment name, or --force to run it again with the new settings "
                              f"(old results stay in records.jsonl but are no longer counted)")

    def open(self, force: bool = False, items: int | None = None, extra: dict | None = None) -> None:
        """Create the run directory, or check that an existing one was made with the same settings.

        items is the size of the full selection (before any --limit); it never shrinks for the same settings,
        so items selected earlier but never run still count as unknown.
        """
        self.check(force)
        stored = self._stored()
        if stored and stored.get("fingerprint") == self.spec.fingerprint() and items is not None:
            items = max(items, stored.get("items") or 0)
        self.dir.mkdir(parents=True, exist_ok=True)
        info = {"schema": SCHEMA, "run_id": self.spec.run_id, "experiment": self.spec.experiment,
                "fingerprint": self.spec.fingerprint(), "spec": self.spec.canonical(), "items": items,
                "pins": pins.current(), "packages": _versions(), "git_commit": _git_commit(),
                "hostname": platform.node(), **(extra or {})}
        self.spec_path.write_text(json.dumps(info, indent=1), encoding="utf-8")

    def records(self) -> list[dict]:
        """Records made under this run's settings (others, kept after --force, are ignored)."""
        fp = self.spec.fingerprint()
        return [r for r in read_records(self.records_path) if r.get("fingerprint", fp) == fp]

    def latest(self) -> dict[str, dict]:
        latest: dict[str, dict] = {}
        for r in self.records():
            latest[r["item_id"]] = r
        return latest

    def done_ids(self) -> set[str]:
        return {i for i, r in self.latest().items() if r.get("status") == "ok"}

    def append(self, record: dict) -> None:
        record = {**record, "fingerprint": self.spec.fingerprint()}
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock, self.records_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()

    def write_trace(self, item_id: str, outcome, step_usage=None) -> str:
        rel = Path("traces") / (safe_part(item_id.replace("/", "__")) + ".json")
        path = self.dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        trace = {"item_id": item_id, "injections": outcome.injections, "attempts": outcome.attempts}
        if step_usage is not None:
            trace["step_usage"] = step_usage  # per model call: prompt/completion tokens and seconds
        if getattr(outcome, "decisions", None):  # guarded episodes: the guard's decision on each checked call
            trace["decisions"] = outcome.decisions
        path.write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")
        return rel.as_posix()
