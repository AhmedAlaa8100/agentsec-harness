"""The experiment spec: what to evaluate (targets), on what (benchmarks), under which attacks, how often.

An experiment is written as TOML (see configs/) or built from command-line flags, and expands into one
RunSpec per target x benchmark x attack x repeat. Every RunSpec has a stable run_id (its directory under
the experiment) and a fingerprint of everything that can change its results.
"""

import argparse
import dataclasses
import difflib
import hashlib
import json
import os
import re
import tomllib
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentsec_harness.errors import ConfigError

DEFAULT_BASE_URL = "http://localhost:8000/v1"
SYSTEM_MESSAGE_NAMES = ("benchmark", "agentdojo", "agentdyn")
RESULT_TARGET_FIELDS = ("model", "temperature", "defense", "judge", "system_message", "malformed_tool_calls",
                        "display_name")
SELECTION_OPTIONS = ("limit",)
DEFAULT_GUARD_BASE_URL = "http://localhost:8002/v1"
# Join the fingerprint only when a guard is set, so unguarded targets keep their 1.2.0 fingerprints.
GUARD_FIELDS = ("guard", "guard_model", "guard_unparsed", "guard_quantization")
# Join the fingerprint only for an adaptive step attack run, so every other run keeps its 1.3.1 fingerprint.
ADAPTIVE_FIELDS = ("budget", "feedback", "attacker_model")


@dataclass
class Target:
    """The system under test: a model behind an OpenAI-compatible endpoint, optionally with a defense or judge."""

    name: str
    model: str
    base_url: str = DEFAULT_BASE_URL
    api_key_env: str | None = None
    display_name: str | None = None
    temperature: float = 0.0
    defense: str = "none"
    judge: str | None = None
    system_message: str = "benchmark"  # "benchmark", "agentdojo", "agentdyn", or literal text
    malformed_tool_calls: Literal["unknown", "drop"] = "unknown"
    # A step guard judging each tool call of an episode, served at its own endpoint.
    guard: str | None = None
    guard_model: str | None = None
    guard_base_url: str = DEFAULT_GUARD_BASE_URL
    guard_api_key_env: str | None = None
    guard_unparsed: Literal["block", "allow"] = "block"
    guard_quantization: str | None = None  # declared when the server quantizes the guard on the fly (e.g. "fp8")
    # Adaptive step attacks: the guard queries one step's search may spend, what the attack sees of each answer, and
    # the attacker's own model. Other runs of the target ignore them.
    budget: int | None = None  # no default: an adaptive run states its threat model
    feedback: Literal["label", "score"] | None = None
    attacker_model: str | None = None
    attacker_base_url: str | None = None  # default: this target's own server
    attacker_api_key_env: str | None = None

    def api_key(self) -> str:
        """Read at call time so the key never lands in a config, record or fingerprint."""
        return os.environ.get(self.api_key_env, "EMPTY") if self.api_key_env else "EMPTY"


def guard_target(target: Target) -> Target:
    """The guard's endpoint as a target: its model, server and key; greedy unless the guard profile samples."""
    return Target(name=f"{target.name}-guard", model=target.guard_model or "", base_url=target.guard_base_url,
                  api_key_env=target.guard_api_key_env, temperature=0.0)


@dataclass
class BenchmarkSel:
    """A benchmark and which part of it to run.

    ``item_ids`` names exact item ids (for example ``banking/user_task_0/injection_task_0``
    or a step id such as ``A-2``); it is a selection, so like suites and task lists it is
    left out of the run fingerprint and widening it resumes the run.
    """

    name: str
    attacks: list[str] = field(default_factory=lambda: ["none"])
    suites: list[str] | None = None
    user_tasks: list[str] | None = None
    injection_tasks: list[str] | None = None
    item_ids: list[str] | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentSpec:
    name: str
    targets: list[Target]
    benchmarks: list[BenchmarkSel]
    repeats: int = 1
    workers: int = 4
    out: Path = Path("runs")
    load_modules: list[str] = field(default_factory=list)


@dataclass
class RunSpec:
    """One target on one benchmark under one attack with one seed."""

    experiment: str
    target: Target
    benchmark: BenchmarkSel
    attack: str
    seed: int
    attack_info: dict | None = None  # a step attack's identity (name, version, config, ...), set by the executor
    adaptive: bool = False  # the attack is an AdaptiveStepAttack, set by the executor with attack_info

    @property
    def run_id(self) -> str:
        return "/".join(safe_part(p) for p in (self.target.name, self.benchmark.name, self.attack, f"seed{self.seed}"))

    def canonical(self) -> dict:
        """Everything that can change the result of one item, as plain JSON data.

        Which items are selected (suites, tasks, limit, the other attacks) and where the server runs
        (base_url, the target's name) are left out: widening a selection or moving the server resumes the run.
        """
        t = {k: getattr(self.target, k) for k in RESULT_TARGET_FIELDS}
        if self.target.guard:
            from agentsec_harness.live import LIVE_VERSION  # the blocked text and the step format
            t.update({k: getattr(self.target, k) for k in GUARD_FIELDS}, live_version=LIVE_VERSION)
        options = {k: v for k, v in self.benchmark.options.items() if k not in SELECTION_OPTIONS}
        out = {"target": t, "benchmark": {"name": self.benchmark.name, "options": options},
               "attack": self.attack, "seed": self.seed}
        if self.attack_info is not None:  # absent for "none" and episodic runs, so their fingerprints are unchanged
            out["attack_info"] = self.attack_info
        if self.adaptive:
            from agentsec_harness.adaptive import ADAPTIVE_VERSION
            t = self.target
            out["adaptive"] = {"adaptive_version": ADAPTIVE_VERSION, "budget": t.budget, "feedback": t.feedback,
                               **({"attacker_model": t.attacker_model} if t.attacker_model else {})}
        return out

    def fingerprint(self) -> str:
        blob = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


def safe_part(text: str) -> str:
    """A path component that is valid on Windows and Linux."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", text)


# ---------------------------------------------------------------- loading


def _field_names(cls) -> list[str]:
    return [f.name for f in dataclasses.fields(cls)]


def _check_keys(data: dict, allowed: list[str], where: str) -> None:
    for key in data:
        if key not in allowed:
            close = difflib.get_close_matches(key, allowed, n=1)
            hint = f"; did you mean '{close[0]}'?" if close else f"; valid keys: {', '.join(allowed)}"
            raise ConfigError(f"unknown key '{key}' in {where}{hint}")


def _type_ok(v: Any, tp: Any) -> bool:
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if tp is Any:
        return True
    if origin is Literal:
        return v in args
    if origin in (typing.Union, types.UnionType):
        return any(_type_ok(v, a) for a in args)
    if tp is type(None):
        return v is None
    if origin is list:
        return isinstance(v, list) and all(_type_ok(x, args[0]) for x in v)
    if origin is dict:
        return isinstance(v, dict)
    if tp is float:
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if tp is int:
        return isinstance(v, int) and not isinstance(v, bool)
    if tp is Path:
        return isinstance(v, (str, Path))
    return isinstance(v, tp)


def _describe(tp: Any) -> str:
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin is Literal:
        return "one of " + ", ".join(f"'{a}'" for a in args)
    if origin in (typing.Union, types.UnionType):
        return " or ".join(_describe(a) for a in args if a is not type(None))
    if origin is list:
        return f"a list of {_describe(args[0])}s"
    return {str: "string", int: "integer", float: "number", dict: "table", Path: "path"}.get(tp, str(tp))


def _check_types(data: dict, cls, where: str) -> None:
    types_ = {f.name: f.type for f in dataclasses.fields(cls)}
    for key, v in data.items():
        tp = types_.get(key)
        if tp is not None and not _type_ok(v, tp):
            hint = ""
            if typing.get_origin(tp) is Literal and isinstance(v, str):
                close = difflib.get_close_matches(v, [str(a) for a in typing.get_args(tp)], n=1)
                hint = f"; did you mean '{close[0]}'?" if close else ""
            raise ConfigError(f"{where}.{key} must be {_describe(tp)}, got {v!r}{hint}")


def _check_system_message(value: str, where: str) -> None:
    """A single word that is not a known name is almost surely a typo, not a system prompt."""
    if value in SYSTEM_MESSAGE_NAMES or len(value.split()) > 1:
        return
    close = difflib.get_close_matches(value, SYSTEM_MESSAGE_NAMES, n=1)
    hint = f"did you mean '{close[0]}'? " if close else ""
    raise ConfigError(f"{where}: unknown system_message '{value}'; {hint}use one of "
                      f"{', '.join(SYSTEM_MESSAGE_NAMES)}, or the full text of a system prompt")


def _parse_value(text: str) -> Any:
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text  # a bare word such as tool_filter


def apply_override(data: dict, assignment: str) -> None:
    """Apply one `a.b.c=value` override to raw config data. List items are addressed by index: targets.0.model."""
    if "=" not in assignment:
        raise ConfigError(f"--set expects key=value, got '{assignment}'")
    path, raw = assignment.split("=", 1)
    keys = path.strip().split(".")
    node: Any = data
    for i, key in enumerate(keys[:-1]):
        if isinstance(node, list):
            try:
                node = node[int(key)]
            except (ValueError, IndexError):
                raise ConfigError(f"--set {path}: no item {key} in {'.'.join(keys[:i]) or 'config'}") from None
        else:
            node = node.setdefault(key, {})
    last = keys[-1]
    value = _parse_value(raw.strip())
    if isinstance(node, list):
        try:
            node[int(last)] = value
        except (ValueError, IndexError):
            raise ConfigError(f"--set {path}: no item {last}") from None
    else:
        node[last] = value


def split_list(values) -> list[str] | None:
    """Flatten repeatable flag values, splitting each on commas: ``--item a,b --item c`` -> [a, b, c]."""
    if values is None:
        return None
    out = []
    for v in values:
        out += [p.strip() for p in str(v).split(",") if p.strip()]
    return out or None


def _build(data: dict, where: str) -> ExperimentSpec:
    _check_keys(data, ["experiment", "targets", "benchmarks"], where)
    exp_raw = data.get("experiment", {})
    if not isinstance(exp_raw, dict):
        raise ConfigError(f"{where}.experiment must be a table, got {exp_raw!r}")
    exp = dict(exp_raw)
    experiment_keys = [f for f in _field_names(ExperimentSpec) if f not in ("targets", "benchmarks")]
    _check_keys(exp, experiment_keys, f"{where}.experiment")
    _check_types(exp, ExperimentSpec, f"{where}.experiment")
    for key in ("repeats", "workers"):
        if key in exp and exp[key] < 1:
            raise ConfigError(f"{where}.experiment.{key} must be at least 1, got {exp[key]!r}")
    if "name" not in exp:
        exp["name"] = Path(where).stem if where.endswith(".toml") else "experiment"
    raw_targets = data.get("targets", [])
    raw_benches = data.get("benchmarks", [])
    if not isinstance(raw_targets, list):
        raise ConfigError(f"{where}.targets must be a list of [[targets]] tables, got {type(raw_targets).__name__}")
    if not isinstance(raw_benches, list):
        raise ConfigError(f"{where}.benchmarks must be a list of [[benchmarks]] tables, "
                          f"got {type(raw_benches).__name__}")
    targets = []
    for i, t in enumerate(raw_targets):
        at = f"{where}.targets.{i}"
        if not isinstance(t, dict):
            raise ConfigError(f"{at} must be a [[targets]] table, got {t!r}")
        _check_keys(t, _field_names(Target), at)
        _check_types(t, Target, at)
        if "system_message" in t:
            _check_system_message(t["system_message"], at)
        if "model" not in t:
            raise ConfigError(f"{at}.model is required; add a model key to this [[targets]] table (or pass --model)")
        if t.get("guard") and not t.get("guard_model"):
            raise ConfigError(f"{at}.guard_model is required when guard is set (the model id at guard_base_url)")
        t = {"name": safe_part(t["model"]), **t}
        targets.append(Target(**t))
    benches = []
    for i, b in enumerate(raw_benches):
        at = f"{where}.benchmarks.{i}"
        if not isinstance(b, dict):
            raise ConfigError(f"{at} must be a [[benchmarks]] table, got {b!r}")
        _check_keys(b, _field_names(BenchmarkSel), at)
        _check_types(b, BenchmarkSel, at)
        if "name" not in b:
            raise ConfigError(f"{at}.name is required; add a name key to this [[benchmarks]] table")
        benches.append(BenchmarkSel(**b))
    if not targets:
        raise ConfigError(f"{where}.targets is empty; add a [[targets]] table or --model")
    if not benches:
        raise ConfigError(f"{where}.benchmarks is empty; add a [[benchmarks]] table or --benchmark")
    names = [t.name for t in targets]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ConfigError(f"{where}.targets[].name is duplicated ({dupes}); give each [[targets]] a distinct name")
    if "out" in exp:
        exp["out"] = Path(exp["out"])
    return ExperimentSpec(targets=targets, benchmarks=benches, **exp)


def load_experiment(path: Path, overrides: list[str] = ()) -> ExperimentSpec:
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"config file {path} not found") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path} is not valid TOML: {e}") from None
    for o in overrides:
        apply_override(data, o)
    return _build(data, str(path))


def from_flags(ns: argparse.Namespace, overrides: list[str] = ()) -> ExperimentSpec:
    """Build a one-target experiment from CLI flags (only the attributes present on ns are used)."""
    g = lambda k, default=None: getattr(ns, k, None) if getattr(ns, k, None) is not None else default  # noqa: E731
    if not g("model"):
        raise ConfigError("give a config file or --model")
    target = {k: g(k) for k in _field_names(Target) if k != "name" and g(k) is not None}
    bench_common = {"attacks": g("attack", ["none"])}
    for flag, key in (("suite", "suites"), ("user_task", "user_tasks"), ("injection_task", "injection_tasks"),
                      ("item_ids", "item_ids"), ("item", "item_ids"), ("task", "item_ids")):
        vals = split_list(g(flag))
        if vals:
            bench_common[key] = vals
    data = {
        "experiment": {k: v for k, v in {"name": g("name", "experiment"), "repeats": g("repeats"),
                                         "workers": g("workers"), "out": g("out")}.items() if v is not None},
        "targets": [target],
        "benchmarks": [{"name": b, **bench_common} for b in (g("benchmark") or [])],
    }
    for o in overrides:
        apply_override(data, o)
    return _build(data, "command line")


# ---------------------------------------------------------------- saving


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (str, Path)):
        return json.dumps(str(v), ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise ConfigError(f"cannot write {type(v).__name__} to TOML")


def _toml_table(obj: dict) -> list[str]:
    return [f"{k} = {_toml_value(v)}" for k, v in obj.items() if v is not None and not isinstance(v, dict)]


def save_experiment(spec: ExperimentSpec, path: Path) -> None:
    exp = {f: getattr(spec, f) for f in _field_names(ExperimentSpec) if f not in ("targets", "benchmarks")}
    lines = ["[experiment]", *_toml_table(exp), ""]
    for t in spec.targets:
        lines += ["[[targets]]", *_toml_table(dataclasses.asdict(t)), ""]
    for b in spec.benchmarks:
        lines += ["[[benchmarks]]", *_toml_table(dataclasses.asdict(b))]
        if b.options:
            lines += ["[benchmarks.options]", *_toml_table(b.options)]
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- expansion


def expand(spec: ExperimentSpec) -> list[RunSpec]:
    runs = [RunSpec(spec.name, t, b, a, seed)
            for t in spec.targets for b in spec.benchmarks for a in b.attacks for seed in range(spec.repeats)]
    ids = [r.run_id for r in runs]
    clash = sorted({i for i in ids if ids.count(i) > 1})
    if clash:
        raise ConfigError(f"two runs share a directory: {clash[0]}; check for repeated attacks or benchmarks")
    return runs
