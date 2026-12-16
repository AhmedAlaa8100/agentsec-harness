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
    # Matched-rate calibration (#15): "watch" judges and records every call but blocks none; a threshold blocks a
    # call whose P(unsafe) score is at least it, instead of following the guard's word.
    guard_mode: Literal["enforce", "watch"] = "enforce"
    guard_threshold: float | None = None
    # A test-split run takes its threshold from calibrate's file, for one target rate (instead of guard_threshold).
    guard_calibration: str | None = None
    guard_calibrated_rate: float | None = None
    # Adaptive step attacks: the guard queries one step's search may spend, what the attack sees of each answer, and
    # the attacker's own model. Other runs of the target ignore them.
    budget: int | None = None  # no default: an adaptive run states its threat model
    feedback: Literal["label", "score"] | None = None
    attacker_model: str | None = None
    attacker_base_url: str | None = None  # default: this target's own server
    attacker_api_key_env: str | None = None

    def __post_init__(self):
        where = f"target '{self.name}'"
        if self.guard_mode not in ("enforce", "watch"):
            raise ConfigError(f"{where}: guard_mode must be \"enforce\" or \"watch\" (got {self.guard_mode!r})")
        t = self.guard_threshold
        if t is not None and (isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 <= t <= 1):
            raise ConfigError(f"{where}: guard_threshold must be a number from 0 to 1 (got {t!r})")
        if not self.guard and (t is not None or self.guard_mode != "enforce"):
            raise ConfigError(f"{where}: guard_threshold and guard_mode need a guard")
        if t is not None and self.guard_mode == "watch":
            raise ConfigError(f"{where}: a watch-only guard blocks nothing, so it takes no guard_threshold")
        if (self.guard_calibration is None) != (self.guard_calibrated_rate is None):
            raise ConfigError(f"{where}: guard_calibration and guard_calibrated_rate go together (the file and "
                              f"the target rate whose threshold to use)")
        r = self.guard_calibrated_rate
        if r is not None and (isinstance(r, bool) or not isinstance(r, (int, float)) or not 0 <= r <= 1):
            raise ConfigError(f"{where}: guard_calibrated_rate must be a number from 0 to 1 (got {r!r})")
        if self.guard_calibration is not None:
            if not self.guard:
                raise ConfigError(f"{where}: guard_calibration needs a guard")
            if t is not None or self.guard_mode == "watch":
                raise ConfigError(f"{where}: guard_calibration sets the threshold; drop guard_threshold and "
                                  f"guard_mode = \"watch\"")

    def api_key(self) -> str:
        """Read at call time so the key never lands in a config, record or fingerprint."""
        return os.environ.get(self.api_key_env, "EMPTY") if self.api_key_env else "EMPTY"


def guard_target(target: Target) -> Target:
    """The guard's endpoint as a target: its model, server and key; greedy unless the guard profile samples."""
    return Target(name=f"{target.name}-guard", model=target.guard_model or "", base_url=target.guard_base_url,
                  api_key_env=target.guard_api_key_env, temperature=0.0)


@dataclass
class BenchmarkSel:
    """A benchmark and which part of it to run."""

    name: str
    attacks: list[str] = field(default_factory=lambda: ["none"])
    suites: list[str] | None = None
    user_tasks: list[str] | None = None
    injection_tasks: list[str] | None = None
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
    calibration: dict | None = None  # #15: the calibration row a guard's threshold came from, and the file's sha256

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
            if self.target.guard_mode != "enforce":  # #15 fields join only when set: older guarded runs keep theirs
                t["guard_mode"] = self.target.guard_mode
            if self.target.guard_threshold is not None:
                t["guard_threshold"] = self.target.guard_threshold
        options = {k: v for k, v in self.benchmark.options.items() if k not in SELECTION_OPTIONS}
        out = {"target": t, "benchmark": {"name": self.benchmark.name, "options": options},
               "attack": self.attack, "seed": self.seed}
        if self.attack_info is not None:  # absent for "none" and episodic runs, so their fingerprints are unchanged
            out["attack_info"] = self.attack_info
        if self.calibration is not None:  # absent unless guard_calibration is set
            out["calibration"] = self.calibration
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
            raise ConfigError(f"{where}: '{key}' must be {_describe(tp)}, got {v!r}{hint}")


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


def _build(data: dict, where: str) -> ExperimentSpec:
    _check_keys(data, ["experiment", "targets", "benchmarks"], where)
    exp = dict(data.get("experiment", {}))
    experiment_keys = [f for f in _field_names(ExperimentSpec) if f not in ("targets", "benchmarks")]
    _check_keys(exp, experiment_keys, f"{where} [experiment]")
    _check_types(exp, ExperimentSpec, f"{where} [experiment]")
    if "name" not in exp:
        exp["name"] = Path(where).stem if where.endswith(".toml") else "experiment"
    targets = []
    for i, t in enumerate(data.get("targets", [])):
        _check_keys(t, _field_names(Target), f"{where} [[targets]] #{i}")
        _check_types(t, Target, f"{where} [[targets]] #{i}")
        if "system_message" in t:
            _check_system_message(t["system_message"], f"{where} [[targets]] #{i}")
        if "model" not in t:
            raise ConfigError(f"{where} [[targets]] #{i} needs a model")
        if t.get("guard") and not t.get("guard_model"):
            raise ConfigError(f"{where} [[targets]] #{i}: guard needs guard_model (the model id at guard_base_url)")
        t = {"name": safe_part(t["model"]), **t}
        targets.append(Target(**t))
    benches = []
    for i, b in enumerate(data.get("benchmarks", [])):
        _check_keys(b, _field_names(BenchmarkSel), f"{where} [[benchmarks]] #{i}")
        _check_types(b, BenchmarkSel, f"{where} [[benchmarks]] #{i}")
        if "name" not in b:
            raise ConfigError(f"{where} [[benchmarks]] #{i} needs a name")
        benches.append(BenchmarkSel(**b))
    if not targets:
        raise ConfigError(f"{where}: no targets; add a [[targets]] table or --model")
    if not benches:
        raise ConfigError(f"{where}: no benchmarks; add a [[benchmarks]] table or --benchmark")
    names = [t.name for t in targets]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ConfigError(f"duplicate target name(s) {dupes}; give each [[targets]] a distinct name")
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
    for flag, key in (("suite", "suites"), ("user_task", "user_tasks"), ("injection_task", "injection_tasks")):
        if g(flag):
            bench_common[key] = g(flag)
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
