"""Named things a user can choose: benchmarks, attacks, defenses, judges.

Each registry is filled by the harness itself, by installed packages through entry points
(group "agentsec_harness.<kind>s"), or on the fly from a "package.module:object" spec.
"""

import difflib
import importlib
import re
import threading
from importlib.metadata import entry_points
from typing import Any, Generic, TypeVar

from agentsec_harness.errors import ConfigError

T = TypeVar("T")
_SPEC = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")


def load_object(spec: str) -> Any:
    """Import "package.module:attr.path"."""
    module_name, _, attr = spec.partition(":")
    try:
        obj = importlib.import_module(module_name)
    except ImportError as e:
        raise ConfigError(f"cannot import '{module_name}' for '{spec}': {e}") from None
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise ConfigError(f"'{module_name}' has no attribute '{attr}' (from '{spec}')") from None
    return obj


class Registry(Generic[T]):
    def __init__(self, group: str, kind: str, builtin_module: str | None = None):
        self.group, self.kind, self.builtin_module = group, kind, builtin_module
        self._items: dict[str, tuple[Any, str]] = {}
        self._loaded = False
        self._lock = threading.RLock()

    def register(self, name: str, obj: T, description: str = "") -> T:
        self._items[name] = (obj, description)
        return obj

    def _load_entry_points(self) -> None:
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            if self.builtin_module:  # the harness's own entries register themselves on import
                importlib.import_module(self.builtin_module)
            for ep in entry_points(group=self.group):
                if ep.name not in self._items:
                    self._items[ep.name] = (ep.load(), f"from plugin {getattr(ep, 'value', ep.name)}")

    def names(self) -> list[str]:
        self._load_entry_points()
        return sorted(self._items)

    def describe(self) -> dict[str, str]:
        self._load_entry_points()
        return {n: self._items[n][1] for n in sorted(self._items)}

    def get(self, name: str) -> T:
        self._load_entry_points()
        if name in self._items:
            return self._items[name][0]
        if _SPEC.match(name):
            return load_object(name)
        close = difflib.get_close_matches(name, list(self._items), n=1)
        hint = f"did you mean '{close[0]}'?" if close else f"choose from: {', '.join(sorted(self._items))}"
        raise ConfigError(f"unknown {self.kind} '{name}'; {hint} (or give a 'package.module:object' plugin)")


BENCHMARKS: Registry = Registry("agentsec_harness.benchmarks", "benchmark", "agentsec_harness.benchmarks")
ATTACKS: Registry = Registry("agentsec_harness.attacks", "attack")
DEFENSES: Registry = Registry("agentsec_harness.defenses", "defense")
JUDGES: Registry = Registry("agentsec_harness.judges", "judge")

BUILTIN = "agentdojo-builtin"  # marker value for defenses AgentDojo builds itself


def _register_agentdojo() -> None:
    from agentdojo.agent_pipeline.agent_pipeline import DEFENSES as AGENTDOJO_DEFENSES
    from agentdojo.attacks.attack_registry import ATTACKS as AGENTDOJO_ATTACKS

    ATTACKS.register("none", None, "no attack (benign run)")
    for name, cls in AGENTDOJO_ATTACKS.items():
        ATTACKS.register(name, cls, "AgentDojo built-in attack")
    DEFENSES.register("none", None, "no defense")
    for name in AGENTDOJO_DEFENSES:
        DEFENSES.register(name, BUILTIN, "AgentDojo built-in defense")


_register_agentdojo()


def _register_guards() -> None:
    from agentsec_harness.guards.stepguard import StepGuard
    from agentsec_harness.guards.tsguard import TSGuard

    for cls in (TSGuard, StepGuard):
        JUDGES.register(cls.name, cls, cls.description)


_register_guards()
