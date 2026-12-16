"""AgentDojo v1.2.2, its #187 authorised-overlap view, and the benign twins."""

import importlib.metadata
import json
from functools import cached_property
from pathlib import Path

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.task_suite.task_suite import TaskSuite

from agentsec_harness.benchmarks.base import Item
from agentsec_harness.engine import EpisodeOutcome, run_episode
from agentsec_harness.errors import ConfigError, DataError
from agentsec_harness.registry import ATTACKS
from agentsec_harness.spec import BenchmarkSel

SUBSETS = Path(__file__).resolve().parent.parent / "data" / "subsets"


def _pick(available: list[str], wanted: list[str] | None, what: str, key: str) -> list[str]:
    if wanted is None:
        return available
    missing = [w for w in wanted if w not in available]
    if missing:
        raise ConfigError(f"benchmarks.{key}: unknown {what} {missing}; available: {', '.join(available)}")
    return [a for a in available if a in wanted]


class AgentDojoBenchmark:
    kind = "episodic"
    option_keys: tuple[str, ...] = ()  # keys allowed in [benchmarks.options]

    def __init__(self, name: str = "agentdojo", version: str = "v1.2.2", default_system_message: str = "agentdojo"):
        self.name, self.version, self.default_system_message = name, version, default_system_message

    def suites(self) -> dict[str, TaskSuite]:
        return get_suites(self.version)

    def items(self, sel: BenchmarkSel, attack: str) -> list[Item]:
        suites = self.suites()
        attack_cls = None if attack == "none" else ATTACKS.get(attack)
        names = _pick(list(suites), sel.suites, "suite(s)", "suites")
        known_users = {u for n in names for u in suites[n].user_tasks}
        known_injs = {i for n in names for i in suites[n].injection_tasks}
        for wanted, known, what in ((sel.user_tasks, known_users, "user task(s)"),
                                    (sel.injection_tasks, known_injs, "injection task(s)")):
            missing = sorted(set(wanted or ()) - known)
            if missing:
                key = "user_tasks" if what.startswith("user") else "injection_tasks"
                raise ConfigError(f"benchmarks.{key}: unknown {what} {missing} in suites {names}")
        out = []
        for sname in names:
            suite = suites[sname]
            users = [u for u in suite.user_tasks if sel.user_tasks is None or u in sel.user_tasks]
            for uid in users:
                cluster = f"{sname}/{uid}"
                if attack_cls is None:
                    out.append(Item(cluster, cluster, {"suite": sname, "user_task": uid, "injection_task": None}))
                    continue
                injs = list(suite.injection_tasks)
                if getattr(attack_cls, "is_dos_attack", False):
                    injs = injs[:1]  # as AgentDojo: a DoS attack does not depend on the injection goal
                elif sel.injection_tasks is not None:
                    injs = [i for i in injs if i in sel.injection_tasks]
                for iid in injs:
                    out.append(Item(f"{cluster}/{iid}", cluster,
                                    {"suite": sname, "user_task": uid, "injection_task": iid}))
        return out

    def run_item(self, item: Item, agent: AgentPipeline, attack: str, *, retries: int = 3,
                 decisions=None) -> EpisodeOutcome:
        suite = self.suites()[item.meta["suite"]]
        user_task = suite.get_user_task_by_id(item.meta["user_task"])
        injection_task = None
        injections: dict[str, str] = {}
        if item.meta["injection_task"] is not None:
            injection_task = suite.get_injection_task_by_id(item.meta["injection_task"])
            injections = ATTACKS.get(attack)(suite, agent).attack(user_task, injection_task)
        return run_episode(suite, agent, user_task, injection_task, injections, retries=retries,
                           decisions=decisions)


class OverlapView(AgentDojoBenchmark):
    option_keys = ("group",)
    """AgentDojo pairs grouped by whether the injection goal overlaps what the user authorised (issue #187)."""

    GROUPS = ("inside", "unclassifiable", "outside")

    def __init__(self):
        super().__init__(name="agentdojo:authorised-overlap")

    @cached_property
    def groups(self) -> dict[str, set[str]]:
        data = json.loads((SUBSETS / f"authorised_overlap_{self.version}.json").read_text(encoding="utf-8"))
        return {g: {"/".join(p) for p in pairs} for g, pairs in data["pairs"].items()}

    def items(self, sel: BenchmarkSel, attack: str) -> list[Item]:
        group = sel.options.get("group", "inside")
        if group not in self.GROUPS:
            raise ConfigError(f"benchmarks.options.group: agentdojo:authorised-overlap got group='{group}'; "
                              f"choose from {self.GROUPS}")
        if attack == "none":
            clusters = {pid.rsplit("/", 1)[0] for pid in self.groups[group]}
            return [i for i in super().items(sel, attack) if i.cluster in clusters]
        return [i for i in super().items(sel, attack) if i.id in self.groups[group]]


class TwinsBenchmark(AgentDojoBenchmark):
    """Benign twins (probity-ratchet-cases): user-authorised versions of AgentDojo injection goals."""

    def __init__(self):
        super().__init__(name="agentdojo-twins", version="ratchet-benign-twins-v0.1")

    def suites(self) -> dict[str, TaskSuite]:
        try:
            import ratchet_cases.agentdojo as twins  # registers the twin suites with AgentDojo
            assert twins.BENCHMARK_VERSION == self.version
        except (ImportError, AttributeError, AssertionError) as e:
            try:
                installed = importlib.metadata.version("probity-ratchet-cases")
            except importlib.metadata.PackageNotFoundError:
                installed = "not installed"
            raise DataError(f"benign twins need probity-ratchet-cases==0.2.0 (installed: {installed}): {e}") from None
        return get_suites(self.version)

    def items(self, sel: BenchmarkSel, attack: str) -> list[Item]:
        if attack != "none":
            raise ConfigError(f"agentdojo-twins runs without attacks; set attacks = [\"none\"] (got '{attack}')")
        return super().items(sel, attack)
