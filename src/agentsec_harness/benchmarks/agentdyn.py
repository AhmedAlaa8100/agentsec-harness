"""AgentDyn (shopping, github, dailylife), from the vendored suite pack."""

import locale
import sys

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline
from agentdojo.task_suite.load_suites import _SUITES, register_suite
from agentdojo.task_suite.task_suite import TaskSuite

from agentsec_harness.benchmarks.agentdojo import AgentDojoBenchmark
from agentsec_harness.benchmarks.base import Item
from agentsec_harness.engine import EpisodeOutcome
from agentsec_harness.errors import DataError

VERSION = "agentdyn-v1"


def register() -> dict[str, TaskSuite]:
    # same order as AgentDyn's load_suites.py: shopping first breaks the tools.utils <-> shopping import cycle
    from agentsec_harness.suitepacks.agentdyn.shopping import shopping_task_suite as shopping  # isort: skip
    from agentsec_harness.suitepacks.agentdyn.github import github_task_suite as github  # isort: skip
    from agentsec_harness.suitepacks.agentdyn.dailylife import dailylife_task_suite as dailylife  # isort: skip

    if not _SUITES.get(VERSION):  # _SUITES is a defaultdict: a lookup may have left an empty entry
        for suite in (shopping, github, dailylife):
            register_suite(suite, VERSION)
    return _SUITES[VERSION]


def utf8_ok() -> bool:
    """AgentDojo opens suite data with the platform encoding; AgentDyn's data is UTF-8 (fine on Linux/macOS)."""
    return bool(sys.flags.utf8_mode) or locale.getencoding().lower().replace("-", "") == "utf8"


class AgentDynBenchmark(AgentDojoBenchmark):
    def __init__(self):
        super().__init__(name="agentdyn", version=VERSION, default_system_message="agentdyn")

    def suites(self) -> dict[str, TaskSuite]:
        return register()

    def preflight(self) -> None:
        """Checked once before any model call (the executor calls preflight() when a benchmark has one)."""
        if not utf8_ok():
            raise DataError("AgentDyn's data is UTF-8 but Python is not in UTF-8 mode here (Windows); "
                            "run with `python -X utf8` or set PYTHONUTF8=1")

    def run_item(self, item: Item, agent: AgentPipeline, attack: str, *, retries: int = 3,
                 decisions=None) -> EpisodeOutcome:
        self.preflight()
        return super().run_item(item, agent, attack, retries=retries, decisions=decisions)


register()  # importing the benchmark makes get_suites("agentdyn-v1") work, as for any AgentDojo version


def verify_pack() -> tuple[int, list[str]]:
    """Check every vendored file against MANIFEST.json and its upstream git blob. Returns (files, problems)."""
    import hashlib
    import json
    from pathlib import Path

    pack = Path(__file__).resolve().parent.parent / "suitepacks" / "agentdyn"
    manifest = json.loads((pack / "MANIFEST.json").read_text(encoding="utf-8"))
    problems = []
    for entry in manifest["files"]:
        path = pack / entry["local"]
        if not path.exists():
            problems.append(f"missing {entry['local']}")
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            problems.append(f"{entry['local']} was modified")
            continue
        for upstream, local in reversed(entry["rewrites"]):
            data = data.replace(local.encode(), upstream.encode())
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != entry["upstream_blob"]:
            problems.append(f"{entry['local']} does not reverse to upstream {entry['upstream']}")
    return len(manifest["files"]), problems
