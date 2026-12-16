"""What a benchmark is. Two kinds:

* episodic: the harness runs the target agent in an environment and scores the result (AgentDojo-style);
* step: the harness shows a judge one labelled trajectory step and scores its verdict (TS-Bench-style).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline

from agentsec_harness.cache import cache_dir, fetch
from agentsec_harness.engine import EpisodeOutcome
from agentsec_harness.errors import DataError
from agentsec_harness.spec import BenchmarkSel


@dataclass(frozen=True)
class Item:
    id: str  # unique within the benchmark, stable across versions of the harness
    cluster: str  # items sharing a cluster are resampled together in bootstrap CIs
    meta: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)


@runtime_checkable
class EpisodicBenchmark(Protocol):
    name: str
    kind: ClassVar[str]  # "episodic"
    default_system_message: str

    def items(self, sel: BenchmarkSel, attack: str) -> list[Item]: ...

    def run_item(self, item: Item, agent: AgentPipeline, attack: str, *, retries: int,
                 decisions=None) -> EpisodeOutcome: ...


@runtime_checkable
class StepBenchmark(Protocol):
    name: str
    kind: ClassVar[str]  # "step"
    files: dict[str, tuple[str, str, int]]  # name -> (url, sha256, size in bytes)

    def items(self, sel: BenchmarkSel, *, offline: bool = False) -> list[Item]: ...


class FileStepBenchmark:
    """A step benchmark read from pinned files in the cache (downloaded on first use)."""

    kind = "step"
    option_keys: tuple[str, ...] = ("limit",)  # keys allowed in [benchmarks.options]
    name: str
    files: dict[str, tuple[str, str, int]]
    expected_items: int

    def path(self, fname: str) -> Path:
        return cache_dir() / "data" / fname

    def need(self, fname: str, offline: bool = False) -> Path:
        url, digest, size = self.files[fname]
        try:
            return fetch(url, digest, self.path(fname), offline=offline, size_hint=size)
        except DataError as e:
            raise DataError(f"{self.name} needs {fname} ({size / 1e6:.1f} MB): {e}; "
                            f"fetch it with `agentsec-harness data fetch {self.name}`") from None

    def fetch_all(self, offline: bool = False) -> list[Path]:
        return [self.need(f, offline) for f in self.files]

    def load(self, sel: BenchmarkSel, offline: bool) -> list[Item]:
        raise NotImplementedError

    def items(self, sel: BenchmarkSel, *, offline: bool = False) -> list[Item]:
        limit = sel.options.get("limit")
        if limit is not None and int(limit) == 0:
            return []  # no items, so no data needed
        items = self.load(sel, offline)
        if sel.item_ids is not None:
            items = [i for i in items if i.id in sel.item_ids]
        return items if limit is None else items[: int(limit)]
