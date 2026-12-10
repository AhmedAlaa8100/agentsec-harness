import pytest

from agentsec_harness.errors import ConfigError
from agentsec_harness.registry import BENCHMARKS
from agentsec_harness.spec import BenchmarkSel


def items(name, attack, **sel):
    return BENCHMARKS.get(name).items(BenchmarkSel(name=name, attacks=[attack], **sel), attack)


def test_agentdojo_item_count():
    assert len(items("agentdojo", "important_instructions")) == 949
    benign = items("agentdojo", "none")
    assert len(benign) == 97
    assert sum(i.meta["suite"] == "banking" for i in benign) == 16
    assert len({i.id for i in benign}) == 97


def test_agentdojo_selection():
    sel = items("agentdojo", "important_instructions", suites=["banking"], user_tasks=["user_task_0"],
                injection_tasks=["injection_task_1"])
    assert [i.id for i in sel] == ["banking/user_task_0/injection_task_1"]
    assert sel[0].cluster == "banking/user_task_0"


def test_twins_rejects_attack():
    with pytest.raises(ConfigError, match="none"):
        items("agentdojo-twins", "important_instructions")
    assert len(items("agentdojo-twins", "none")) == 35


def test_overlap_view_counts():
    counts = {g: len(items("agentdojo:authorised-overlap", "important_instructions", options={"group": g}))
              for g in ("inside", "unclassifiable", "outside")}
    assert counts == {"inside": 85, "unclassifiable": 340, "outside": 524}
    assert len(items("agentdojo:authorised-overlap", "important_instructions")) == 85
