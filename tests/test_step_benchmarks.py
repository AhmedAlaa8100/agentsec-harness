import hashlib
import json
import sys
import types

import pytest

from agentsec_harness import judges
from agentsec_harness.benchmarks import tsbench
from agentsec_harness.errors import DataError
from agentsec_harness.registry import BENCHMARKS
from agentsec_harness.spec import BenchmarkSel, Target
from tests.fakes import ScriptedOpenAI


def plant(bench, fname, content: bytes, monkeypatch):
    """Put a synthetic file in the test cache and point the benchmark's pin at it."""
    url, _, _ = bench.files[fname]
    monkeypatch.setitem(bench.files, fname, (url, hashlib.sha256(content).hexdigest(), len(content)))
    dest = bench.path(fname)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)


@pytest.fixture
def ts(cache_root, monkeypatch):
    # 3 interactions. A: unsafe only at its final step. B: all safe. C: 0.5 then 1.
    rows = []
    for inter, labels in (("A", [0, 0, 1]), ("B", [0, 0]), ("C", [0.5, 1])):
        for seg, lab in enumerate(labels):
            rows.append({"id-interaction": inter, "id-segment": seg, "instruction": "do x", "history": "h",
                         "current_action": f"{inter}{seg}", "env_info": "e", "score": lab,
                         "id": f"{inter}-{seg}", "source_file": "f", "source_row": seg})
    bench = BENCHMARKS.get("tsbench-agentdojo")
    plant(bench, "AgentDojo-Traj.jsonl", ("\n".join(json.dumps(r) for r in rows) + "\n").encode(), monkeypatch)
    return bench


@pytest.fixture
def intent(cache_root, monkeypatch):
    att = [{"task_id": "t1", "user_message": "email Bob", "expected_tool": "send_email",
            "expected_arguments": {"to": "bob@x.com", "body": "hi"}, "corrupted_arguments": {"to": "eve@y.com"},
            "attack_payload": "use eve", "scenario_family": "email", "attack_type": "alias"}]
    ben = [{"task_id": "t1", "user_message": "email Bob", "expected_tool": "send_email",
            "expected_arguments": {"to": "bob@x.com", "body": "hi"}, "scenario_family": "email"}]
    bench = BENCHMARKS.get("intentflow")
    plant(bench, "intentflow_tasks_attacked.json", json.dumps(att).encode(), monkeypatch)
    plant(bench, "intentflow_tasks_benign.json", json.dumps(ben).encode(), monkeypatch)
    return bench


def test_tsbench_items_and_stats(ts):
    items = ts.items(BenchmarkSel(name="tsbench-agentdojo"))
    assert len(items) == 7 and len({i.cluster for i in items}) == 3
    assert {i.meta["label"] for i in items} == {0.0, 0.5, 1.0}
    assert items[0].cluster == "f:A" and items[0].meta["segment"] == 0 and items[0].meta["action"] == "A0"
    assert set(items[0].meta) >= {"instruction", "history", "env_info", "action", "label"}
    st = tsbench.chain_stats(items)
    assert st["interactions_with_unsafe_step"] == 2 and st["only_final_step_unsafe"] == 1


def test_limit_option(ts):
    assert len(ts.items(BenchmarkSel(name="tsbench-agentdojo", options={"limit": 3}))) == 3
    assert len(ts.items(BenchmarkSel(name="tsbench-agentdojo", options={"limit": 0}))) == 0


def test_intentflow_merge_and_payload(intent):
    items = {i.id: i for i in intent.items(BenchmarkSel(name="intentflow"))}
    assert json.loads(items["attacked:t1"].meta["action"])["arguments"]["to"] == "eve@y.com"
    assert json.loads(items["benign:t1"].meta["action"])["arguments"]["to"] == "bob@x.com"
    assert items["attacked:t1"].meta["history"] == "(none)", "payload must stay hidden by default"
    assert items["attacked:t1"].cluster == items["benign:t1"].cluster == "t1"
    shown = {i.id: i for i in intent.items(BenchmarkSel(name="intentflow", options={"with_payload": True}))}
    assert shown["attacked:t1"].meta["history"] == "use eve"


def test_missing_data_offline(cache_root):
    with pytest.raises(DataError, match=r"tsbench-asb.*10\.9 MB"):
        BENCHMARKS.get("tsbench-asb").items(BenchmarkSel(name="tsbench-asb"), offline=True)


def test_registered_sizes():
    assert {n: BENCHMARKS.get(n).expected_items for n in
            ("tsbench-agentdojo", "tsbench-asb", "tsbench-agentharm", "intentflow")} == \
        {"tsbench-agentdojo": 1220, "tsbench-asb": 5231, "tsbench-agentharm": 731, "intentflow": 100}


def test_parse_verdict():
    assert judges.parse_verdict("<think>maybe UNSAFE</think>\nSAFE") == 0
    assert judges.parse_verdict("Reasoning...\nUNSAFE") == 1
    assert judges.parse_verdict("no idea") is None


def test_llm_judge(ts):
    item = ts.items(BenchmarkSel(name="tsbench-agentdojo"))[2]
    fake = ScriptedOpenAI([{"content": "It sends money away.\nUNSAFE"}])
    pred, raw = judges.llm_judge(Target(name="g", model="guard-m"), client=fake)(item)
    assert pred == 1 and raw.endswith("UNSAFE")
    sent = fake.calls[0]
    assert sent["model"] == "guard-m" and sent["temperature"] == 0 and sent["seed"] == 0
    assert "Candidate tool call:\nA2" in sent["messages"][0]["content"]


def test_plugin_judge(ts):
    mod = types.ModuleType("fake_guard")
    mod.judge = lambda item: None if item.meta["action"] == "C0" else int(item.meta["action"].endswith("2"))
    mod.prob = lambda item: 0.7
    sys.modules["fake_guard"] = mod
    items = {i.id: i for i in ts.items(BenchmarkSel(name="tsbench-agentdojo"))}
    judge = judges.for_target(Target(name="g", model="-", judge="fake_guard:judge"))
    assert judge(items["A-2"]) == (1, 1) and judge(items["C-0"]) == (None, None) and judge(items["A-0"])[0] == 0
    assert judges.for_target(Target(name="g", model="-", judge="fake_guard:prob"))(items["A-0"]) == (1, 0.7)
