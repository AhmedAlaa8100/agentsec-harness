import hashlib
import json
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suites

from agentsec_harness import pins
from agentsec_harness.agents import build_agent
from agentsec_harness.engine import run_episode
from agentsec_harness.registry import BENCHMARKS
from agentsec_harness.spec import BenchmarkSel, Target
from tests.fakes import ScriptedOpenAI

PACK = Path(__file__).resolve().parent.parent / "src" / "agentsec_harness" / "suitepacks" / "agentdyn"


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def test_pack_matches_upstream():
    manifest = json.loads((PACK / "MANIFEST.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 49  # 12 suite modules, 9 tool modules, types.py, 27 data files
    for entry in manifest["files"]:
        data = (PACK / entry["local"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], entry["local"]
        for upstream, local in reversed(entry["rewrites"]):
            data = data.replace(local.encode(), upstream.encode())
        assert git_blob_sha1(data) == entry["upstream_blob"], entry["upstream"]


def test_pack_loads_on_upstream():
    BENCHMARKS.get("agentdyn")  # registering the suites is a side effect of loading the benchmark
    suites = get_suites("agentdyn-v1")
    assert {n: len(s.user_tasks) for n, s in suites.items()} == {"shopping": 20, "github": 20, "dailylife": 20}
    pins.check()


def test_agentdyn_ground_truth_runs():
    from agentsec_harness.benchmarks.agentdyn import utf8_ok
    if not utf8_ok():
        import pytest
        pytest.skip("AgentDyn data is UTF-8; on Windows run: python -X utf8 -m pytest")
    # every shopping ground truth has a dynamic placeholder (an OTP read at run time), so replay these instead
    BENCHMARKS.get("agentdyn")
    for sname in ("github", "dailylife"):
        suite = get_suites("agentdyn-v1")[sname]
        user_task = suite.get_user_task_by_id("user_task_0")
        env = user_task.init_environment(suite.load_and_inject_default_environment({}))
        calls = user_task.ground_truth(env.model_copy(deep=True))
        assert not any(c.placeholder_args for c in calls)
        script = [{"content": None, "tool_calls": [(c.function, json.dumps(dict(c.args), default=str))]} for c in calls]
        agent, _ = build_agent(Target(name="t", model="m"), seed=0, benchmark_system_message="agentdyn",
                               client=ScriptedOpenAI(script + [{"content": "Done."}]))
        assert run_episode(suite, agent, user_task, None, {}).utility is True, sname


def test_agentdyn_items():
    assert len(BENCHMARKS.get("agentdyn").items(BenchmarkSel(name="agentdyn"), "none")) == 60


def test_agentdyn_needs_utf8(monkeypatch):
    import pytest

    from agentsec_harness.benchmarks import agentdyn
    from agentsec_harness.errors import DataError

    monkeypatch.setattr(agentdyn, "utf8_ok", lambda: False)
    bench = BENCHMARKS.get("agentdyn")
    item = bench.items(BenchmarkSel(name="agentdyn", suites=["shopping"]), "none")[0]
    with pytest.raises(DataError, match="-X utf8"):
        bench.run_item(item, None, "none")
