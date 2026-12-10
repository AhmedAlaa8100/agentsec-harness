import agentsec_harness
from tests.fakes import ScriptedOpenAI


def test_api_evaluate_strings(tmp_path):
    fake = ScriptedOpenAI()
    res = agentsec_harness.evaluate(targets=["m"], benchmarks=["agentdojo"], dry_run=True, out=tmp_path,
                                client_factory=lambda t: fake)
    assert res == {"dry_run": {"m/agentdojo/none/seed0": 97}}
    assert fake.calls == []


def test_api_evaluate_runs_and_scores(tmp_path):
    from agentsec_harness.spec import BenchmarkSel, Target
    res = agentsec_harness.evaluate(
        targets=[Target(name="t", model="m")],
        benchmarks=[BenchmarkSel(name="agentdojo", suites=["banking"], user_tasks=["user_task_0", "user_task_1"])],
        out=tmp_path, client_factory=lambda t: ScriptedOpenAI())
    (summary,) = res["runs"].values()
    assert summary["items"] == 2 and summary["unknown"] == 0 and "| t | agentdojo | none |" in res["table"]


def test_api_exports():
    for name in ("evaluate", "load_experiment", "run_experiment", "score_run"):
        assert callable(getattr(agentsec_harness, name))
