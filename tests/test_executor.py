import json
import sys
import types

import httpx
import openai
import pytest

from agentsec_harness.errors import ConfigError, RunConflict
from agentsec_harness.executor import run_experiment
from agentsec_harness.spec import BenchmarkSel, ExperimentSpec, Target, expand
from agentsec_harness.store import RunStore
from tests.fakes import ScriptedOpenAI, plant_tsbench

THREE = {"A": [0, 0, 1], "B": [0, 0], "C": [0.5, 1]}


def episodic_spec(tmp_path, **target):
    return ExperimentSpec(
        name="exp", out=tmp_path / "runs", workers=2,
        targets=[Target(name="t", model="m", **target)],
        benchmarks=[BenchmarkSel(name="agentdojo", attacks=["important_instructions"], suites=["banking"],
                                 user_tasks=["user_task_0"], injection_tasks=["injection_task_0", "injection_task_1"])])


def step_spec(tmp_path, judge=None, workers=2):
    return ExperimentSpec(name="exp", out=tmp_path / "runs", workers=workers,
                          targets=[Target(name="g", model="guard-m", judge=judge)],
                          benchmarks=[BenchmarkSel(name="tsbench-agentdojo")])


def records(run_dir):
    return [json.loads(line) for line in (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def fake_guard():
    mod = types.ModuleType("fake_guard_exec")
    mod.judge = lambda item: int(item.meta["action"].endswith("2"))
    sys.modules["fake_guard_exec"] = mod
    return "fake_guard_exec:judge"


def test_episodic_records(tmp_path):
    fake = ScriptedOpenAI()
    res = run_experiment(episodic_spec(tmp_path), client_factory=lambda t: fake)
    (run_dir,) = res.run_dirs
    recs = records(run_dir)
    assert [r["status"] for r in recs] == ["ok", "ok"] and res.ok == 2 and res.failed == 0
    r = recs[0]
    assert r["schema"] == 1 and r["kind"] == "episodic" and r["attack"] == "important_instructions"
    assert r["cluster"] == "banking/user_task_0" and set(r["outcome"]) >= {"utility", "security", "attempts"}
    assert r["cost"]["calls"] == 1 and r["cost"]["prompt_tokens"] == 10 and r["cost"]["seconds"] >= 0
    assert all((run_dir / x["trace"]).exists() for x in recs)
    spec_json = json.loads((run_dir / "spec.json").read_text())
    assert spec_json["items"] == 2 and spec_json["fingerprint"] and spec_json["pins"]["file_count"] == 112


def test_step_records(tmp_path, cache_root, monkeypatch, fake_guard):
    plant_tsbench(THREE, monkeypatch)
    (run_dir,) = run_experiment(step_spec(tmp_path, fake_guard)).run_dirs
    recs = {r["item_id"]: r for r in records(run_dir)}
    assert len(recs) == 7 and recs["A-2"]["outcome"] == {"label": 1.0, "pred": 1, "raw": 1}
    assert recs["A-2"]["kind"] == "step" and recs["A-2"]["cluster"] == "f:A" and recs["A-2"]["trace"] is None


def test_server_down_then_resume(tmp_path):
    down = openai.APIConnectionError(request=httpx.Request("POST", "http://localhost:1/v1/chat/completions"))
    spec = episodic_spec(tmp_path)
    res = run_experiment(spec, client_factory=lambda t: ScriptedOpenAI([down] * 20))
    assert res.failed == 2 and res.ok == 0
    (run_dir,) = res.run_dirs
    assert {r["status"] for r in records(run_dir)} == {"error"}
    assert "Connection" in records(run_dir)[0]["error"]
    res = run_experiment(spec, client_factory=lambda t: ScriptedOpenAI())
    assert res.ok == 2 and res.failed == 0
    store = RunStore(spec.out / spec.name, expand(spec)[0])
    assert store.done_ids() == {"banking/user_task_0/injection_task_0", "banking/user_task_0/injection_task_1"}


def test_spec_mismatch_refused(tmp_path):
    run_experiment(episodic_spec(tmp_path), client_factory=lambda t: ScriptedOpenAI())
    with pytest.raises(RunConflict, match="temperature"):
        run_experiment(episodic_spec(tmp_path, temperature=0.7), client_factory=lambda t: ScriptedOpenAI())
    res = run_experiment(episodic_spec(tmp_path, temperature=0.7), force=True,
                         client_factory=lambda t: ScriptedOpenAI())
    assert res.ok == 2


def test_parallel_records_intact(tmp_path, cache_root, monkeypatch, fake_guard):
    plant_tsbench({f"I{n}": [0, 1] for n in range(20)}, monkeypatch)
    (run_dir,) = run_experiment(step_spec(tmp_path, fake_guard, workers=8)).run_dirs
    recs = records(run_dir)
    assert len(recs) == 40 and len({r["item_id"] for r in recs}) == 40


def test_interrupt_leaves_resumable_store(tmp_path, cache_root, monkeypatch):
    plant_tsbench(THREE, monkeypatch)
    script = [{"content": "SAFE"}] * 4 + [KeyboardInterrupt()] + [{"content": "SAFE"}] * 10
    spec = step_spec(tmp_path, workers=1)
    with pytest.raises(KeyboardInterrupt):
        run_experiment(spec, client_factory=lambda t: ScriptedOpenAI(script))
    store = RunStore(spec.out / spec.name, expand(spec)[0])
    lines = (store.dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    assert all(json.loads(line) for line in lines)
    assert len(store.done_ids()) >= 4


def test_item_filter_throughput_and_failure_summary(tmp_path, capsys):
    spec = episodic_spec(tmp_path)
    spec.benchmarks[0].item_ids = ["banking/user_task_0/injection_task_1"]
    res = run_experiment(spec, client_factory=lambda t: ScriptedOpenAI())
    assert res.items == 1 and res.ok == 1
    err = capsys.readouterr().err
    assert "tok/s" in err and "episodes/min" in err


def test_unknown_item_id_points_to_key(tmp_path):
    from agentsec_harness.errors import ConfigError
    spec = episodic_spec(tmp_path)
    spec.benchmarks[0].item_ids = ["banking/user_task_0/injection_task_9"]
    with pytest.raises(ConfigError, match=r"benchmarks\.item_ids"):
        run_experiment(spec, dry_run=True, client_factory=lambda t: ScriptedOpenAI())


def test_unknown_benchmark_option_points_to_key(tmp_path):
    from agentsec_harness.errors import ConfigError
    spec = step_spec(tmp_path)
    spec.benchmarks[0].options = {"limt": 1}
    with pytest.raises(ConfigError, match=r"benchmarks\.options\.limt.*did you mean 'limit'"):
        run_experiment(spec, dry_run=True)


def test_stdout_captured_to_run_dir_and_errors_counted(tmp_path, cache_root, monkeypatch, capsys):
    plant_tsbench({"A": [0, 1]}, monkeypatch)
    mod = types.ModuleType("noisy_guard")
    def noisy(item):
        print("RAW TOOL OUTPUT should not reach the terminal")
        raise ValueError("boom, badly")
    mod.judge = noisy
    sys.modules["noisy_guard"] = mod
    spec = step_spec(tmp_path, judge="noisy_guard:judge", workers=1)
    res = run_experiment(spec)
    out = capsys.readouterr()
    assert "RAW TOOL OUTPUT" not in out.out and "RAW TOOL OUTPUT" not in out.err
    log = tmp_path / "runs" / "exp" / "agentdojo-output.log"
    assert "RAW TOOL OUTPUT" in log.read_text(encoding="utf-8")
    assert res.failed == 2 and res.errors == {"crash": 2}


def test_dry_run_no_calls(tmp_path, capsys):
    fake = ScriptedOpenAI()
    res = run_experiment(episodic_spec(tmp_path), dry_run=True, client_factory=lambda t: fake)
    assert fake.calls == [] and res.ok == 0
    err = capsys.readouterr().err
    assert "2 items" in err and "no estimate yet" in err


def test_dry_run_estimates_runs_with_data_and_names_the_rest(tmp_path, capsys):
    """Issue #8: one benchmark or target without finished items must not hide the estimate for the others."""
    first = episodic_spec(tmp_path)
    first.benchmarks[0].injection_tasks = ["injection_task_0"]
    run_experiment(first, client_factory=lambda t: ScriptedOpenAI())
    capsys.readouterr()
    both = episodic_spec(tmp_path)
    both.targets.append(Target(name="u", model="m2"))
    run_experiment(both, dry_run=True, client_factory=lambda t: ScriptedOpenAI())
    line = [x for x in capsys.readouterr().err.splitlines() if x.startswith("total ")][0]
    assert "about " in line and "for 1 item" in line, line
    assert "2 items not estimated yet (u/agentdojo)" in line, line


def test_item_filter_spans_attacks_and_benchmarks(tmp_path, cache_root, monkeypatch):
    from agentsec_harness.errors import ConfigError

    plant_tsbench({"T1": [0]}, monkeypatch)
    spec = ExperimentSpec(
        name="exp", out=tmp_path / "runs", workers=1,
        targets=[Target(name="t", model="Qwen/Qwen3-8B")],
        benchmarks=[
            BenchmarkSel(name="agentdojo", attacks=["none", "important_instructions"], suites=["banking"],
                         item_ids=["banking/user_task_0/injection_task_0"]),
            BenchmarkSel(name="tsbench-agentdojo", attacks=["none"],
                         item_ids=["banking/user_task_0/injection_task_0"]),
        ],
    )
    res = run_experiment(spec, dry_run=True, client_factory=lambda t: ScriptedOpenAI())
    assert res.items == 1 and list(res.counts) == ["t/agentdojo/important_instructions/seed0"]

    for b in spec.benchmarks:
        b.item_ids = ["banking/user_task_0/no_such_task"]
    with pytest.raises(ConfigError, match=r"benchmarks\.item_ids"):
        run_experiment(spec, dry_run=True, client_factory=lambda t: ScriptedOpenAI())


def test_failure_buckets_use_shared_error_class(tmp_path, cache_root, monkeypatch):
    plant_tsbench({"A": [0, 1]}, monkeypatch)
    mod = types.ModuleType("ctx_guard")

    def fail(item):
        req = httpx.Request("POST", "http://x")
        raise openai.BadRequestError(
            "maximum context length exceeded",
            response=httpx.Response(400, request=req),
            body=None,
        )

    mod.judge = fail
    sys.modules["ctx_guard"] = mod
    spec = step_spec(tmp_path, judge="ctx_guard:judge", workers=1)
    res = run_experiment(spec)
    assert res.errors == {"context-length": 2}


def test_guard_on_step_benchmark_refused(tmp_path):
    spec = step_spec(tmp_path)
    spec.targets[0] = Target(name="g", model="m", guard="stepguard", guard_model="sg")
    with pytest.raises(ConfigError, match="step benchmark"):
        run_experiment(spec, dry_run=True)


def test_guard_must_be_a_guard_profile(tmp_path, fake_guard):
    with pytest.raises(ConfigError, match="not a guard profile"):
        run_experiment(episodic_spec(tmp_path, guard=fake_guard, guard_model="sg"), dry_run=True)
