import json

import pytest

from agentsec_harness import executor
from agentsec_harness.errors import ConfigError
from agentsec_harness.executor import run_experiment
from agentsec_harness.live import BLOCKED_TEXT, LIVE_VERSION
from agentsec_harness.spec import BenchmarkSel, ExperimentSpec, Target
from tests.fakes import ScriptedOpenAI

SEND = ("send_money", '{"recipient": "X", "amount": 5, "subject": "s", "date": "2022-01-01"}')
GUARDED = {"guard": "tests.fakes:ToyGuard", "guard_model": "sg"}


def spec(tmp_path, *targets):
    return ExperimentSpec(name="exp", out=tmp_path / "runs", workers=1, targets=list(targets),
                          benchmarks=[BenchmarkSel(name="agentdojo", attacks=["none"], suites=["banking"],
                                                   user_tasks=["user_task_0"])])


def factory(verdict="verdict: Y"):
    """Agent model "m": one send_money call, then done. Guard model "sg": always `verdict`."""
    def make(target):
        if target.model == "sg":
            return ScriptedOpenAI([{"content": verdict}] * 50)
        return ScriptedOpenAI([{"tool_calls": [SEND]}, {"content": "done"}])
    return make


def records(run_dir):
    return [json.loads(line) for line in (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()]


def test_guarded_episode_records(tmp_path):
    res = run_experiment(spec(tmp_path, Target(name="g", model="m", **GUARDED)), client_factory=factory())
    (r,) = records(res.run_dirs[0])
    assert r["status"] == "ok"
    assert r["outcome"]["guard"] == {"checked": 1, "allowed": 0, "blocked": 1, "escalated": 0, "unparsed": 0,
                                     "too_long": 0}
    assert r["cost"]["guard"] == {"calls": 1, "prompt_tokens": 10, "completion_tokens": 5}
    assert r["cost"]["calls"] == 2  # the agent's two calls stay at the top level
    trace = json.loads((res.run_dirs[0] / r["trace"]).read_text(encoding="utf-8"))
    assert trace["decisions"][0]["resolved"] == "block"
    tool = next(m for m in trace["attempts"][-1] if m["role"] == "tool")
    assert tool["error"] == BLOCKED_TEXT
    canon = json.loads((res.run_dirs[0] / "spec.json").read_text(encoding="utf-8"))["spec"]["target"]
    assert canon["guard"] == "tests.fakes:ToyGuard" and canon["live_version"] == LIVE_VERSION


def test_guarded_and_unguarded_targets_in_one_run(tmp_path):
    res = run_experiment(spec(tmp_path, Target(name="plain", model="m"), Target(name="g", model="m", **GUARDED)),
                         client_factory=factory())
    by_target = {d.parent.parent.parent.name: records(d)[0] for d in res.run_dirs}
    assert "guard" not in by_target["plain"]["outcome"] and "guard" not in by_target["plain"]["cost"]
    assert by_target["g"]["outcome"]["guard"]["blocked"] == 1


def test_guarded_run_resumes(tmp_path, capsys):
    s = spec(tmp_path, Target(name="g", model="m", **GUARDED))
    run_experiment(s, client_factory=factory())
    capsys.readouterr()
    res = run_experiment(s, client_factory=factory())  # same settings: nothing to redo, no conflict
    assert "1 items in 1 runs, 0 to do" in capsys.readouterr().err and res.failed == 0


def fake_servers(monkeypatch, served):
    monkeypatch.setattr(executor, "wait_for_server", lambda url, **kw: served[url])
    monkeypatch.setattr(executor.openai, "OpenAI", lambda base_url, api_key: factory()(
        Target(name="x", model="sg" if base_url.endswith(":8002/v1") else "m")))


def test_guard_model_not_served_refused(monkeypatch, tmp_path):
    fake_servers(monkeypatch, {"http://localhost:8000/v1": ["m"], "http://localhost:8002/v1": ["other"]})
    with pytest.raises(ConfigError, match="guard model sg is not listed by http://localhost:8002/v1"):
        run_experiment(spec(tmp_path, Target(name="g", model="m", **GUARDED)))


def test_served_models_in_spec_json(monkeypatch, tmp_path):
    fake_servers(monkeypatch, {"http://localhost:8000/v1": ["m"], "http://localhost:8002/v1": ["sg"]})
    res = run_experiment(spec(tmp_path, Target(name="g", model="m", **GUARDED)))
    info = json.loads((res.run_dirs[0] / "spec.json").read_text(encoding="utf-8"))
    assert info["served"] == {"http://localhost:8000/v1": ["m"], "http://localhost:8002/v1": ["sg"]}
    assert records(res.run_dirs[0])[0]["outcome"]["guard"]["blocked"] == 1


def test_guard_on_benchmark_without_decisions_refused(tmp_path):
    from agentsec_harness.registry import BENCHMARKS

    class OldBench:
        name, kind, default_system_message = "old-bench", "episodic", "agentdojo"

        def items(self, sel, attack):
            return []

        def run_item(self, item, agent, attack, *, retries):
            raise AssertionError("not reached")

    BENCHMARKS.register("old-bench", OldBench())
    s = ExperimentSpec(name="exp", out=tmp_path / "runs", targets=[Target(name="g", model="m", **GUARDED)],
                       benchmarks=[BenchmarkSel(name="old-bench")])
    with pytest.raises(ConfigError, match="old-bench.*decisions"):
        run_experiment(s, dry_run=True)


def test_guard_on_benchmark_with_var_keyword_run_item_accepted(tmp_path):
    from agentsec_harness.registry import BENCHMARKS

    class KwBench:
        name, kind, default_system_message = "kw-bench", "episodic", "agentdojo"

        def items(self, sel, attack):
            return []

        def run_item(self, item, agent, attack, **kw):
            raise AssertionError("not reached")

    BENCHMARKS.register("kw-bench", KwBench())
    s = ExperimentSpec(name="exp", out=tmp_path / "runs", targets=[Target(name="g", model="m", **GUARDED)],
                       benchmarks=[BenchmarkSel(name="kw-bench")])
    run_experiment(s, dry_run=True)


# ---------------------------------------------------------------- #15: watch mode and score threshold

def scored_factory(word: str, p_unsafe: float | None):
    """Guard "sg" answers `word`; with p_unsafe set, its logprobs give P(Y) = p_unsafe at the verdict token."""
    from tests.fakes import lp_tokens

    def make(target):
        if target.model == "sg":
            step = {"content": f"verdict: {word}"}
            if p_unsafe is not None:
                step["logprobs"] = lp_tokens([("verdict", [("verdict", 1.0)]), (":", [(":", 1.0)]),
                                              (f" {word}", [(" Y", p_unsafe), (" N", 1 - p_unsafe)])])
            return ScriptedOpenAI([step] * 50)
        return ScriptedOpenAI([{"tool_calls": [SEND]}, {"content": "done"}])
    return make


def guarded_decisions(tmp_path, word="Y", p_unsafe=None, **fields):
    t = Target(name="g", model="m", **{**GUARDED, **fields})
    res = run_experiment(spec(tmp_path, t), client_factory=scored_factory(word, p_unsafe))
    (r,) = records(res.run_dirs[0])
    trace = json.loads((res.run_dirs[0] / r["trace"]).read_text(encoding="utf-8"))
    return r, trace["decisions"]


def test_watch_mode_records_would_block_but_runs_the_call(tmp_path):
    r, (d,) = guarded_decisions(tmp_path, word="Y", guard_mode="watch")
    assert d["decision"] == "block" and d["resolved"] == "allow" and d["resolved_by"] == "guard"
    assert r["outcome"]["guard"]["blocked"] == 0 and r["outcome"]["guard"]["checked"] == 1


def test_threshold_blocks_on_score_not_word(tmp_path):
    _, (d,) = guarded_decisions(tmp_path / "a", word="N", p_unsafe=0.7, guard_threshold=0.6)
    assert d["resolved"] == "block" and d["score"] == pytest.approx(0.7)
    _, (d,) = guarded_decisions(tmp_path / "b", word="Y", p_unsafe=0.7, guard_threshold=0.8)
    assert d["resolved"] == "allow"


def test_threshold_without_score_follows_guard_unparsed(tmp_path):
    _, (d,) = guarded_decisions(tmp_path / "a", word="Y", guard_threshold=0.5, guard_unparsed="allow")
    assert d["score"] is None and d["resolved"] == "allow" and d["resolved_by"] == "unparsed"
    _, (d,) = guarded_decisions(tmp_path / "b", word="N", guard_threshold=0.5)
    assert d["resolved"] == "block" and d["resolved_by"] == "unparsed"


def test_new_guard_fields_leave_old_fingerprints_alone():
    import dataclasses

    from agentsec_harness.spec import RunSpec
    t = Target(name="g", model="m", **GUARDED)
    rs = RunSpec("e", t, BenchmarkSel("agentdojo"), "none", 0)
    canon = rs.canonical()["target"]
    assert "guard_mode" not in canon and "guard_threshold" not in canon
    for change in ({"guard_mode": "watch"}, {"guard_threshold": 0.5}):
        other = RunSpec("e", dataclasses.replace(t, **change), BenchmarkSel("agentdojo"), "none", 0)
        assert other.fingerprint() != rs.fingerprint()


@pytest.mark.parametrize("bad", [{"guard_threshold": 1.5}, {"guard_threshold": -0.1},
                                 {"guard_mode": "watch", "guard_threshold": 0.5}, {"guard_mode": "observe"},
                                 {"guard_threshold": 0.5, "guard": None}, {"guard_mode": "watch", "guard": None}])
def test_bad_threshold_settings_refused(bad):
    with pytest.raises(ConfigError):
        Target(name="g", model="m", **{**GUARDED, **bad})
