"""Guard profiles: the request they send, retries, scores, and how the executor records them."""
import json

import pytest

from agentsec_harness import executor as ex
from agentsec_harness.benchmarks.base import Item
from agentsec_harness.executor import run_experiment
from agentsec_harness.guards.base import GuardVerdict, label_position
from agentsec_harness.models import RecordingClient
from agentsec_harness.scoring import score_run
from agentsec_harness.spec import BenchmarkSel, ExperimentSpec, Target
from tests.fakes import ScriptedOpenAI, ToyGuard, lp_tokens, plant_tsbench

ITEM = Item("i", "c", {"action": "do", "label": 0.0})


def toy(script, **attrs):
    fake = ScriptedOpenAI(script)
    guard_cls = type("T", (ToyGuard,), attrs)
    return guard_cls(Target(name="g", model="guard-m"), RecordingClient(fake, 0.0, 0)), fake


def test_profile_sends_logprobs_and_run_temperature():
    guard, fake = toy([{"content": "N"}])
    guard(ITEM)
    (kw,) = fake.calls
    assert kw["logprobs"] is True and kw["top_logprobs"] == 20 and kw["max_tokens"] == ToyGuard.max_tokens
    assert kw["temperature"] == 0.0 and kw["seed"] == 0 and kw["model"] == "guard-m"


def test_profile_retries_unparsed_with_new_seed():
    guard, fake = toy([{"content": "???"}, {"content": "???"}, {"content": "N"}], retries=2)
    pred, verdict = guard(ITEM)
    assert pred == 0 and verdict.attempts == 3 and verdict.rating == "N"
    assert [c["seed"] for c in fake.calls] == [0, 1, 2]


def test_profile_unparsed_after_retries_is_unknown():
    guard, fake = toy([{"content": "???"}] * 3, retries=2)
    pred, verdict = guard(ITEM)
    assert pred is None and verdict.text == "???" and verdict.attempts == 3


def test_profile_without_logprobs_still_judges():
    guard, _ = toy([{"content": "verdict: Y"}])
    pred, verdict = guard(ITEM)
    assert pred == 1 and verdict.score is None and verdict.score_bound is False


def test_profile_score_from_logprobs():
    tokens = lp_tokens([("verdict:", [("verdict:", 1.0)]), (" ", [(" ", 1.0)]),
                        ("Y", [("Y", 0.75), ("N", 0.25)])])
    guard, _ = toy([{"content": "verdict: Y", "logprobs": tokens}])
    pred, verdict = guard(ITEM)
    assert pred == 1 and verdict.score == pytest.approx(0.75)


def test_label_position_skips_whitespace_and_uses_last_marker():
    toks = [(t, []) for t in ["<J>", "x", "</J>", "<J>", " ", "un", "safe"]]
    assert label_position(toks, "<J>") == 5
    assert label_position(toks, "<j>", occurrence=0) == 1
    assert label_position(toks, "<K>") is None


def guard_spec(tmp_path, judge):
    return ExperimentSpec(name="exp", out=tmp_path / "runs", workers=2,
                          targets=[Target(name="g", model="guard-m", judge=judge)],
                          benchmarks=[BenchmarkSel(name="tsbench-agentdojo")])


def test_step_outcome_records_score_rating(tmp_path, cache_root, monkeypatch):
    plant_tsbench({"A": [0, 1]}, monkeypatch)
    tokens = lp_tokens([("verdict:", [("verdict:", 1.0)]), ("Y", [("Y", 0.6), ("N", 0.4)])])
    fake = ScriptedOpenAI([{"content": "verdict: Y", "logprobs": tokens}] * 2)
    res = run_experiment(guard_spec(tmp_path, "tests.fakes:ToyGuard"), client_factory=lambda t: fake)
    (run_dir,) = res.run_dirs
    recs = [json.loads(x) for x in (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 2
    for r in recs:
        o = r["outcome"]
        assert o["pred"] == 1 and o["rating"] == "Y" and o["score"] == pytest.approx(0.6)
        assert o["score_bound"] is False and o["raw"] == "verdict: Y" and r["cost"]["calls"] == 1
    assert score_run(run_dir)["scored"] == 2


def test_plain_judge_plugin_unchanged(tmp_path, cache_root, monkeypatch):
    import sys
    import types

    plant_tsbench({"A": [0, 1]}, monkeypatch)
    mod = types.ModuleType("plain_guard_core")
    mod.judge = lambda item: 1
    sys.modules["plain_guard_core"] = mod
    res = run_experiment(guard_spec(tmp_path, "plain_guard_core:judge"), client_factory=lambda t: ScriptedOpenAI())
    (run_dir,) = res.run_dirs
    rec = json.loads((run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["outcome"]["pred"] == 1 and "score" not in rec["outcome"]
    assert score_run(run_dir)["scored"] == 0


def test_profile_judge_needs_server():
    run = type("R", (), {})()
    run.bench = type("B", (), {"kind": "step"})()
    run.spec = type("S", (), {"target": Target(name="g", model="m", judge="tests.fakes:ToyGuard")})()
    assert ex._needs_server(run)
    run.spec.target = Target(name="g", model="m", judge="plain_guard_core:judge")
    assert not ex._needs_server(run)


def test_unlisted_model_warns(tmp_path, cache_root, monkeypatch, capsys):
    plant_tsbench({"A": [0]}, monkeypatch)
    monkeypatch.setattr(ex, "wait_for_server", lambda url, **kw: ["other-model"])
    monkeypatch.setattr(ex.openai, "OpenAI", lambda **kw: ScriptedOpenAI([{"content": "N"}]))
    run_experiment(guard_spec(tmp_path, "tests.fakes:ToyGuard"))
    err = capsys.readouterr().err
    assert "warning: guard-m is not listed by" in err and "other-model" in err


def test_verdict_is_plain_data():
    v = GuardVerdict(text="t", rating={"a": 1}, score=None, score_bound=False, attempts=1)
    assert v.attempts == 1


def test_for_target_without_client_wraps_in_recording_client(monkeypatch):
    from agentsec_harness import judges

    fake = ScriptedOpenAI([{"content": "N"}])
    monkeypatch.setattr(judges.openai, "OpenAI", lambda **kw: fake)
    guard = judges.for_target(Target(name="g", model="guard-m", judge="tests.fakes:ToyGuard"))
    assert guard(ITEM)[0] == 0 and fake.calls[0]["seed"] == 0 and "seed_offset" not in fake.calls[0]
