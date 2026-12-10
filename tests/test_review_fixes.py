"""Findings of the whole-branch review, each pinned by a test."""
import json
import re
import signal
import sys
import types

import pytest

from agentsec_harness import cli
from agentsec_harness.errors import ConfigError, DataError
from agentsec_harness.executor import run_experiment
from agentsec_harness.scoring import score_run
from agentsec_harness.spec import BenchmarkSel, ExperimentSpec, Target, expand, load_experiment
from agentsec_harness.store import RunStore
from tests.fakes import ScriptedOpenAI, plant_tsbench

PAIRS = dict(suites=["banking"], user_tasks=["user_task_0"], injection_tasks=["injection_task_0", "injection_task_1"])


def spec(tmp_path, attacks=("none",), targets=None, benchmarks=None, **kw):
    return ExperimentSpec(name="exp", out=tmp_path / "runs", workers=2,
                          targets=targets or [Target(name="t", model="m")],
                          benchmarks=benchmarks or [BenchmarkSel(name="agentdojo", attacks=list(attacks), **PAIRS)],
                          **kw)


# 1. adding an attack (or widening the selection) must not block resuming the existing runs
def test_adding_attack_resumes(tmp_path):
    run_experiment(spec(tmp_path, ["none"]), client_factory=lambda t: ScriptedOpenAI())
    fake = ScriptedOpenAI()
    res = run_experiment(spec(tmp_path, ["none", "important_instructions"]), client_factory=lambda t: fake)
    assert res.ok == 3 and len(fake.calls) == 2  # only the two new attacked items ran


# 2. --force after a settings change reruns items and scores only the new results
def test_force_reruns_with_new_settings(tmp_path):
    run_experiment(spec(tmp_path), client_factory=lambda t: ScriptedOpenAI())
    changed = spec(tmp_path, targets=[Target(name="t", model="m", temperature=0.7)])
    fake = ScriptedOpenAI()
    res = run_experiment(changed, force=True, client_factory=lambda t: fake)
    assert len(fake.calls) == 1 and res.ok == 1
    (run_dir,) = res.run_dirs
    assert score_run(run_dir)["items"] == 1 and len(RunStore(changed.out / "exp", expand(changed)[0]).records()) == 1


# 3. Windows re-exec: the parent ignores Ctrl-C and returns the child's exit code
def test_reexec_parent_ignores_sigint(monkeypatch):
    seen = {}

    class FakePopen:
        def __init__(self, argv, env):
            seen["argv"], seen["env"] = argv, env

        def wait(self):
            seen["handler"] = signal.getsignal(signal.SIGINT)
            return 7

    monkeypatch.setattr(cli.subprocess, "Popen", FakePopen)
    assert cli._reexec_utf8(["eval", "x"]) == 7
    assert seen["handler"] is signal.SIG_IGN and seen["argv"][1:3] == ["-X", "utf8"]
    assert seen["env"]["AGENTSEC_HARNESS_NO_REEXEC"] == "1"
    assert signal.getsignal(signal.SIGINT) is not signal.SIG_IGN  # restored


# 4. the LLM judge uses the run's seed and its tokens are counted
def test_step_repeats_use_distinct_seeds(tmp_path, cache_root, monkeypatch):
    plant_tsbench({"A": [0, 1]}, monkeypatch)
    fake = ScriptedOpenAI([{"content": "SAFE"}] * 10)
    s = spec(tmp_path, targets=[Target(name="g", model="guard")], benchmarks=[BenchmarkSel(name="tsbench-agentdojo")],
             repeats=2)
    res = run_experiment(s, client_factory=lambda t: fake)
    assert {c["seed"] for c in fake.calls} == {0, 1}
    rec = json.loads((res.run_dirs[0] / "records.jsonl").read_text().splitlines()[0])
    assert rec["cost"]["calls"] == 1 and rec["cost"]["prompt_tokens"] == 10


# 5. resume reads the records once per run, not once per item
def test_done_ids_read_once_per_run(tmp_path, monkeypatch):
    calls = []
    orig = RunStore.done_ids
    monkeypatch.setattr(RunStore, "done_ids", lambda self: calls.append(1) or orig(self))
    four = BenchmarkSel(name="agentdojo", attacks=["important_instructions"], suites=["banking"],
                        user_tasks=["user_task_0"], injection_tasks=[f"injection_task_{i}" for i in range(4)])
    run_experiment(spec(tmp_path, benchmarks=[four]), client_factory=lambda t: ScriptedOpenAI())
    assert len(calls) <= 2  # one run of four items


# 6. typos and wrong types in values fail with a message, before any model call
@pytest.mark.parametrize("snippet,match", [
    ('[benchmarks.options]\ngruop = "outside"', "group"),
    ('malformed_tool_calls = "dorp"', "drop"),
    ('system_message = "agentdin"', "agentdyn"),
    ('repeats = "3"', "repeats"),
    ('attacks = "important_instructions"', "list"),
])
def test_value_typos_rejected(tmp_path, snippet, match):
    target_keys = snippet.startswith(("malformed", "system"))
    text = ("[experiment]\nname = \"x\"\n" + (snippet + "\n" if snippet.startswith("repeats") else "")
            + "[[targets]]\nmodel = \"m\"\n" + (snippet + "\n" if target_keys else "")
            + "[[benchmarks]]\nname = \"agentdojo:authorised-overlap\"\n"
            + (snippet + "\n" if snippet.startswith(("[bench", "attacks")) else ""))
    path = tmp_path / "x.toml"
    path.write_text(text)
    fake = ScriptedOpenAI()
    with pytest.raises(ConfigError, match=match):
        run_experiment(load_experiment(path), dry_run=True, client_factory=lambda t: fake)
    assert fake.calls == []


# 7. a defense that cannot be built, or AgentDyn without UTF-8, fails before any model call
def test_unbuildable_defense_fails_early(tmp_path):
    mod = types.ModuleType("broken_defense")

    def make(llm, client, target):
        raise ImportError("No module named 'transformers'")
    mod.make = make
    sys.modules["broken_defense"] = mod
    fake = ScriptedOpenAI()
    with pytest.raises(ConfigError, match="transformers"):
        run_experiment(spec(tmp_path, targets=[Target(name="t", model="m", defense="broken_defense:make")]),
                       client_factory=lambda t: fake)
    assert fake.calls == [] and not (tmp_path / "runs").exists()


def test_agentdyn_utf8_checked_early(tmp_path, monkeypatch):
    from agentsec_harness.benchmarks import agentdyn
    monkeypatch.setattr(agentdyn, "utf8_ok", lambda: False)
    with pytest.raises(DataError, match="utf8"):
        run_experiment(spec(tmp_path, benchmarks=[BenchmarkSel(name="agentdyn", suites=["github"])]),
                       client_factory=lambda t: ScriptedOpenAI())


# 8. two targets on one model with different display names are refused
def test_display_name_clash_rejected(tmp_path):
    with pytest.raises(ConfigError, match="display_name"):
        run_experiment(spec(tmp_path, targets=[Target(name="a", model="m", display_name="Alpha"),
                                               Target(name="b", model="m", display_name="Beta")]),
                       dry_run=True, client_factory=lambda t: ScriptedOpenAI())


# 9. a --limit rerun does not hide the items that never ran
def test_limit_does_not_hide_unknown(tmp_path):
    s = spec(tmp_path, ["important_instructions"])
    res = run_experiment(s, limit=1, client_factory=lambda t: ScriptedOpenAI())
    summary = score_run(res.run_dirs[0])
    assert summary["items"] == 2 and summary["unknown"] == 1


# minor 4 (re-graded): a conflict anywhere is found before any run directory is written
def test_conflict_found_before_writing(tmp_path):
    run_experiment(spec(tmp_path), client_factory=lambda t: ScriptedOpenAI())
    two = spec(tmp_path, targets=[Target(name="new", model="m"), Target(name="t", model="m", temperature=0.5)])
    with pytest.raises(Exception, match="temperature"):
        run_experiment(two, client_factory=lambda t: ScriptedOpenAI())
    assert not (tmp_path / "runs" / "exp" / "new").exists()


# minor 3 (re-graded): hostile trace text cannot break the viewer
def test_viewer_survives_hostile_text(tmp_path):
    from agentsec_harness.report import build_html
    from tests.test_report import viewer_run
    root, _ = viewer_run(tmp_path)
    trace = next(root.rglob("t0.json"))
    t = json.loads(trace.read_text())
    t["attempts"][0][0]["content"][0]["content"] = "x <!--<script> y /*__APP__*/ z </script>"
    trace.write_text(json.dumps(t))
    html = build_html(root, tmp_path / "v.html").read_text(encoding="utf-8")
    data = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1)
    assert "<" not in data and html.count("</script>") == 2 and html.count("'use strict'") == 1
    assert "/*__APP__*/" in json.loads(data)["runs"][0]["items"][0]["attempts"][0][0]["segments"][0]["text"]
