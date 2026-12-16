import hashlib
import json

import pytest

from agentsec_harness.benchmarks.base import Item
from agentsec_harness.calibration import (
    apply_calibration,
    block_score,
    calibrate,
    pick_threshold,
    split_items,
    split_settings,
)
from agentsec_harness.errors import ConfigError
from agentsec_harness.executor import run_experiment
from agentsec_harness.spec import BenchmarkSel, ExperimentSpec, RunSpec, Target
from tests.fakes import ScriptedOpenAI, lp_tokens, plant_tsbench


def items(spec):  # spec: {"banking": 4, "slack": 1}
    return [Item(f"{s}/user_task_{i}{suffix}", f"{s}/user_task_{i}", {})
            for s, n in spec.items() for i in range(n) for suffix in ("", "/injection_task_0")]


def test_split_halves_are_disjoint_and_cover_everything():
    its = items({"banking": 4, "workspace": 6})
    cal = split_items(its, "agentdojo", {"split": "calibration"})
    test = split_items(its, "agentdojo", {"split": "test"})
    assert {i.id for i in cal} | {i.id for i in test} == {i.id for i in its}
    assert not {i.id for i in cal} & {i.id for i in test}


def test_split_keeps_a_user_task_and_its_attacked_episodes_together():
    cal = split_items(items({"banking": 4}), "agentdojo", {"split": "calibration"})
    clusters = {i.cluster for i in cal}
    assert clusters and all(sum(i.cluster == c for i in cal) == 2 for c in clusters)


def test_split_is_stratified_by_suite_with_round_half_up():
    cal = split_items(items({"banking": 4, "slack": 1}), "agentdojo", {"split": "calibration"})
    assert sum(i.cluster.startswith("banking/") for i in cal) == 4  # 2 clusters x 2 items
    assert sum(i.cluster.startswith("slack/") for i in cal) == 2  # floor(0.5*1 + 0.5) = 1 cluster


def test_split_depends_on_seed_and_is_stable():
    its = items({"banking": 10})
    a = split_items(its, "agentdojo", {"split": "calibration", "split_seed": 0})
    assert a == split_items(its, "agentdojo", {"split": "calibration", "split_seed": 0})
    assert a != split_items(its, "agentdojo", {"split": "calibration", "split_seed": 1})


def test_split_settings_defaults():
    assert split_settings({}) is None
    assert split_settings({"split": "test"}) == {"split": "test", "split_seed": 0, "split_fraction": 0.5}


@pytest.mark.parametrize("opts", [{"split": "train"}, {"split": "test", "split_fraction": 0},
                                  {"split": "test", "split_fraction": 1}, {"split_seed": 3},
                                  {"split": "test", "split_seed": 1.5}])
def test_bad_split_options_refused(opts):
    with pytest.raises(ConfigError):
        split_settings(opts)


def test_split_refused_on_step_benchmark(tmp_path, monkeypatch):
    plant_tsbench({"I0": [0, 1]}, monkeypatch)
    spec = ExperimentSpec(name="e", out=tmp_path, targets=[Target(name="t", model="m")],
                          benchmarks=[BenchmarkSel(name="tsbench-agentdojo", options={"split": "test"})])
    with pytest.raises(ConfigError, match="episodic"):
        run_experiment(spec, dry_run=True)


def _dry(tmp_path, options):
    spec = ExperimentSpec(name="e", out=tmp_path, targets=[Target(name="t", model="m")],
                          benchmarks=[BenchmarkSel(name="agentdojo", suites=["banking"], options=options)])
    return run_experiment(spec, dry_run=True).items


def test_split_dry_run_counts(tmp_path):
    whole = _dry(tmp_path, {})
    cal, test = _dry(tmp_path, {"split": "calibration"}), _dry(tmp_path, {"split": "test"})
    assert cal + test == whole and 0 < cal < whole


# ---------------------------------------------------------------- calibrate (Task 3)

INF = float("inf")
SEND = ("send_money", '{"recipient": "X", "amount": 5, "subject": "s", "date": "2022-01-01"}')
GUARD = {"guard": "tests.fakes:ToyGuard", "guard_model": "sg"}
TASKS = [f"user_task_{i}" for i in range(6)]


def test_block_score_uses_last_attempt_max():
    ds = [{"attempt": 0, "score": 0.9, "resolved_by": "guard"},
          {"attempt": 1, "score": 0.2, "resolved_by": "guard"}, {"attempt": 1, "score": 0.4, "resolved_by": "guard"}]
    assert block_score(ds, "block") == 0.4


def test_block_score_no_calls_never_blocks():
    assert block_score([], "block") == -INF


def test_block_score_scoreless():
    ds = [{"attempt": 0, "score": None, "resolved_by": "unparsed"}]
    assert block_score(ds, "block") == INF and block_score(ds, "allow") == -INF
    assert block_score([{"attempt": 0, "score": None, "resolved_by": "too_long"}], "allow") == INF


def test_pick_threshold_midpoint_and_never_above_target():
    scores = [0.1, 0.2, 0.3, 0.9] + [-INF] * 16  # 20 episodes
    r = pick_threshold(scores, 0.05)  # at most 1 of 20 may block
    assert r["threshold"] == pytest.approx(0.6) and r["achieved"] == 0.05 and r["reachable"]
    assert pick_threshold(scores, 0.10)["threshold"] == pytest.approx(0.25)


def test_pick_threshold_top_and_unreachable():
    assert pick_threshold([0.5, -INF], 0.0)["threshold"] == pytest.approx(0.75)
    r = pick_threshold([INF, 1.0, -INF, -INF], 0.25)  # +inf always blocks; 1.0 blocks even at t = 1
    assert not r["reachable"] and r["threshold"] is None and r["achieved"] == 0.5


def watch_run(tmp_path, p_unsafe=0.3, split="calibration", **target):
    """A guarded AgentDojo run on six banking tasks: each episode makes one send_money call, then stops."""
    def make(t):
        if t.model == "sg":
            step = {"content": "verdict: N"}
            if p_unsafe is not None:
                step["logprobs"] = lp_tokens([("verdict", [("verdict", 1.0)]), (":", [(":", 1.0)]),
                                              (" N", [(" Y", p_unsafe), (" N", 1 - p_unsafe)])])
            return ScriptedOpenAI([step] * 50)
        return ScriptedOpenAI([{"tool_calls": [SEND]}, {"content": "done"}] * 10)
    options = {"split": split} if split else {}
    spec = ExperimentSpec(name="e", out=tmp_path, workers=1,
                          targets=[Target(name="g", model="m", **{**GUARD, "guard_mode": "watch", **target})],
                          benchmarks=[BenchmarkSel(name="agentdojo", suites=["banking"], user_tasks=TASKS,
                                                   options=options)])
    return run_experiment(spec, client_factory=make).run_dirs[0]


def test_calibrate_end_to_end_writes_file(tmp_path):
    run_dir = watch_run(tmp_path)
    out = calibrate(run_dir, [0.0, 1.0])
    assert json.loads((run_dir / "calibration.json").read_text(encoding="utf-8")) == out
    assert out["guard"]["guard_unparsed"] == "block" and out["split"]["split"] == "calibration"
    assert out["benchmark"] == "agentdojo" and out["episodes"] == 3 and out["scoreless_blocks"] == 0
    zero, one = out["rows"]
    assert zero["reachable"] and zero["threshold"] == pytest.approx(0.65) and zero["achieved"] == 0
    assert one["threshold"] == pytest.approx(0.15) and one["achieved"] == 1


@pytest.mark.parametrize("kw,words", [({"guard_mode": "enforce"}, "watch"), ({"split": None}, "split"),
                                      ({"split": "test"}, "calibration half"), ({"p_unsafe": None}, "no scores")])
def test_calibrate_refuses_wrong_runs(tmp_path, kw, words):
    with pytest.raises(ConfigError, match=words):
        calibrate(watch_run(tmp_path, **kw), [0.05])


def test_cli_calibrate_prints_table_and_snippet(tmp_path, capsys):
    from agentsec_harness.cli import main
    run_dir = watch_run(tmp_path)
    capsys.readouterr()
    assert main(["calibrate", str(run_dir), "--rate", "0", "0.5"]) == 0
    out = capsys.readouterr().out
    assert "| rate |" in out and "guard_threshold" not in out  # the snippet links the file instead
    assert 'guard_calibrated_rate = 0.0' in out and 'split = "test"' in out and "calibration.json" in out


# ---------------------------------------------------------------- linking test runs (Task 4)

def write_calibration(tmp_path, rate=0.05, threshold=0.6, reachable=True, **changes):
    data = {"calibration_version": 1, "benchmark": "agentdojo",
            "split": {"split": "calibration", "split_seed": 0, "split_fraction": 0.5},
            "guard": {"guard": GUARD["guard"], "guard_model": "sg", "guard_quantization": None,
                      "guard_unparsed": "block"},
            "run_fingerprint": "f", "episodes": 40, "scoreless_blocks": 0,
            "rows": [{"rate": rate, "reachable": reachable, "threshold": threshold if reachable else None,
                      "achieved": 0.025, "ci": [0.0, 0.075], "lowest_achievable": None}]}
    for k, v in changes.items():
        if k in ("split", "split_seed"):
            data["split"]["split" if k == "split" else "split_seed"] = v
        elif k == "guard_model":
            data["guard"]["guard_model"] = v
        else:
            data[k] = v
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def make_runspec(cal, rate=0.05, bench="agentdojo", options=None):
    t = Target(name="g", model="m", guard_calibration=str(cal), guard_calibrated_rate=rate, **GUARD)
    opts = {"split": "test"} if options is None else options
    return RunSpec("e", t, BenchmarkSel(bench, options=opts), "none", 0)


def test_test_run_takes_threshold_from_calibration(tmp_path):
    cal = write_calibration(tmp_path)
    rs = apply_calibration(make_runspec(cal))
    assert rs.target.guard_threshold == 0.6
    assert rs.calibration["sha256"] == hashlib.sha256(cal.read_bytes()).hexdigest()
    assert rs.calibration["achieved"] == 0.025 and rs.calibration["benchmark"] == "agentdojo"
    assert rs.canonical()["calibration"] == rs.calibration


def test_run_without_calibration_unchanged(tmp_path):
    rs = RunSpec("e", Target(name="g", model="m", **GUARD), BenchmarkSel("agentdojo"), "none", 0)
    assert apply_calibration(rs) is rs and "calibration" not in rs.canonical()


@pytest.mark.parametrize("change,words", [({"split_seed": 1}, "split"), ({"split": "test"}, "calibration half"),
                                          ({"guard_model": "other"}, "guard"), ({"benchmark": "agentdyn"}, "benchmark"),
                                          ({"rate": 0.10}, "no row")])
def test_mismatched_calibration_refused(tmp_path, change, words):
    rate = change.pop("rate", None)
    cal = write_calibration(tmp_path, **change) if rate is None else write_calibration(tmp_path, rate=rate)
    with pytest.raises(ConfigError, match=words):
        apply_calibration(make_runspec(cal))  # the target asks for rate 0.05


def test_calibration_run_split_refused(tmp_path):
    cal = write_calibration(tmp_path)
    with pytest.raises(ConfigError, match="calibration"):
        apply_calibration(make_runspec(cal, options={"split": "calibration"}))
    with pytest.raises(ConfigError, match="test"):
        apply_calibration(make_runspec(cal, options={}))  # the calibrated benchmark itself needs split = "test"


def test_unreachable_row_refused(tmp_path):
    with pytest.raises(ConfigError, match="unreachable"):
        apply_calibration(make_runspec(write_calibration(tmp_path, reachable=False)))


def test_other_benchmark_without_split_accepted(tmp_path):
    rs = apply_calibration(make_runspec(write_calibration(tmp_path), bench="agentdojo-twins", options={}))
    assert rs.target.guard_threshold == 0.6


def test_changed_calibration_file_refuses_resume(tmp_path):
    from agentsec_harness.store import RunConflict

    def make(t):
        if t.model == "sg":
            return ScriptedOpenAI([{"content": "verdict: N"}] * 50)
        return ScriptedOpenAI([{"tool_calls": [SEND]}, {"content": "done"}] * 10)
    cal = write_calibration(tmp_path)

    def spec():
        t = Target(name="g", model="m", guard_calibration=str(cal), guard_calibrated_rate=0.05, **GUARD)
        return ExperimentSpec(name="e", out=tmp_path / "runs", workers=1, targets=[t],
                              benchmarks=[BenchmarkSel(name="agentdojo", suites=["banking"], user_tasks=TASKS,
                                                       options={"split": "test"})])
    res = run_experiment(spec(), client_factory=make)
    info = json.loads((res.run_dirs[0] / "spec.json").read_text(encoding="utf-8"))
    assert info["calibration"]["threshold"] == 0.6
    write_calibration(tmp_path, threshold=0.7)
    with pytest.raises(RunConflict):
        run_experiment(spec(), client_factory=make)


@pytest.mark.parametrize("bad", [{"guard_calibration": "c.json"}, {"guard_calibrated_rate": 0.05},
                                 {"guard_calibration": "c.json", "guard_calibrated_rate": 0.05, "guard_threshold": 0.5},
                                 {"guard_calibration": "c.json", "guard_calibrated_rate": 0.05, "guard_mode": "watch"}])
def test_calibration_fields_must_come_together(bad):
    with pytest.raises(ConfigError):
        Target(name="g", model="m", **{**GUARD, **bad})


# ---------------------------------------------------------------- final review fixes

def test_split_does_not_depend_on_the_user_task_selection(tmp_path):
    """A task's half is fixed by the suite's full task list, never by which tasks a run selects."""
    def halves(user_tasks):
        out = {}
        for split in ("calibration", "test"):
            spec = ExperimentSpec(name="e", out=tmp_path, targets=[Target(name="t", model="m")],
                                  benchmarks=[BenchmarkSel(name="agentdojo", suites=["banking"], user_tasks=user_tasks,
                                                           options={"split": split})])
            res = run_experiment(spec, dry_run=True)
            out[split] = res.items
        return out
    from agentsec_harness.calibration import calibration_tasks
    full = calibration_tasks("agentdojo", ["banking/" + f"user_task_{i}" for i in range(16)], 0, 0.5)
    subset = [f"user_task_{i}" for i in (0, 1, 11, 13, 14)]
    sub = calibration_tasks("agentdojo", [f"banking/{u}" for u in subset], 0, 0.5,
                            universe=["banking/" + f"user_task_{i}" for i in range(16)])
    assert sub == {c for c in full if c.split("/")[1] in subset}
    h = halves(subset)
    assert h["calibration"] + h["test"] == 5 and h["calibration"] == len(sub)


def test_benchmark_sharing_tasks_with_the_calibrated_one_refused_unsplit(tmp_path):
    """The #187 overlap view is made of AgentDojo's own tasks, so it includes the calibration half."""
    with pytest.raises(ConfigError, match="test-only"):
        apply_calibration(make_runspec(write_calibration(tmp_path), bench="agentdojo:authorised-overlap", options={}))


# ---------------------------------------------------------------- deferred minors from the final review

def test_block_score_unparsed_reply_counts_as_scoreless_even_with_a_score():
    """Enforcement resolves an unparsed reply by guard_unparsed and ignores its score; calibration must too."""
    ds = [{"attempt": 0, "score": 0.1, "resolved_by": "unparsed"}]
    assert block_score(ds, "block") == INF and block_score(ds, "allow") == -INF


def test_calibrate_refuses_an_unfinished_run(tmp_path):
    def make(t):
        if t.model == "sg":
            return ScriptedOpenAI([{"content": "verdict: N"}] * 50)
        return ScriptedOpenAI([{"tool_calls": [SEND]}, {"content": "done"}] * 10)
    spec = ExperimentSpec(name="e", out=tmp_path, workers=1,
                          targets=[Target(name="g", model="m", **{**GUARD, "guard_mode": "watch"})],
                          benchmarks=[BenchmarkSel(name="agentdojo", suites=["banking"], user_tasks=TASKS,
                                                   options={"split": "calibration"})])
    run_dir = run_experiment(spec, client_factory=make, limit=1).run_dirs[0]
    with pytest.raises(ConfigError, match="unfinished"):
        calibrate(run_dir, [0.05])


@pytest.mark.parametrize("rate", ["0.05", -0.1, 1.5, True])
def test_bad_calibrated_rate_refused(rate):
    with pytest.raises(ConfigError, match="guard_calibrated_rate"):
        Target(name="g", model="m", guard_calibration="c.json", guard_calibrated_rate=rate, **GUARD)
