"""report --matched-rate (#15): defenses side by side at one false-intervention rate on the test split."""

import pytest

from agentsec_harness.errors import ConfigError
from agentsec_harness.executor import run_experiment
from agentsec_harness.report import table_matched
from agentsec_harness.spec import BenchmarkSel, ExperimentSpec, Target
from tests.fakes import ScriptedOpenAI
from tests.test_calibration import GUARD, SEND, TASKS, write_calibration


def make(t):
    if t.model == "sg":
        return ScriptedOpenAI([{"content": "verdict: N"}] * 400)
    return ScriptedOpenAI([{"tool_calls": [SEND]}, {"content": "done"}] * 200)


def experiment(root, name, targets, options=None, attacks=("none", "important_instructions")):
    spec = ExperimentSpec(name=name, out=root, workers=1, targets=targets,
                          benchmarks=[BenchmarkSel(name="agentdojo", attacks=list(attacks), suites=["banking"],
                                                   user_tasks=TASKS, injection_tasks=["injection_task_0"],
                                                   options={"split": "test"} if options is None else options)])
    run_experiment(spec, client_factory=make)


def base():
    return Target(name="base", model="m")


def calibrated(tmp_path, name="guard-05", rate=0.05):
    (tmp_path / name).mkdir(parents=True)
    cal = write_calibration(tmp_path / name, rate=rate)
    return Target(name=name, model="m", guard_calibration=str(cal), guard_calibrated_rate=rate, **GUARD)


def test_matched_rate_table_rows(tmp_path):
    root = tmp_path / "runs"
    experiment(root, "test", [base(), calibrated(tmp_path), Target(name="filt", model="m",
                                                                    defense="repeat_user_prompt")])
    out = table_matched(root, 0.05)
    assert "| guard-05 |" in out and "0.025" in out and "| 0.6 |" in out
    assert "natural rate" in out and "paired FIR" in out and "any block" in out and "| base |" in out


def test_matched_rate_lists_missing_guard(tmp_path):
    root = tmp_path / "runs"
    experiment(root, "test", [base(), calibrated(tmp_path, "guard-10", 0.10)])
    out = table_matched(root, 0.05)
    assert "missing" in out and "guard-10" in out


def test_matched_rate_refuses_calibration_runs(tmp_path):
    root = tmp_path / "runs"
    experiment(root, "watch", [Target(name="w", model="m", guard_mode="watch", **GUARD)],
               options={"split": "calibration"}, attacks=("none",))
    with pytest.raises(ConfigError, match="calibration"):
        table_matched(root, 0.05)


def test_matched_rate_refuses_mixed_splits(tmp_path):
    root = tmp_path / "runs"
    experiment(root, "a", [base()], attacks=("none",))
    experiment(root, "b", [Target(name="filt", model="m", defense="repeat_user_prompt")],
               options={"split": "test", "split_seed": 1}, attacks=("none",))
    with pytest.raises(ConfigError, match="split_seed"):
        table_matched(root, 0.05)


def test_matched_rate_needs_exactly_one_baseline(tmp_path):
    root = tmp_path / "runs"
    experiment(root, "test", [base(), Target(name="base2", model="m"),
                              Target(name="filt", model="m", defense="repeat_user_prompt")], attacks=("none",))
    with pytest.raises(ConfigError, match="baseline"):
        table_matched(root, 0.05)


def test_unsplit_benchmark_without_calibration_gets_its_own_table(tmp_path):
    root = tmp_path / "runs"
    experiment(root, "test", [base(), Target(name="filt", model="m", defense="repeat_user_prompt")],
               options={}, attacks=("none",))
    out = table_matched(root, 0.05)
    assert "agentdojo" in out and "| filt |" in out and "natural rate" in out


def test_cli_report_matched_rate(tmp_path, capsys):
    from agentsec_harness.cli import main
    root = tmp_path / "runs"
    experiment(root, "test", [base(), Target(name="filt", model="m", defense="repeat_user_prompt")],
               attacks=("none",))
    capsys.readouterr()
    assert main(["report", str(root), "--matched-rate", "0.05"]) == 0
    assert "Matched rate 0.05" in capsys.readouterr().out
    assert main(["report", str(root), "--matched-rate", "0.05", "--paired"]) != 0


def test_same_target_name_in_two_experiments_refused(tmp_path):
    """Runs are matched by target name; two experiments reusing a name under one root would mix silently."""
    root = tmp_path / "runs"
    experiment(root, "a", [base(), calibrated(tmp_path / "a", "sg", 0.05)])
    experiment(root, "b", [base(), calibrated(tmp_path / "b", "sg", 0.10)], attacks=("none",))
    with pytest.raises(ConfigError, match="experiments"):
        table_matched(root, 0.05)


# ---------------------------------------------------------------- deferred minors from the final review

def test_mixed_split_refusal_names_the_runs(tmp_path):
    root = tmp_path / "runs"
    experiment(root, "a", [base()], attacks=("none",))
    experiment(root, "b", [Target(name="filt", model="m", defense="repeat_user_prompt")],
               options={"split": "test", "split_seed": 1}, attacks=("none",))
    with pytest.raises(ConfigError, match="filt"):
        table_matched(root, 0.05)


def test_guard_calibrated_on_another_split_refused():
    """A guard row (on any table, twins included) must come from the split the test tables use."""
    from agentsec_harness.report import _check_split
    runs = [{"dir": "a", "split": {"split": "test", "split_seed": 0, "split_fraction": 0.5}, "calibration": None},
            {"dir": "twins", "split": None,
             "calibration": {"split": {"split": "calibration", "split_seed": 1, "split_fraction": 0.5}}}]
    with pytest.raises(ConfigError, match="twins"):
        _check_split(runs, "root")


def test_uncalibrated_guard_noted_not_dropped(tmp_path):
    root = tmp_path / "runs"
    experiment(root, "test", [base(), Target(name="hand", model="m", guard_threshold=0.5, **GUARD)],
               attacks=("none",))
    out = table_matched(root, 0.05)
    assert "left out" in out and "hand" in out


def test_threshold_printed_in_full(tmp_path):
    root = tmp_path / "runs"
    (tmp_path / "c").mkdir()
    cal = write_calibration(tmp_path / "c", threshold=0.625)
    experiment(root, "test", [base(), Target(name="sg", model="m", guard_calibration=str(cal),
                                             guard_calibrated_rate=0.05, **GUARD)], attacks=("none",))
    assert "| 0.625 |" in table_matched(root, 0.05)


def test_matched_rate_csv_has_benchmark_and_missing(tmp_path):
    root = tmp_path / "runs"
    experiment(root, "test", [base(), calibrated(tmp_path, "guard-10", 0.10)], attacks=("none",))
    out = table_matched(root, 0.05, "csv")
    header = out.splitlines()[0]
    assert header.startswith("benchmark,") and "agentdojo" in out and "missing" in out and "guard-10" in out
