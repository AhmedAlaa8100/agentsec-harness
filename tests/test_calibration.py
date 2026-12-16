import pytest

from agentsec_harness.benchmarks.base import Item
from agentsec_harness.calibration import split_items, split_settings
from agentsec_harness.errors import ConfigError
from agentsec_harness.executor import run_experiment
from agentsec_harness.spec import BenchmarkSel, ExperimentSpec, Target
from tests.fakes import plant_tsbench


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
