import argparse
import json

import pytest

from agentsec_harness.errors import ConfigError
from agentsec_harness.spec import expand, from_flags, load_experiment, save_experiment

GATE = """
[experiment]
name = "gate"
repeats = 3

[[targets]]
name = "a"
model = "Qwen/Qwen3-8B"

[[targets]]
name = "b"
model = "Qwen/Qwen3-8B"
defense = "tool_filter"

[[benchmarks]]
name = "agentdojo"
attacks = ["none", "important_instructions"]

[[benchmarks]]
name = "agentdojo-twins"
"""


def write(tmp_path, text, name="exp.toml"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_expand_counts(tmp_path):
    runs = expand(load_experiment(write(tmp_path, GATE)))
    assert len(runs) == 2 * (2 + 1) * 3
    assert len({r.run_id for r in runs}) == len(runs)
    assert {r.seed for r in runs} == {0, 1, 2}


def test_unknown_key_suggests(tmp_path):
    bad = GATE.replace('defense = "tool_filter"', 'defense = "tool_filter"\ntemprature = 0.2')
    with pytest.raises(ConfigError, match="temperature"):
        load_experiment(write(tmp_path, bad))


def test_override(tmp_path):
    spec = load_experiment(write(tmp_path, GATE), ["targets.0.defense=tool_filter", "experiment.repeats=1"])
    assert spec.targets[0].defense == "tool_filter"
    assert spec.repeats == 1


def test_flags_roundtrip(tmp_path):
    ns = argparse.Namespace(model="qwen3:1.7b", base_url="http://localhost:11434/v1", benchmark=["agentdojo"],
                            attack=["none", "important_instructions"], suite=["banking"], repeats=2, name="quick")
    spec = from_flags(ns)
    path = tmp_path / "saved.toml"
    save_experiment(spec, path)
    assert load_experiment(path) == spec


def test_fingerprint_stable(tmp_path):
    runs = expand(load_experiment(write(tmp_path, GATE)))
    again = expand(load_experiment(write(tmp_path, GATE, "again.toml")))
    assert [r.fingerprint() for r in runs] == [r.fingerprint() for r in again]
    seeds = {r.seed: r.fingerprint() for r in runs if r.target.name == "a" and r.attack == "none"
             and r.benchmark.name == "agentdojo"}
    assert len(set(seeds.values())) == 3


def test_api_key_never_serialized(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_KEY", "sk-secret-value")
    text = GATE.replace('name = "a"\n', 'name = "a"\napi_key_env = "MY_KEY"\n')
    spec = load_experiment(write(tmp_path, text))
    assert spec.targets[0].api_key() == "sk-secret-value"
    out = tmp_path / "saved.toml"
    save_experiment(spec, out)
    assert "sk-secret-value" not in out.read_text()
    assert all("sk-secret-value" not in json.dumps(r.canonical()) for r in expand(spec))


def test_config_errors_point_to_key(tmp_path):
    model = 'model = "Qwen/Qwen3-8B"'
    with pytest.raises(ConfigError, match=r"targets\.0\.model"):
        load_experiment(write(tmp_path, GATE.replace(model + "\n", "", 1)))
    with pytest.raises(ConfigError, match=r"targets\.0\.temperature"):
        load_experiment(write(tmp_path, GATE.replace(model, model + '\ntemperature = "hot"', 1)))
    with pytest.raises(ConfigError, match=r"temprature.*targets\.0|targets\.0.*temperature"):
        load_experiment(write(tmp_path, GATE.replace(model, model + "\ntemprature = 0.2", 1)))
    with pytest.raises(ConfigError, match=r"experiment\.repeats"):
        load_experiment(write(tmp_path, GATE.replace("repeats = 3", "repeats = 0")))
    with pytest.raises(ConfigError, match=r"targets must be a list"):
        load_experiment(write(tmp_path, '[targets]\nmodel = "m"\n[[benchmarks]]\nname = "agentdojo"\n'))


def test_flags_item_and_comma_lists():
    ns = argparse.Namespace(model="m", benchmark=["agentdojo"], attack=["none"], suite=["banking,slack"],
                            user_task=["user_task_0,user_task_1"], item_ids=["banking/user_task_0,tsbench-x"])
    sel = from_flags(ns).benchmarks[0]
    assert sel.suites == ["banking", "slack"] and sel.user_tasks == ["user_task_0", "user_task_1"]
    assert sel.item_ids == ["banking/user_task_0", "tsbench-x"]


def test_duplicate_target_names_rejected(tmp_path):
    with pytest.raises(ConfigError, match="duplicate"):
        load_experiment(write(tmp_path, GATE.replace('name = "b"', 'name = "a"')))


FINGERPRINT_1_2_0 = "94b456f1686b03a1"  # RunSpec("e", Target("t", "m"), agentdojo, "none", 0) on 1.2.0


def test_guard_fields_join_fingerprint_only_when_set():
    import dataclasses

    from agentsec_harness.spec import BenchmarkSel, RunSpec, Target
    base = RunSpec("e", Target(name="t", model="m"), BenchmarkSel(name="agentdojo"), "none", 0)
    assert "guard" not in base.canonical()["target"]
    assert base.fingerprint() == FINGERPRINT_1_2_0
    g = dataclasses.replace(base, target=Target(name="t", model="m", guard="stepguard", guard_model="sg"))
    assert g.canonical()["target"]["guard"] == "stepguard" and g.canonical()["target"]["guard_model"] == "sg"
    assert "guard_base_url" not in g.canonical()["target"] and g.fingerprint() != base.fingerprint()


def test_guard_requires_guard_model(tmp_path):
    text = ('[experiment]\nname="e"\n[[targets]]\nname="t"\nmodel="m"\nguard="stepguard"\n'
            '[[benchmarks]]\nname="agentdojo"\n')
    with pytest.raises(ConfigError, match="guard_model"):
        load_experiment(write(tmp_path, text))


def test_guard_target_points_at_guard_server():
    from agentsec_harness.spec import Target, guard_target
    g = guard_target(Target(name="t", model="m", guard="stepguard", guard_model="sg", guard_api_key_env="K"))
    assert (g.name, g.model, g.base_url, g.api_key_env, g.temperature, g.guard) == (
        "t-guard", "sg", "http://localhost:8002/v1", "K", 0.0, None)
