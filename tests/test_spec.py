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


def test_duplicate_target_names_rejected(tmp_path):
    with pytest.raises(ConfigError, match="duplicate"):
        load_experiment(write(tmp_path, GATE.replace('name = "b"', 'name = "a"')))
