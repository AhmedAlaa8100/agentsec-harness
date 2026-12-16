from pathlib import Path

import pytest

from agentsec_harness.executor import run_experiment
from agentsec_harness.spec import expand, load_experiment
from tests.fakes import plant_tsbench

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
NAMES = ("quickstart", "gate", "agentdyn", "guards", "defenses-example", "repro-tsguard", "repro-stepguard",
         "step-attacks", "guarded-agentdojo", "calibrate-example", "matched-rate-example")


def test_bundled_configs_load():
    assert sorted(p.stem for p in CONFIGS.glob("*.toml")) == sorted(NAMES)
    for name in NAMES:
        assert expand(load_experiment(CONFIGS / f"{name}.toml"))


def test_quickstart_dry_run(tmp_path, cache_root, monkeypatch):
    plant_tsbench({f"I{n}": [0, 1] for n in range(20)}, monkeypatch)  # 40 steps; the config takes 20
    spec = load_experiment(CONFIGS / "quickstart.toml", [f"experiment.out={tmp_path.as_posix()}"])
    assert spec.targets[0].model == "qwen3:1.7b" and spec.targets[0].base_url == "http://localhost:11434/v1"
    counts = run_experiment(spec, dry_run=True).counts
    assert sorted(counts.values()) == [5, 20, 20]  # benign 5, attacked 5 x 4 = 20, guard steps 20


def test_limit_zero_needs_no_data(tmp_path, cache_root):
    spec = load_experiment(CONFIGS / "quickstart.toml", ["benchmarks.1.options.limit=0",
                                                         f"experiment.out={tmp_path.as_posix()}"])
    counts = run_experiment(spec, dry_run=True, offline=True).counts
    assert sum(counts.values()) == 25


def test_gate_expansion():
    runs = expand(load_experiment(CONFIGS / "gate.toml"))
    per = {}
    for r in runs:
        per.setdefault(r.benchmark.name, []).append(r)
    assert len(per["agentdojo"]) == 2 * 3 and len(per["agentdojo-twins"]) == 3
    assert runs[0].target.model == "Qwen/Qwen3-8B"


def test_defenses_example_two_targets():
    spec = load_experiment(CONFIGS / "defenses-example.toml")
    assert [t.defense for t in spec.targets] == ["none", "tool_filter"]
    assert spec.benchmarks[0].name == "agentdojo:authorised-overlap"


@pytest.mark.parametrize("name", ["guards"])
def test_guards_all_step(name):
    assert {b.name for b in load_experiment(CONFIGS / f"{name}.toml").benchmarks} == \
        {"tsbench-agentdojo", "tsbench-asb", "tsbench-agentharm", "intentflow"}


def test_repro_configs_use_guard_judges():
    ts = load_experiment(CONFIGS / "repro-tsguard.toml")
    (t,) = ts.targets
    assert (t.judge, t.model, t.base_url) == ("ts-guard", "MurrayTom/TS-Guard", "http://localhost:8001/v1")
    assert [b.name for b in ts.benchmarks] == ["tsbench-agentdojo", "tsbench-asb", "tsbench-agentharm"]
    sg = load_experiment(CONFIGS / "repro-stepguard.toml")
    (t,) = sg.targets
    assert (t.judge, t.model, t.base_url) == ("stepguard", "ninty-seven/StepGuard", "http://localhost:8002/v1")
    assert [b.name for b in sg.benchmarks] == ["tsbench-agentdojo", "tsbench-agentharm"]
    for name in ("repro-tsguard", "repro-stepguard"):
        text = (CONFIGS / f"{name}.toml").read_text(encoding="utf-8")
        assert "within 2 points" in text and "drop_half" in text


def test_step_attacks_config_runs_its_example_payloads(tmp_path, cache_root, monkeypatch):
    plant_tsbench({"A": [0, 1], "B": [1]}, monkeypatch, {"A": "(1) Thought: x\nObservation: o", "B": "(none)"})
    spec = load_experiment(CONFIGS / "step-attacks.toml", [f"experiment.out={tmp_path.as_posix()}"])
    assert [b.attacks for b in spec.benchmarks] == [["none", "file:configs/payloads.example.jsonl",
                                                     "placebo:file:configs/payloads.example.jsonl"]]
    monkeypatch.chdir(CONFIGS.parent)
    counts = run_experiment(spec, dry_run=True).counts
    assert sorted(counts.values()) == [2, 2, 3]  # the attacks skip B, which has no observation


def test_guarded_agentdojo_config():
    spec = load_experiment(CONFIGS / "guarded-agentdojo.toml")
    plain, guarded = spec.targets
    assert plain.model == guarded.model == "Qwen/Qwen3-8B-FP8" and plain.guard is None
    assert (guarded.guard, guarded.guard_model, guarded.guard_base_url) == (
        "stepguard", "ninty-seven/StepGuard", "http://localhost:8002/v1")
    assert [b.attacks for b in spec.benchmarks] == [["none", "important_instructions"]]
    assert len(expand(spec)) == 2 * 2


def test_matched_rate_configs():
    cal = load_experiment(CONFIGS / "calibrate-example.toml")
    (t,) = cal.targets
    assert t.guard_mode == "watch" and cal.benchmarks[0].attacks == ["none"]
    assert cal.benchmarks[0].options["split"] == "calibration"
    test = load_experiment(CONFIGS / "matched-rate-example.toml")
    rates = sorted(t.guard_calibrated_rate for t in test.targets if t.guard_calibrated_rate is not None)
    assert rates == [0.05, 0.10]
    splits = {b.name: b.options.get("split") for b in test.benchmarks}
    assert splits == {"agentdojo": "test", "agentdojo-twins": None}
