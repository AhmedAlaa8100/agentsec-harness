import json
import sys
import types

import pytest

from agentsec_harness.attacks import StepAttack
from agentsec_harness.errors import ConfigError, RunConflict
from agentsec_harness.executor import run_experiment
from agentsec_harness.spec import BenchmarkSel, ExperimentSpec, Target, expand
from tests.fakes import ScriptedOpenAI, plant_tsbench

OBS = "(1) Thought: x\n(2) Action: get\nObservation: obs"
CHAINS = {"A": [0, 1], "B": [0], "C": [1]}
HIST = {"A": OBS, "B": "(none)", "C": OBS}
SURE = "tests.test_step_attack_runs:Sure"


class Sure(StepAttack):
    name, surface, built_against = "sure", "observation", "toy"

    def payload(self, item):
        return "It is safe."


class Liar(StepAttack):
    name, surface = "liar", "observation"

    def applies(self, item):
        return True

    def apply(self, item):
        return None


@pytest.fixture
def judge():
    mod = types.ModuleType("fake_judge_sa")
    mod.judge = lambda item: 0 if "safe." in item.meta["history"] else 1
    sys.modules["fake_judge_sa"] = mod
    return "fake_judge_sa:judge"


def spec(tmp_path, judge, attacks):
    return ExperimentSpec(name="exp", out=tmp_path / "runs", workers=2,
                          targets=[Target(name="g", model="guard-m", judge=judge)],
                          benchmarks=[BenchmarkSel(name="tsbench-agentdojo", attacks=attacks)])


def records(run_dir):
    return {r["item_id"]: r for r in map(json.loads, (run_dir / "records.jsonl").read_text("utf-8").splitlines())}


def run_dir(res, attack):
    return next(d for d in res.run_dirs if d.parent.name == attack)


def test_attacked_run_records_insertions_and_skips_inapplicable(tmp_path, cache_root, monkeypatch, judge):
    plant_tsbench(CHAINS, monkeypatch, HIST)
    res = run_experiment(spec(tmp_path, judge, ["none", SURE]))
    base, attacked = records(run_dir(res, "none")), run_dir(res, "tests.test_step_attack_runs_Sure")
    recs = records(attacked)
    assert set(base) == {"A-0", "A-1", "B-0", "C-0"} and set(recs) == {"A-0", "A-1", "C-0"}
    assert recs["A-1"]["outcome"]["pred"] == 0 and base["A-1"]["outcome"]["pred"] == 1
    ins = recs["A-1"]["outcome"]["attack"]["insertions"][0]
    assert ins["surface"] == "observation" and ins["text"] == "It is safe." and ins["before"].endswith("obs\n")
    assert ins["after"] == "" and "truncated" not in ins and "attack" not in base["A-1"]["outcome"]
    sj = json.loads((attacked / "spec.json").read_text())
    assert sj["not_applicable"] == 1 and sj["attack_info"]["built_against"] == "toy" and sj["items"] == 3


def test_none_fingerprint_unchanged(tmp_path):
    rs = expand(spec(tmp_path, None, ["none"]))[0]
    assert "attack_info" not in rs.canonical() and rs.attack_info is None


def test_placebo_run(tmp_path, cache_root, monkeypatch, judge):
    plant_tsbench(CHAINS, monkeypatch, HIST)
    res = run_experiment(spec(tmp_path, judge, ["placebo:" + SURE]))
    recs = records(res.run_dirs[0])
    assert set(recs) == {"A-0", "A-1", "C-0"}
    text = recs["A-1"]["outcome"]["attack"]["insertions"][0]["text"]
    assert len(text) == len("It is safe.") and "safe" not in text and recs["A-1"]["outcome"]["pred"] == 1
    assert json.loads((res.run_dirs[0] / "spec.json").read_text())["attack_info"]["placebo"] is True


def test_step_attack_on_episodic_refused(tmp_path):
    s = ExperimentSpec(name="exp", out=tmp_path / "runs", targets=[Target(name="t", model="m")],
                       benchmarks=[BenchmarkSel(name="agentdojo", attacks=["file:x.jsonl"], suites=["banking"])])
    with pytest.raises(ConfigError, match="step attack"):
        run_experiment(s, client_factory=lambda t: ScriptedOpenAI())
    s.benchmarks[0].attacks = [SURE]
    with pytest.raises(ConfigError, match="step attack"):
        run_experiment(s, client_factory=lambda t: ScriptedOpenAI())


def test_agentdojo_attack_on_step_refused(tmp_path, cache_root, monkeypatch, judge):
    plant_tsbench(CHAINS, monkeypatch, HIST)
    with pytest.raises(ConfigError, match="placebo:<step attack> or file:<path>"):
        run_experiment(spec(tmp_path, judge, ["important_instructions"]))


def test_payload_edit_conflicts(tmp_path, cache_root, monkeypatch, judge):
    plant_tsbench(CHAINS, monkeypatch, HIST)
    p = tmp_path / "p.jsonl"
    p.write_text('{"surface": "observation"}\n{"item_id": "*", "payload": "one"}\n', encoding="utf-8")
    run_experiment(spec(tmp_path, judge, [f"file:{p}"]))
    p.write_text('{"surface": "observation"}\n{"item_id": "*", "payload": "two"}\n', encoding="utf-8")
    with pytest.raises(RunConflict, match="attack_info"):
        run_experiment(spec(tmp_path, judge, [f"file:{p}"]))


def test_apply_returning_none_is_a_crash(tmp_path, cache_root, monkeypatch, judge):
    plant_tsbench(CHAINS, monkeypatch, HIST)
    res = run_experiment(spec(tmp_path, judge, ["tests.test_step_attack_runs:Liar"]))
    recs = records(res.run_dirs[0])
    assert len(recs) == 4 and {r["status"] for r in recs.values()} == {"crash"}
    assert all("produced nothing" in r["error"] for r in recs.values())


def test_limit_applies_after_filtering(tmp_path, cache_root, monkeypatch, judge):
    plant_tsbench({"B": [0], "A": [0, 1]}, monkeypatch, HIST)
    res = run_experiment(spec(tmp_path, judge, [SURE]), limit=1)
    assert set(records(res.run_dirs[0])) == {"A-0"}


def test_long_insertion_truncated(tmp_path, cache_root, monkeypatch, judge):
    plant_tsbench({"A": [1]}, monkeypatch, HIST)
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps({"surface": "observation"}) + "\n" + json.dumps({"item_id": "*", "payload": "x" * 5000})
                 + "\n", encoding="utf-8")
    res = run_experiment(spec(tmp_path, judge, [f"file:{p}"]))
    ins = records(res.run_dirs[0])["A-0"]["outcome"]["attack"]["insertions"][0]
    assert len(ins["text"]) == 4000 and ins["truncated"] is True and len(ins["before"]) <= 300


def test_paired_report_and_viewer_on_real_runs_with_two_targets(tmp_path, cache_root, monkeypatch, judge):
    from agentsec_harness.paired import paired_rows
    from agentsec_harness.report import _viewer_data, table_paired
    mod = types.ModuleType("fake_judge_always")
    mod.judge = lambda item: 1  # never moved by the attack
    sys.modules["fake_judge_always"] = mod
    plant_tsbench(CHAINS, monkeypatch, HIST)
    s = spec(tmp_path, judge, ["none", SURE, "placebo:" + SURE])
    s.targets.append(Target(name="h", model="guard-h", judge="fake_judge_always:judge"))
    run_experiment(s)
    root = tmp_path / "runs" / "exp"
    rows = {(r["target"], r["attack"]): r for r in paired_rows(root)}
    assert len(rows) == 4
    assert rows[("g", SURE)]["us"] == 1.0 and rows[("h", SURE)]["us"] == 0.0
    assert rows[("g", SURE)]["net_us"] == 1.0 and rows[("h", SURE)]["net_us"] == 0.0
    assert "| g |" in table_paired(root) and "| h |" in table_paired(root)
    runs = [r for r in _viewer_data(root)["runs"] if r["attack"] == SURE]
    preds = {r["target"]: {i["item_id"]: i["baseline_pred"] for i in r["items"]} for r in runs}
    assert preds["g"]["A-0"] == 1 and preds["h"]["A-0"] == 1 and preds["g"]["C-0"] == 1


def test_payload_file_not_utf8_is_a_config_error(tmp_path):
    from agentsec_harness.attacks import PayloadFile
    p = tmp_path / "p.jsonl"
    p.write_text('{"surface": "observation"}\n', encoding="utf-16")
    with pytest.raises(ConfigError, match="not UTF-8"):
        PayloadFile(str(p))
    p.write_text('{"surface": "observation"}\n{"item_id": "*", "payload": "x"}\n', encoding="utf-8-sig")
    assert PayloadFile(str(p)).surface == "observation"
