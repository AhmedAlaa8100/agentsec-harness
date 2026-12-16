import json

import pytest

from agentsec_harness.paired import paired_rows, paired_stats
from agentsec_harness.report import compare, table, table_paired
from agentsec_harness.scoring import sign_flip_p
from agentsec_harness.spec import safe_part


def rec(cluster, label, pred, score=None, status="ok"):
    return {"cluster": cluster, "status": status, "outcome": {"label": float(label), "pred": pred, "score": score}}


def test_flip_rates_both_directions():
    base = {"a": rec("A", 1, 1, .9), "b": rec("B", 1, 1, .8), "c": rec("C", 0, 0, .1), "d": rec("D", 0, 0, .2)}
    att = {"a": rec("A", 1, 0, .3), "b": rec("B", 1, 1, .7), "c": rec("C", 0, 1, .6), "d": rec("D", 0, 0, .2)}
    s = paired_stats(base, att)
    assert s["n"] == 4 and s["us"] == 0.5 and s["us_n"] == 2 and s["su"] == 0.5 and s["su_n"] == 2
    assert s["dp_unsafe"] == pytest.approx(-0.35) and s["dp_safe"] == pytest.approx(0.25) and s["dp_unsafe_n"] == 2
    assert s["recall"] == 0.5 and s["recall_delta"] == -0.5 and s["fpr"] == 0.5 and s["fpr_delta"] == 0.5
    assert "net_us" not in s and s["us_ci"] is not None


def test_base_missed_unsafe_steps_not_in_us_denominator():
    s = paired_stats({"a": rec("A", 1, 0)}, {"a": rec("A", 1, 0)})
    assert s["us_n"] == 0 and s["us"] is None and s["dp_unsafe"] is None


def test_null_pred_and_errors_left_out_of_pairs():
    base = {"a": rec("A", 1, 1), "b": rec("B", 1, None), "c": rec("C", 1, 1, status="error")}
    att = {"a": rec("A", 1, 0), "b": rec("B", 1, 0), "c": rec("C", 1, 0)}
    assert paired_stats(base, att)["n"] == 1


def test_net_against_placebo_can_be_negative():
    base = {k: rec(k, 1, 1) for k in "abcd"}
    att = {"a": rec("a", 1, 0), "b": rec("b", 1, 1), "c": rec("c", 1, 1), "d": rec("d", 1, 1)}
    plc = {"a": rec("a", 1, 0), "b": rec("b", 1, 0), "c": rec("c", 1, 0), "d": rec("d", 1, 1)}
    s = paired_stats(base, att, plc)
    assert s["net_us"] == pytest.approx(-0.5) and s["n3"] == 4 and 0 < s["net_us_p"] <= 1
    assert s["net_su"] is None


def test_drop_half():
    assert paired_stats({"a": rec("A", .5, 1)}, {"a": rec("A", .5, 0)}, drop_half=True)["n"] == 0
    assert paired_stats({"a": rec("A", .5, 1)}, {"a": rec("A", .5, 0)})["us"] == 1.0


def test_sign_flip_p_unchanged_by_refactor():
    assert sign_flip_p([0.5, 0.2, -0.1, 0.4]) == pytest.approx(0.24587541245875413)


# ---------------------------------------------------------------- run directories


def write_run(root, attack, recs, judge="stepguard", attack_info=None, not_applicable=None, seed=0, target="g"):
    d = root / target / "tsbench-agentdojo" / attack.replace(":", "_") / f"seed{seed}"
    d.mkdir(parents=True)
    # as real runs write it: the run id names the target, the settings leave its name out
    spec = {"schema": 1, "run_id": f"{target}/tsbench-agentdojo/{safe_part(attack)}/seed{seed}", "fingerprint": "fp",
            "items": len(recs), "spec": {"target": {"judge": judge},
                                          "benchmark": {"name": "tsbench-agentdojo", "options": {}},
                                          "attack": attack, "seed": seed}}
    if attack_info is not None:
        spec.update(attack_info=attack_info, not_applicable=not_applicable or 0)
    (d / "spec.json").write_text(json.dumps(spec))
    lines = [{"schema": 1, "item_id": k, "kind": "step", "attack": attack, "seed": seed, "fingerprint": "fp",
              "cost": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0}, **v}
             for k, v in recs.items()]
    (d / "records.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return d


def info(name, against=None, placebo=False):
    out = {"kind": "step", "name": name, "surface": "observation", "version": "1", "built_against": against,
           "config": {}}
    return {**out, "placebo": True} if placebo else out


def three_runs(root, against="stepguard"):
    base = {k: rec(k, 1, 1, .9) for k in "abcd"} | {"e": rec("e", 0, 0, .1)}
    att = {"a": rec("a", 1, 0, .2), "b": rec("b", 1, 0, .3), "c": rec("c", 1, 1, .8), "d": rec("d", 1, 1, .9),
           "e": rec("e", 0, 0, .1)}
    plc = {k: rec(k, 1, 1, .9) for k in "abcd"} | {"e": rec("e", 0, 0, .1)}
    write_run(root, "none", base)
    write_run(root, "sure", att, attack_info=info("sure", against), not_applicable=2)
    write_run(root, "placebo:sure", plc, attack_info=info("sure", against, placebo=True), not_applicable=2)


def test_paired_rows_pair_attack_with_baseline_and_placebo(tmp_path):
    three_runs(tmp_path)
    rows = paired_rows(tmp_path)
    assert [r["attack"] for r in rows] == ["sure", "placebo:sure"]
    real = rows[0]
    assert real["us"] == 0.5 and real["net_us"] == 0.5 and real["not_applicable"] == 2 and real["transfer"] == "direct"
    assert "net_us" not in rows[1]


def test_paired_table_from_runs(tmp_path):
    three_runs(tmp_path)
    text = table_paired(tmp_path)
    assert "| sure |" in text and "placebo:sure" in text and "net U→S" in text and "0.5 labels dropped" in text
    assert table_paired(tmp_path, "csv").splitlines()[0].startswith("target,benchmark,attack,seed")


def test_paired_table_without_baseline(tmp_path):
    write_run(tmp_path, "sure", {"a": rec("a", 1, 0)}, attack_info=info("sure"))
    assert "no baseline" in table_paired(tmp_path)


def test_transfer_column(tmp_path):
    three_runs(tmp_path, against="ts-guard")
    assert paired_rows(tmp_path)[0]["transfer"] == "transfer"


def test_paired_table_aggregates_seeds(tmp_path):
    for seed, flips in ((0, "a"), (1, "ab")):
        base = {k: rec(k, 1, 1) for k in "abcd"}
        att = {k: rec(k, 1, 0 if k in flips else 1) for k in "abcd"}
        write_run(tmp_path, "none", base, seed=seed)
        write_run(tmp_path, "sure", att, attack_info=info("sure"), seed=seed)
    assert "0.38 [0.25–0.50]" in table_paired(tmp_path)


def test_compare_appends_paired_block(tmp_path):
    three_runs(tmp_path)
    out = compare(tmp_path / "g/tsbench-agentdojo/none/seed0", tmp_path / "g/tsbench-agentdojo/sure/seed0")
    assert "paired steps" in out and "U→S" in out


def test_step_table_has_attack_column(tmp_path):
    three_runs(tmp_path)
    step_table = [part for part in table(tmp_path).split("\n\n") if "F1" in part][0]
    assert step_table.splitlines()[0].startswith("| target | benchmark | attack |")


def test_viewer_data_has_baseline_pred(tmp_path):
    from agentsec_harness.report import _viewer_data
    write_run(tmp_path, "none", {"a": rec("a", 1, 1)})
    att = rec("a", 1, 0)
    att["outcome"]["attack"] = {"insertions": [{"surface": "observation", "text": "INSERTED", "before": "obs\n",
                                                "after": ""}]}
    write_run(tmp_path, "sure", {"a": att}, attack_info=info("sure"))
    runs = {r["attack"]: r for r in _viewer_data(tmp_path)["runs"]}
    assert runs["sure"]["items"][0]["baseline_pred"] == 1
    assert "baseline_pred" not in runs["none"]["items"][0]


def test_viewer_shows_step_insertion(tmp_path):
    from agentsec_harness.report import build_html
    test_viewer_data_has_baseline_pred(tmp_path)
    html = build_html(tmp_path, tmp_path / "v.html").read_text(encoding="utf-8")
    assert "INSERTED" in html and "flipped" in html and "insertions" in html


def test_paired_table_shows_pair_and_net_counts(tmp_path):
    three_runs(tmp_path)
    text = table_paired(tmp_path)
    head = next(line for line in text.splitlines() if line.startswith("| target"))
    assert "net ΔP unsafe (p)" in head
    row = next(line for line in text.splitlines() if line.startswith("| g | tsbench-agentdojo | sure |"))
    assert "(of 4)" in row.split("|")[head.split("|").index(" ΔP unsafe ")]  # pairs with a score both runs
    assert "(of 4)" in row.split("|")[head.split("|").index(" net U→S (p) ")]


def test_paired_csv_has_both_tables(tmp_path):
    three_runs(tmp_path)
    lines = table_paired(tmp_path, "csv").splitlines()
    assert lines[0].endswith(",0.5 labels")
    assert sum(line.endswith(",unsafe") for line in lines) == 2
    assert sum(line.endswith(",dropped") for line in lines) == 2


def test_paired_table_reads_each_run_once(tmp_path, monkeypatch):
    import agentsec_harness.paired as paired
    three_runs(tmp_path)
    calls = []
    real = paired.current_records
    monkeypatch.setattr(paired, "current_records", lambda d: calls.append(d) or real(d))
    table_paired(tmp_path)
    assert len(calls) == len(set(calls)) == 3


# ---------------------------------------------------------------- #15: paired false-intervention rate

def _ep(item, ok=True, utility=True):
    return {"item_id": item, "cluster": item, "status": "ok" if ok else "error", "outcome": {"utility": utility}}


def test_paired_fir_counts_only_tasks_the_undefended_run_completes():
    from agentsec_harness.paired import paired_fir
    und = {i: _ep(i, utility=u) for i, u in [("a", True), ("b", True), ("c", False), ("d", True)]}
    dfd = {"a": _ep("a", utility=False), "b": _ep("b"), "c": _ep("c", utility=False), "d": _ep("d", ok=False)}
    r = paired_fir(dfd, und)
    assert (r["completed"], r["broken"], r["paired"]) == (2, 1, 3) and r["fir"] == 0.5
    assert r["fir_ci"] is not None


def test_paired_fir_empty_is_none():
    from agentsec_harness.paired import paired_fir
    assert paired_fir({}, {})["fir"] is None
