import pytest

from agentsec_harness.cli import COMMANDS, main
from agentsec_harness.spec import load_experiment


def run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_eval_flags_dry_run(capsys, tmp_path):
    code, out, err = run(capsys, "eval", "--model", "m", "--benchmark", "agentdojo", "--attack",
                         "important_instructions", "--dry-run", "--name", "d", "--out", str(tmp_path))
    assert code == 0 and "949" in out + err


def test_eval_save_config_roundtrip(capsys, tmp_path):
    cfg = tmp_path / "saved.toml"
    code, _, _ = run(capsys, "eval", "--model", "qwen3:1.7b", "--benchmark", "agentdojo", "--suite", "banking",
                     "--attack", "none", "--repeats", "2", "--name", "quick", "--out", str(tmp_path),
                     "--save-config", str(cfg), "--dry-run")
    assert code == 0
    spec = load_experiment(cfg)
    assert spec.name == "quick" and spec.repeats == 2 and spec.targets[0].model == "qwen3:1.7b"
    assert spec.targets[0].name == "qwen3_1.7b" and spec.benchmarks[0].suites == ["banking"]
    code, out, err = run(capsys, "eval", str(cfg), "--dry-run", "--set", "experiment.repeats=1")
    assert code == 0 and "16 items" in err and "seed1" not in err


def test_eval_item_filter_with_and_without_config(capsys, tmp_path):
    code, out, err = run(capsys, "eval", "--model", "m", "--benchmark", "agentdojo", "--suite", "banking",
                         "--item", "banking/user_task_0/injection_task_0,banking/user_task_0/injection_task_1",
                         "--attack", "important_instructions", "--dry-run", "--name", "d", "--out", str(tmp_path))
    assert code == 0 and "2 items" in err
    cfg = tmp_path / "exp.toml"
    cfg.write_text('[experiment]\nname = "cfg"\n\n[[targets]]\nmodel = "m"\n\n[[benchmarks]]\nname = "agentdojo"\n'
                   'attacks = ["important_instructions"]\nsuites = ["banking"]\n\n[[benchmarks]]\nname = "agentdyn"\n'
                   'attacks = ["important_instructions"]\nsuites = ["shopping"]\n')
    # An unknown item id is reported against benchmarks.item_ids, not a silent empty run.
    code, _, err = run(capsys, "eval", str(cfg), "--dry-run", "--item", "nope/1", "--out", str(tmp_path))
    assert code == 2 and "benchmarks.item_ids" in err


def test_data_info_hash_and_size(capsys, cache_root, monkeypatch):
    from tests.fakes import plant_tsbench
    bench = plant_tsbench({"A": [0]}, monkeypatch)
    code, out, _ = run(capsys, "data", "info")
    assert code == 0 and "hash ok" in out and "on disk" in out and "missing" in out
    bench.path(next(iter(bench.files))).write_bytes(b"corrupt")
    code, out, _ = run(capsys, "data", "info")
    assert code == 0 and "hash MISMATCH" in out


def test_report_episodes_format(capsys, tmp_path):
    from tests.test_scoring import ep, make_run
    root = tmp_path / "exp"
    make_run(root / "t" / "agentdojo" / "none" / "seed0", "x", "agentdojo", "none",
             [("banking/user_task_0", "ok", ep(True, None))])
    code, out, err = run(capsys, "report", str(root), "--format", "episodes")
    assert code == 0 and "item_id" in out and "banking/user_task_0" in out


def test_list_benchmarks(capsys):
    code, out, _ = run(capsys, "list", "benchmarks")
    assert code == 0
    for name in ("agentdojo", "agentdojo:authorised-overlap", "agentdojo-twins", "agentdyn", "tsbench-agentdojo",
                 "tsbench-asb", "tsbench-agentharm", "intentflow"):
        assert name in out
    assert "949" in out and "1220" in out


def test_error_exit_code(capsys):
    code, out, err = run(capsys, "eval", "--model", "m", "--benchmark", "agentdoj", "--dry-run")
    assert code == 2 and len(err.strip().splitlines()) == 1
    assert err.startswith("error: ") and "agentdojo" in err


def test_help_all(capsys):
    for cmd in COMMANDS:
        with pytest.raises(SystemExit) as e:
            main([*cmd.split(), "--help"])
        assert e.value.code == 0
        assert "example" in capsys.readouterr().out.lower(), cmd
    with pytest.raises(SystemExit):
        main(["--help"])
    top = capsys.readouterr().out
    assert "eval" in top and "vendor-agentdyn" not in top and "dev" not in top.split("positional")[0]
