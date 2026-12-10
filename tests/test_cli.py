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
