"""The project's public names: distribution, command, import package, plugin groups, cache variable."""
import importlib.metadata as md

from agentsec_harness import cache, cli, registry


def test_distribution_and_script():
    assert md.metadata("agentsec-harness")["Name"] == "agentsec-harness"
    eps = {e.name: e.value for e in md.entry_points(group="console_scripts")}
    assert eps["agentsec-harness"] == "agentsec_harness.cli:main"


def test_plugin_groups():
    assert registry.BENCHMARKS.group == "agentsec_harness.benchmarks"
    assert registry.JUDGES.group == "agentsec_harness.judges"


def test_cache_env(monkeypatch, tmp_path):
    monkeypatch.delenv("AGENTSEC_HARNESS_CACHE", raising=False)
    assert cache.cache_dir().name == "agentsec-harness"
    monkeypatch.setenv("AGENTSEC_HARNESS_CACHE", str(tmp_path))
    assert cache.cache_dir() == tmp_path


def test_old_cache_env_warns(monkeypatch, capsys):
    monkeypatch.setenv("AGENTHARNESS_CACHE", "/old")
    cli.main(["doctor", "--base-url", "http://localhost:1/v1"])
    assert "AGENTHARNESS_CACHE is no longer read; use AGENTSEC_HARNESS_CACHE" in capsys.readouterr().out
