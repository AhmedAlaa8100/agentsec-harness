"""CI workflow shape and the compose file's published image."""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def load(rel: str):
    return yaml.safe_load(read(rel))


def dump(obj) -> str:
    return yaml.safe_dump(obj)


def test_ci_jobs_and_triggers():
    wf = load(".github/workflows/ci.yml")
    on = wf.get("on", wf.get(True))  # YAML 1.1 reads a bare `on` key as True
    assert {"push", "pull_request", "workflow_call"} <= set(on)
    assert {"lint", "test", "package", "docker", "secrets"} <= wf["jobs"].keys()
    m = wf["jobs"]["test"]["strategy"]["matrix"]
    assert {"os": "windows-latest", "python": "3.12"} in m["include"]
    assert "-X utf8" in dump(wf["jobs"]["test"])
    assert "fetch-depth: 0" in read(".github/workflows/ci.yml")  # gitleaks sees all history


def test_compose_uses_published_image():
    h = load("docker/compose.yaml")["services"]["harness"]
    assert h["image"].startswith("ghcr.io/ahmedalaa8100/agentsec-harness:") and "build" in h


def test_secret_scan_covers_full_history():
    """gitleaks-action scans only the event's commits (none on a tag push); the CLI's `git` mode scans all."""
    job = load(".github/workflows/ci.yml")["jobs"]["secrets"]
    runs = "\n".join(s.get("run", "") for s in job["steps"])
    assert re.search(r"gitleaks\"? git ", runs) and "--exit-code 1" in runs
    assert not any("gitleaks-action" in s.get("uses", "") for s in job["steps"])
