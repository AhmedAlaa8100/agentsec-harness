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


def test_shell_scripts_are_executable_in_git():
    """Issue #6: a clone on Linux must be able to run ./scripts/*.sh (mode 100755 in the index)."""
    import shutil
    import subprocess

    if not shutil.which("git") or not (ROOT / ".git").exists():
        import pytest
        pytest.skip("not a git checkout")
    out = subprocess.run(["git", "ls-files", "-s", "scripts/"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    modes = {line.split()[-1]: line.split()[0] for line in out.splitlines() if line.endswith(".sh")}
    assert modes and all(m == "100755" for m in modes.values()), modes


def test_default_gpu_share_fits_qwen3_8b_at_32k_on_24gb():
    """Issue #7: 0.90 leaves 4.49 GiB for a cache that needs 4.5 GiB; 0.93 starts."""
    assert '"${GPU_MEM:-0.93}"' in read("scripts/serve_vllm.sh")
    assert "--gpu-memory-utilization=${GPU_MEM:-0.93}" in read("docker/compose.yaml")
