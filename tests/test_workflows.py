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


def _serve(env):
    import os
    import shutil
    import subprocess

    import pytest

    bash = shutil.which("bash")
    if not bash:
        pytest.skip("no bash")
    return subprocess.run([bash, "scripts/serve_vllm.sh"], cwd=ROOT, capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PRINT_ONLY": "1", **env})


def test_serve_guard_presets():
    out = _serve({"GUARD": "stepguard"})
    assert out.returncode == 0, out.stderr
    assert "ninty-seven/StepGuard" in out.stdout and "--revision c7e4a2c9c34c09efbba0e66a6b802e08b4384662" in out.stdout
    assert "--port 8002" in out.stdout and "--tool-call-parser" not in out.stdout
    out = _serve({"GUARD": "ts-guard"})
    assert "MurrayTom/TS-Guard" in out.stdout and "ad2f82df3ae3e0dcdaed7b7c71e8b7f0b16ead7a" in out.stdout
    assert "--port 8001" in out.stdout and "--reasoning-parser" not in out.stdout
    out = _serve({"GUARD": ""})
    assert "--tool-call-parser hermes" in out.stdout and "--port 8000" in out.stdout and "Qwen/Qwen3-8B" in out.stdout


def test_serve_unknown_guard_fails():
    out = _serve({"GUARD": "nope"})
    assert out.returncode != 0 and "unknown GUARD" in out.stderr


def test_compose_guard_services():
    c = load("docker/compose.yaml")["services"]
    for svc, rev in (("tsguard", "ad2f82df3ae3e0dcdaed7b7c71e8b7f0b16ead7a"),
                     ("stepguard", "c7e4a2c9c34c09efbba0e66a6b802e08b4384662")):
        assert c[svc]["profiles"] == [svc]
        cmd = " ".join(c[svc]["command"])
        assert f"--revision={rev}" in cmd and "--tool-call-parser" not in cmd
        assert c[svc]["volumes"] == ["hf-cache:/root/.cache/huggingface"]
    assert c["tsguard"]["ports"] == ["${TSGUARD_PORT:-8001}:8000"]
    assert c["stepguard"]["ports"] == ["${STEPGUARD_PORT:-8002}:8000"]
    assert "profiles" not in c["vllm"]


def test_guard_presets_ignore_model_generation_defaults():
    """vLLM would otherwise apply TS-Guard's generation_config.json (repetition_penalty 1.05, top_k 20), which the
    authors' evaluation did not use."""
    for guard in ("ts-guard", "stepguard"):
        assert "--generation-config vllm" in _serve({"GUARD": guard}).stdout
    c = load("docker/compose.yaml")["services"]
    for svc in ("tsguard", "stepguard"):
        assert "--generation-config=vllm" in c[svc]["command"]


def test_serve_fp8_agent_preset():
    out = _serve({"AGENT": "qwen3-8b-fp8", "KV_CACHE_DTYPE": "fp8", "EXTRA_ARGS": "--foo 1"})
    assert out.returncode == 0, out.stderr
    assert "Qwen/Qwen3-8B-FP8" in out.stdout and "--revision 220b46e3b2180893580a4454f21f22d3ebb187d3" in out.stdout
    assert "--kv-cache-dtype fp8" in out.stdout and "--tool-call-parser hermes" in out.stdout
    assert out.stdout.rstrip().endswith("--foo 1")


def test_serve_quantization_flag():
    out = _serve({"GUARD": "ts-guard", "QUANTIZATION": "fp8"})
    assert "--quantization fp8" in out.stdout and "MurrayTom/TS-Guard" in out.stdout
    assert "--quantization" not in _serve({"GUARD": "stepguard"}).stdout


def test_serve_unknown_agent_exits_2():
    out = _serve({"AGENT": "nope"})
    assert out.returncode == 2 and "unknown AGENT" in out.stderr


def test_serve_records_quantization():
    assert 'echo "quantization=${QUANTIZATION:-none}" >> "$VERSION_FILE"' in read("scripts/serve_vllm.sh")


def test_compose_agent_guard_profile():
    import yaml
    services = yaml.safe_load(read("docker/compose.yaml"))["services"]
    agent, guard = services["agent-fp8"], services["stepguard-beside-agent"]
    assert agent["profiles"] == ["agent-guard"] and guard["profiles"] == ["agent-guard"]
    assert "--model=Qwen/Qwen3-8B-FP8" in agent["command"] and "--gpu-memory-utilization=0.55" in agent["command"]
    assert "--kv-cache-dtype=fp8" in agent["command"] and "--max-model-len=32768" in agent["command"]
    assert "--gpu-memory-utilization=0.38" in guard["command"] and "--max-model-len=8192" in guard["command"]
    assert guard["depends_on"] == {"agent-fp8": {"condition": "service_healthy"}}


def test_serve_refuses_agent_and_guard_together():
    out = _serve({"AGENT": "qwen3-8b-fp8", "GUARD": "stepguard"})
    assert out.returncode == 2 and "AGENT and GUARD" in out.stderr
