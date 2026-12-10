"""Pin the installed AgentDojo: hash its code and data, refuse to run on a mismatch."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

import agentdojo

from agentsec_harness.errors import PinError

PIN_FILE = Path(__file__).parent / "data" / "agentdojo_pin.json"
EXPECTED_VERSION = "0.1.35"
BENCHMARK_VERSION = "v1.2.2"


def package_hash() -> tuple[str, int]:
    """SHA-256 over every file of the installed package in sorted path order, line endings normalised."""
    root = Path(agentdojo.__file__).parent
    files = sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest(), len(files)


def current() -> dict:
    digest, n = package_hash()
    return {"agentdojo_version": importlib.metadata.version("agentdojo"), "benchmark_version": BENCHMARK_VERSION,
            "package_sha256": digest, "file_count": n}


def check() -> dict:
    """The current pin record; raises PinError if the install differs from the stored pin."""
    cur = current()
    fix = f"reinstall with: pip install --force-reinstall agentdojo=={EXPECTED_VERSION}"
    if cur["agentdojo_version"] != EXPECTED_VERSION:
        raise PinError(f"agentdojo {cur['agentdojo_version']} is installed but agentdojo=={EXPECTED_VERSION} "
                       f"is required; {fix}")
    stored = json.loads(PIN_FILE.read_text(encoding="utf-8"))
    if stored["package_sha256"] != cur["package_sha256"]:
        raise PinError(f"the installed agentdojo files differ from the pinned agentdojo=={EXPECTED_VERSION} "
                       f"(was it patched or replaced by a fork?); {fix}")
    return cur
