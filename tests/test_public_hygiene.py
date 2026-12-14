"""The public repository carries no private references, and declares its licence and metadata."""
import hashlib
import importlib.metadata as md
import subprocess
from pathlib import Path

import agentsec_harness

ROOT = Path(__file__).resolve().parent.parent
# What must never be public (the owner's e-mail, the private repository's name, private planning paths and
# team names) is kept only as SHA-256 digests of its lower-cased text, keyed by length, so this public test
# does not publish what it looks for.
FORBIDDEN_DIGESTS = {
    6: {
        'e145729aec4d2553c5226342d88758275e19b37db4c13ec333d2375c01f18b62',
    },
    8: {
        '7b9d03921904ac13e69ea29431f519b8d8087fb0ed25a72a633a72079479b11d',
    },
    9: {
        '5e850b2dd910967108b85ae08d17ceb4ce5d648e13df5a1652959857972d3f2e',
        'c320f6b72430e1344893fe4ec7b6d104f8e5e0b6afdd36402faae31ccdecfa2a',
        'e39f2d6d7f5b07d26794178e5ca1b0af0e5ace0f60fc61ec4b7e8f06022cad96',
    },
    14: {
        'c842cb15863ee9ea7243121b3e8e658cf658ee50db056364922dfec0957312a2',
    },
    16: {
        '3672100d780398d595025e75fc0fa20be4d7656c674b9900ce60959bf1c3a28b',
    },
    19: {
        '3de208a54c24b5d8718783f891c593e90c15625c713bba714a4c9cb12ae4c213',
    },
}


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    skip = ("src/agentsec_harness/suitepacks/",)
    return [ROOT / f for f in out.splitlines() if not f.startswith(skip) and (ROOT / f).is_file()]


def text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return ""


def digest_hits(t: str) -> list[int]:
    """Offsets where a window of t hashes to a forbidden digest."""
    data = t.encode("utf-8")
    return [i for n, ds in FORBIDDEN_DIGESTS.items() for i in range(len(data) - n + 1)
            if hashlib.sha256(data[i:i + n]).hexdigest() in ds]


def test_no_private_references():
    hits = []
    for f in tracked_files():
        t = text(f).lower()
        hits += [(str(f.relative_to(ROOT)), f"private term at byte {i}") for i in digest_hits(t)]
    assert hits == []


def test_digest_scan_finds_private_names():
    assert digest_hits("see " + "tool" + "gaurd" + " for details") == [4]
    assert digest_hits("nothing private here") == []


def test_license():
    t = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert t.startswith("MIT License") and "Copyright (c) 2026 Ahmed Alaa" in t


def test_metadata():
    m = md.metadata("agentsec-harness")
    assert m["License-Expression"] == "MIT"
    import tomllib
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert m["Version"] == agentsec_harness.__version__ == version
    urls = dict(u.split(", ", 1) for u in m.get_all("Project-URL"))
    assert urls["Homepage"] == "https://github.com/AhmedAlaa8100/agentsec-harness"
    assert {"Issues", "Changelog"} <= urls.keys()


def test_third_party_notices():
    t = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    for name in ("AgentDojo", "AgentDyn", "probity-ratchet-cases", "TS-Bench", "IntentFlow", "vLLM"):
        assert name in t


def test_readme_links_work_on_pypi():
    """PyPI renders the README without a base URL, so relative links 404 there."""
    import re
    links = re.findall(r"\]\(([^)]+)\)", (ROOT / "README.md").read_text(encoding="utf-8"))
    assert [u for u in links if not u.startswith(("https://", "http://", "#"))] == []
