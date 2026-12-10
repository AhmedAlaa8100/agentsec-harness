"""Release helper: tag/version check and changelog notes; release workflow shape."""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from release import changelog_section, check_version  # noqa: E402


def load(rel: str):
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


def pyproject(tmp_path: Path, version: str) -> Path:
    p = tmp_path / "pyproject.toml"
    p.write_text(f'[project]\nname = "agentsec-harness"\nversion = "{version}"\n', encoding="utf-8")
    return p


def test_check_version_ok(tmp_path):
    assert check_version("v1.0.0", pyproject(tmp_path, "1.0.0")) == "1.0.0"


def test_check_version_mismatch_fails(tmp_path):
    with pytest.raises(SystemExit, match="v1.0.0.*1.0.1"):
        check_version("v1.0.0", pyproject(tmp_path, "1.0.1"))


def test_changelog_section(tmp_path):
    c = tmp_path / "CHANGELOG.md"
    c.write_text("# Changelog\n\n## [Unreleased]\n\n## [1.0.0] - 2026-12-10\n\n- First.\n\n"
                 "## [0.9.0] - 2026-11-01\n- Old.\n", encoding="utf-8")
    assert changelog_section("1.0.0", c).strip() == "- First."


def test_changelog_section_missing_fails(tmp_path):
    c = tmp_path / "CHANGELOG.md"
    c.write_text("# Changelog\n\n## [Unreleased]\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="1.0.0"):
        changelog_section("1.0.0", c)


def test_release_workflow_shape():
    wf = load(".github/workflows/release.yml")
    jobs = wf["jobs"]
    assert wf.get("on", wf.get(True))["push"]["tags"] == ["v*"]
    assert jobs["ci"]["uses"] == "./.github/workflows/ci.yml"
    assert jobs["pypi"]["environment"]["name"] == "pypi"
    assert jobs["pypi"]["permissions"]["id-token"] == "write"
    assert set(jobs["pypi"]["needs"]) >= {"ci", "build"}


def test_release_check_step_fails_on_mismatch():
    """The tag check must fail its own step (an assignment propagates the exit status), and the tag
    reaches the shell through env, never interpolated into the script."""
    steps = load(".github/workflows/release.yml")["jobs"]["check"]["steps"]
    runs = "\n".join(s.get("run", "") for s in steps)
    assert 'v=$(python tools/release.py check-version "$TAG")' in runs
    assert "${{ github.ref_name }}" not in runs
